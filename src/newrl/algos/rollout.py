"""Stream environment transitions to learner-owned storage and episode statistics.

The environment is not auto-reset. This collector asks the policy to write
whatever it wants into the step, then records the environment outcome. The
successor observation is kept for that step, and finished worlds are replaced
with their reset observation before the next action. With the environment's
NaN guard enabled, non-finite values raise at once, or within ``guard_delay``
control steps and before this function returns.
"""

from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING

import torch
from collections.abc import Callable, Iterator

from newrl.core.learners import TrainingLearner, CollectionStats
from newrl.utils.distributed import reduce_sum, world_size
from newrl.utils.nan_guard import PendingChecks, check_finite

from tensordict import TensorDict

if TYPE_CHECKING:
    from newrl.core.env import StatefulEnvironment


_ENDING_FIELDS = ("reward", "metrics", "reward_active", "metric_active", "terminated", "truncated", "done", "termination_terms", "truncation_terms")


def learner_reset(policy: "TrainingLearner | None", carry: TensorDict) -> TensorDict:
    """Initialize learner-owned carry fields on an environment reset observation.

    A learner that carries its own state across steps, such as a recurrent
    module, implements ``reset(carry)`` and fills that state for every world.
    Callers apply the result to the worlds they reset. Fields a learner does not
    claim are zeroed for reset worlds instead.
    """
    hook = getattr(policy, "reset", None)
    return carry if hook is None else hook(carry)


@contextmanager
def _deferred_checks(env: "StatefulEnvironment") -> Iterator[PendingChecks | None]:
    """Defer the environment's and collector's checks, and settle all of them before returning."""
    delay = getattr(env, "guard_delay", 0)
    if not (env.nan_guard and delay):
        yield None
        return
    env.pending_checks = pending = PendingChecks(delay)
    try:
        yield pending
        pending.flush()
    except Exception:
        # An outstanding failure may be the cause of this one.
        pending.flush()
        raise
    finally:
        env.pending_checks = None


def collect_rollout(
    env: "StatefulEnvironment",
    policy: TrainingLearner,
    steps: int,
    carry: TensorDict,
    stats: "EpisodeStats",
    reset_fn: Callable[["StatefulEnvironment", torch.Tensor], TensorDict] | None = None,
) -> tuple[TensorDict, CollectionStats]:
    """Collect ``steps`` transitions for every world.

    ``carry`` is the TensorDict the policy reads for the next action. The
    policy writes its own buffer fields. The environment attaches the true
    successor under "next" and the learner chooses the retained row.
    Learner-owned successor fields carry forward and reset to zero on done.
    """
    if steps < 1:
        raise ValueError("steps must be positive")

    carry = carry.exclude(*_ENDING_FIELDS)
    collection = CollectionStats(0)
    frames_per_step = carry.numel() * world_size()
    sampler = getattr(env, "rollout_profiler", None)
    masked = getattr(env, "use_reset_graph", False)
    # Overlap a one-bit empty-mask check with an immediate record guard.
    # Without a ready result, replay the mask rather than waiting on the GPU.
    probe = masked and env.nan_guard and not env.guard_delay and env.device.type == "cuda"
    if probe:
        any_done = torch.empty((), dtype=torch.bool, pin_memory=True)
        ready = torch.cuda.Event()
    with _deferred_checks(env) as pending:
        for _ in range(steps):
            profile = sampler is not None and sampler.begin_step()
            with sampler.stage("policy_act") if profile else nullcontext():
                step = policy.act(carry.copy())
            if env.nan_guard:
                with sampler.stage("policy_guard") if profile else nullcontext():
                    check_finite(step, "policy output", pending=pending)
            if profile:
                previous = env.profiler
                env.profiler = sampler
                try:
                    transition = env.step_(step)
                finally:
                    env.profiler = previous
            else:
                transition = env.step_(step)
            with sampler.stage("record") if profile else nullcontext():
                policy.record(transition)
            done = transition["next", "done"].squeeze(-1)
            if probe:
                with sampler.stage("reset_selection") if profile else nullcontext():
                    any_done.copy_(done.any(), non_blocking=True)
                    ready.record(torch.cuda.current_stream(env.device))
            if env.nan_guard:
                with sampler.stage("record_guard") if profile else nullcontext():
                    check_finite(transition, "recorded transition", pending=pending)
            with sampler.stage("episode_stats") if profile else nullcontext():
                stats.record(transition)
                collection.frames += frames_per_step
                if stats.steps == stats.interval:
                    collection.episode_windows.append((collection.frames, stats.finish(env.mdp.rewards)))
            with sampler.stage("carry") if profile else nullcontext():
                successor = transition["next"]
                carry = successor.exclude(*_ENDING_FIELDS)
            with sampler.stage("reset_selection") if profile else nullcontext():
                finished = None if masked else done.nonzero(as_tuple=True)[0]
                if finished is None:
                    needs_reset = not probe or not ready.query() or bool(any_done)
                else:
                    needs_reset = finished.numel() > 0
            if needs_reset:
                with sampler.stage("reset") if profile else nullcontext():
                    reset = (
                        reset_fn(env, done)
                        if reset_fn is not None
                        else (env.reset_masked(done) if finished is None else env.reset(finished))
                    )
                    reset = learner_reset(policy, reset)
                with sampler.stage("carry") if profile else nullcontext():
                    # Only carry successor fields. Explicit device zeros avoid host
                    # scalar transfers for learner fields without a reset hook.
                    initial = reset.select(*carry.keys(), strict=False)
                    for key, value in carry.items():
                        if key not in initial:
                            initial[key] = torch.zeros_like(value)
                    carry = initial.where(done, carry)
            if pending is not None:
                pending.commit()
            if profile:
                sampler.end_step()
    return carry, collection


class EpisodeStats:
    """Accumulate compact episode metrics on the device across collection calls.

    With ``split_origins`` (off by default), completed episodes are also
    reported separately by reset origin under
    ``train/episode_native/{episodes,length,return,success}`` and
    ``train/episode_prior/{episodes,length,return,success}`` (``success``
    only when a ``success`` metric exists), alongside the pooled totals.

    Motivation: a learner that resets some finished worlds from archived
    prior-data checkpoints (SAC's ``prior_reset_probability``) starts those
    episodes mid-trajectory, so their length, return, and success are not
    comparable to fresh (``native``) resets and would distort the pooled
    averages. Splitting keeps both populations visible without changing
    collection or training.

    Usage: enable it only when such prior resets are in use — SAC does so
    automatically when ``prior_data`` is set and
    ``prior_reset_probability > 0``; other learners leave it off. The reset
    path must call :meth:`mark_prior` with the worlds it restored from prior
    checkpoints; the tag then sticks to each world until its next episode
    ends (or :meth:`reset` discards it) and is cleared on completion. When
    disabled, no per-world tag is allocated and ``mark_prior`` is a no-op.
    """

    def __init__(self, interval: int = 500, *, split_origins: bool = False) -> None:
        if type(interval) is not int or interval < 1:
            raise ValueError("Episode logging interval must be a positive integer")
        self.interval = interval
        self.split_origins = split_origins
        self.prior: torch.Tensor | None = None
        self.running: torch.Tensor | None = None
        self.group_names: tuple[str, ...] = ()
        self.metric_names: tuple[str, ...] = ()
        self.completed_episodes = 0
        self.steps = 0
        self.frames = 0
        self.totals: dict[str, torch.Tensor] = {}

    def reset(self, env_ids: torch.Tensor) -> None:
        """Discard unfinished statistics for explicitly reset worlds."""
        if self.running is not None:
            self.running[env_ids] = 0
        if self.prior is not None:
            self.prior[env_ids] = False

    def mark_prior(self, selected: torch.Tensor) -> None:
        """Tag the next episode even when its checkpoint is at step zero."""
        if self.prior is not None:
            self.prior.logical_or_(selected.unsqueeze(-1))

    @torch.no_grad()
    def record(self, transition: TensorDict) -> None:
        successor = transition["next"]
        groups, done = successor["reward"], successor["done"]
        metrics = successor.get("metrics", {})
        # Pack terms in group order, then metrics and the executed step count.
        if self.running is None:
            self.group_names = tuple(groups.keys())
            self.metric_names = tuple(metrics.keys())
        terms = [(groups, "reward_active", self.group_names), (metrics, "metric_active", self.metric_names)]
        columns = [data[name] for data, _, names in terms for name in names]
        columns.append(torch.ones_like(done, dtype=torch.float32))
        row = torch.cat(columns, -1)
        if self.running is None:
            self.running = torch.zeros_like(row)
            if self.split_origins:
                self.prior = torch.zeros_like(done)
        self.running.add_(row)
        completed = torch.where(done, self.running, 0)
        values = {
            "completed": done.sum(),
            "episode": completed.sum(0),
            "terminated": (successor["terminated"] & done).sum(),
            "truncated": (successor["truncated"] & done).sum(),
        }
        if self.prior is not None:
            values["prior_count"] = (self.prior & done).sum()
            values["prior_episode"] = torch.where(self.prior, completed, 0).sum(0)
            self.prior.masked_fill_(done, False)
        # Pool active samples across worlds. Always retain raw rewards for returns.
        values["sum"] = row.sum(0)
        if "reward_active" in successor.keys() or "metric_active" in successor.keys():
            dense = torch.ones_like(done)
            masks = []
            for data, key, names in terms:
                active = successor.get(key, {})
                masks.extend(active.get(name, dense.expand_as(data[name])) for name in names)
            mask = torch.cat([*masks, dense], -1)
            values["active"] = torch.where(mask, row, 0).sum(0)
            values["count"] = mask.sum(0)
        else:
            values["active"] = values["sum"].clone()
            values["count"] = torch.full_like(values["sum"], transition.numel(), dtype=torch.long)
        for kind in ("termination", "truncation"):
            for name, flag in successor.get(f"{kind}_terms", {}).items():
                values[f"{kind}/{name}"] = (flag & done).sum()
        for name, value in values.items():
            if name not in self.totals:
                self.totals[name] = value
            else:
                self.totals[name].add_(value)
        self.running.masked_fill_(done, 0)
        self.steps += 1
        self.frames += transition.numel()

    def finish(self, reward_groups) -> dict[str, float | int]:
        """Reduce sums and counts together before dividing. Keep unfinished worlds."""
        packed = torch.cat([v.reshape(-1).double() for v in self.totals.values()])
        reduced = reduce_sum(packed).cpu().split([v.numel() for v in self.totals.values()])
        totals = {k: v.reshape(original.shape).tolist()
                  for (k, original), v in zip(self.totals.items(), reduced, strict=True)}
        frames = self.frames * world_size()
        completed = int(totals["completed"])
        self.completed_episodes += completed
        metrics = {"train/episodes": self.completed_episodes,
                   "train/episodes_in_window": completed}
        labels = [("reward", f"{name}/{term}") for name in self.group_names for term in reward_groups[name].keys]
        reward_width = len(labels)
        labels.extend(("metric", name) for name in self.metric_names)
        for (kind, label), value, count in zip(labels, totals["active"][:-1], totals["count"][:-1], strict=True):
            if count:
                metrics[f"train/{kind}_active/{label}"] = value / count
        metrics["train/reward_mean"] = sum(totals["sum"][:reward_width]) / frames
        if completed:
            episodes = totals["episode"]
            metrics.update({"train/episode_len": episodes[-1] / completed,
                            "train/termination_rate": totals["terminated"] / completed,
                            "train/truncation_rate": totals["truncated"] / completed})
            for (kind, label), value in zip(labels, episodes[:-1], strict=True):
                metrics[f"train/{kind}_episode/{label}"] = value / completed
            for name, group in reward_groups.items():
                metrics[f"train/return/{name}"] = sum(
                    metrics[f"train/reward_episode/{name}/{term}"] for term in group.keys
                )
            metrics["train/return"] = sum(metrics[f"train/return/{name}"] for name in reward_groups)
            for key, value in totals.items():
                if key.startswith(("termination/", "truncation/")):
                    metrics[f"train/{key}"] = value / completed
            if self.split_origins:
                prior = totals["prior_episode"]
                n = int(totals["prior_count"])
                native = [a - b for a, b in zip(episodes, prior, strict=True)]
                for origin, count, sums in (("native", completed - n, native), ("prior", n, prior)):
                    prefix = f"train/episode_{origin}"
                    metrics[f"{prefix}/episodes"] = count
                    if count:
                        metrics[f"{prefix}/length"] = sums[-1] / count
                        metrics[f"{prefix}/return"] = sum(sums[:reward_width]) / count
                        if ("metric", "success") in labels:
                            metrics[f"{prefix}/success"] = sums[labels.index(("metric", "success"))] / count
        self.steps = self.frames = 0
        self.totals.clear()
        return metrics
