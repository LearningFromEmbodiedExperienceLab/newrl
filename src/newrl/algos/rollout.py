"""Stream environment transitions to learner-owned storage and episode statistics.

The environment is not auto-reset. This collector asks the policy to write
whatever it wants into the step, then records the environment outcome. The
successor observation is kept for that step, and finished worlds are replaced
with their reset observation before the next action. With the environment's
NaN guard enabled, non-finite policy outputs raise before they can be stepped
or recorded.
"""

from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch

from newrl.core.learners import TrainingLearner, CollectionStats
from newrl.utils.distributed import reduce_sum, world_size
from newrl.utils.nan_guard import check_finite

from tensordict import TensorDict

if TYPE_CHECKING:
    from newrl.core.env import StatefulEnvironment


_ENDING_FIELDS = ("reward", "terminated", "truncated", "done", "termination_terms", "truncation_terms")


def learner_reset(policy: "TrainingLearner | None", carry: TensorDict) -> TensorDict:
    """Initialize learner-owned carry fields on an environment reset observation.

    A learner that carries its own state across steps, such as a recurrent
    module, implements ``reset(carry)`` and fills that state for every world.
    Callers apply the result to the worlds they reset. Fields a learner does not
    claim are zeroed for reset worlds instead.
    """
    hook = getattr(policy, "reset", None)
    return carry if hook is None else hook(carry)


def collect_rollout(
    env: "StatefulEnvironment",
    policy: TrainingLearner,
    steps: int,
    carry: TensorDict,
    stats: "EpisodeStats",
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
    # Overlap a one-bit empty-mask check with the existing record guard.
    # Without a ready result, replay the mask rather than waiting on the GPU.
    probe = masked and env.nan_guard and env.device.type == "cuda"
    if probe:
        any_done = torch.empty((), dtype=torch.bool, pin_memory=True)
        ready = torch.cuda.Event()
    for _ in range(steps):
        profile = sampler is not None and sampler.begin_step()
        with sampler.stage("policy_act") if profile else nullcontext():
            step = policy.act(carry.copy())
        if env.nan_guard:
            with sampler.stage("policy_guard") if profile else nullcontext():
                check_finite(step, "policy output")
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
                check_finite(transition, "recorded transition")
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
                reset = env.reset_masked(done) if finished is None else env.reset(finished)
                reset = learner_reset(policy, reset)
            with sampler.stage("carry") if profile else nullcontext():
                # Only carry successor fields. Explicit device zeros avoid host
                # scalar transfers for learner fields without a reset hook.
                initial = reset.select(*carry.keys(), strict=False)
                for key, value in carry.items():
                    if key not in initial:
                        initial[key] = torch.zeros_like(value)
                carry = initial.where(done, carry)
        if profile:
            sampler.end_step()
    return carry, collection


class EpisodeStats:
    """Accumulate compact episode metrics on the device across collection calls."""

    def __init__(self, interval: int = 500) -> None:
        if type(interval) is not int or interval < 1:
            raise ValueError("Episode logging interval must be a positive integer")
        self.interval = interval
        self.returns: torch.Tensor | None = None
        self.completed_episodes = 0
        self.steps = 0
        self.frames = 0
        self.totals: dict[str, torch.Tensor] = {}

    def reset(self, env_ids: torch.Tensor) -> None:
        """Discard unfinished episode returns for explicitly reset worlds."""
        if self.returns is not None:
            self.returns[env_ids] = 0

    def record(self, transition: TensorDict) -> None:
        successor = transition["next"]
        groups, done = successor["reward"], successor["done"]
        reward = (torch.cat([group.sum(-1, keepdim=True) for group in groups.values()], -1)
                  if len(groups.keys()) else done.new_zeros((*done.shape[:-1], 0), dtype=torch.float32))
        if self.returns is None:
            self.returns = torch.zeros_like(reward)
        self.returns.add_(reward)
        completed_returns = torch.where(done, self.returns, 0)
        values = {
            "completed": done.sum(),
            "reward": reward.sum(),
            "length": torch.where(done, transition["mdp_state", "episode_step"] + 1, 0).sum(),
            "terminated": (successor["terminated"] & done).sum(),
            "truncated": (successor["truncated"] & done).sum(),
        }
        for index, (name, group) in enumerate(groups.items()):
            values[f"return/{name}"] = completed_returns[:, index].sum()
            values[f"terms/{name}"] = group.sum(0)
        for name, value in successor.get("metrics", {}).items():
            values[f"metrics/{name}"] = value.sum()
        for kind in ("termination", "truncation"):
            for name, flag in successor.get(f"{kind}_terms", {}).items():
                values[f"{kind}/{name}"] = (flag & done).sum()
        for name, value in values.items():
            if name not in self.totals:
                self.totals[name] = value
            else:
                self.totals[name].add_(value)
        self.returns.masked_fill_(done, 0)
        self.steps += 1
        self.frames += transition.numel()

    def finish(self, reward_groups) -> dict[str, float | int]:
        """Close the current window, preserving returns for unfinished worlds."""
        totals = {name: reduce_sum(value).tolist() for name, value in self.totals.items()}
        frames = self.frames * world_size()
        completed = int(totals["completed"])
        self.completed_episodes += completed
        metrics = {"train/episodes": self.completed_episodes,
                   "train/episodes_in_window": completed,
                   "train/reward_mean": totals["reward"] / frames}
        if completed:
            metrics.update({"train/episode_len": totals["length"] / completed,
                            "train/termination_rate": totals["terminated"] / completed,
                            "train/truncation_rate": totals["truncated"] / completed,
                            "train/return": sum(totals[f"return/{name}"] for name in reward_groups) / completed})
            for name in reward_groups:
                metrics[f"train/return/{name}"] = totals[f"return/{name}"] / completed
            for key, value in totals.items():
                if key.startswith(("termination/", "truncation/")):
                    metrics[f"train/{key}"] = value / completed
        for key, value in totals.items():
            if key.startswith("metrics/"):
                metrics[f"train/{key}"] = value / frames
        for name, group in reward_groups.items():
            for term, value in zip(group.keys, totals[f"terms/{name}"], strict=True):
                metrics[f"train/reward_terms/{name}/{term}"] = value / frames
        self.steps = self.frames = 0
        self.totals.clear()
        return metrics
