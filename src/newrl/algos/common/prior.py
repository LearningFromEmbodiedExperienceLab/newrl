"""Score recorded transitions with the training MDP, without advancing physics."""

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from newrl.algos.common.replay import ReplayBuffer
from newrl.mdp.rewards import JointAcc2
from newrl.utils.nan_guard import check_finite

if TYPE_CHECKING:
    from newrl.core.env import StatefulEnvironment


def record_reward_fields(env: "StatefulEnvironment") -> None:
    """Expose the reward inputs already read by the scene on every successor."""
    fields = set(env.scene.output_physical_fields)
    required = env.mdp.reward_fields
    if required is None:
        plan = env.scene.physical_read_plan
        fields.update((entity, key) for entity, keys in plan.items() for key in keys)
    else:
        fields.update(required)
    env.scene.output_physical_fields = tuple(sorted(fields))


def _history(data: TensorDict, values: torch.Tensor, depth: int, name: str) -> torch.Tensor:
    """Shift recorded values only across consecutive decisions in the same episode."""
    steps = data["mdp_state", "episode_step"]
    history = values.new_zeros((*data.batch_size, depth, values.shape[-1]))
    contiguous = torch.ones_like(steps, dtype=torch.bool)
    for lag in range(1, depth + 1):
        contiguous[:lag] = False
        contiguous[lag:] &= (steps[lag:] == steps[:-lag] + lag) & ~data["next", "done"][:-lag]
        if ((steps >= lag) & ~contiguous).any():
            raise ValueError(f"missing decision-time {name} at a trajectory boundary")
        history[lag:, :, -lag] = torch.where(contiguous[lag:], values[:-lag], 0)
    return history


@torch.no_grad()
def load_prior(path: str | Path, env: "StatefulEnvironment") -> ReplayBuffer:
    """Replace archived reward columns before computing returns or mixing replay."""
    prior = ReplayBuffer.from_rollout(path)
    data = prior.storage
    physical = data["next"].get("physical_state", TensorDict({}, data.batch_size))
    memory = (torch.stack([state for _, state in prior.checkpoint_rows])
              if prior.checkpoint_rows else data["mdp_state"].copy())
    terms = [term for group in env.mdp.rewards.values() for _, term in group.terms]
    fields = env.mdp.reward_fields
    missing = (["undeclared reward physical_fields"] if fields is None else
               ["/".join(key) for key in sorted(fields) if key not in physical.keys(True, True)])
    history = {name: term for term in terms for name in getattr(term, "state_history", {})
               if name not in memory.keys()}
    depth = max((getattr(term, "action_history_steps", 0) for term in terms), default=0)
    try:
        derived = {}
        for name, term in history.items():
            if isinstance(term, JointAcc2) and (term.entity, "joint_vel") in physical.keys(True, True):
                # JointAcc2 masks episode step zero, where no predecessor exists.
                derived[name] = _history(data, physical[term.entity, "joint_vel"], 1, name).squeeze(-2)
            else:
                missing.append(name)
        if missing:
            raise ValueError(f"missing reward inputs {missing}")
        if depth and ("action_history" not in memory or memory["action_history"].size(-2) < depth):
            derived["action_history"] = _history(data, data["action"], depth, "action_history")
        for name, value in derived.items():
            memory[name] = value
            for row, (_, state) in enumerate(prior.checkpoint_rows):
                state[name] = value[row]
        memory["action"] = memory["commanded_action"] = data["action"]
        rewards = []
        for state, successor in zip(memory.flatten(0, 1).split(8192),
                                    physical.flatten(0, 1).split(8192), strict=True):
            reward = env.mdp.compute_reward(successor.to(env.device), state.to(env.device))
            rewards.append(reward.cpu())
    except (KeyError, ValueError) as error:
        raise ValueError(
            f"Cannot relabel prior {path}: {error}. Amend scripts/rollout.py or your prior generation "
            "pipeline to record the required successor physical fields and decision-time MDP state."
        ) from error
    reward = torch.cat(rewards).reshape(data.batch_size)
    check_finite(reward, f"recomputed rewards for {path}")
    data["next", "reward"] = reward
    # Archive-only inputs must not enter GPU replay or change the mixed batch schema.
    data["next"].pop("physical_state", None)
    data["mdp_state"] = data["mdp_state"].select("episode_step")
    return prior


@torch.no_grad()
def prior_advantages(
    learner, batch: TensorDict, action: torch.Tensor, aggregate: Callable[[torch.Tensor], torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Compare policy and recorded actions on prior states in discounted average reward units.

    ``aggregate`` reduces ``[..., critics, heads]`` values as the learner's actor objective does.
    """
    from newrl.algos.common.batch import stack_groups
    from newrl.algos.common.policy_evaluation import aggregate_critics

    cfg, prior = learner.cfg, learner.experience.prior
    support = learner._support()
    scale = learner.units.divisor() * (1 - cfg.gamma)

    def values(critic, obs, act, reduce):
        return reduce(critic.values(critic(obs, act), support))[..., :-1] * scale

    obs = learner.critic_norm.normalize(stack_groups(batch["observation"], cfg.critic_obs_keys))
    policy = values(learner.critic, obs, action, aggregate)
    recorded = values(learner.critic, obs, batch["action"], aggregate)
    complete = batch["return_complete"].squeeze(-1)
    metrics = {"prior/return_complete_fraction": complete.float().mean()}

    def log(name, advantage):
        metrics[f"prior/{name}"] = advantage.sum(-1).mean()
        for i, group in enumerate(learner.units.groups):
            metrics[f"prior/{name}/{group}"] = advantage[:, i].mean()

    log("action_advantage", policy - recorded)
    gap = policy - batch["return_to_go"] * (1 - cfg.gamma)
    if complete.any():
        log("online_advantage", gap[complete])
    if not complete.all():
        # A single target-policy draw per recorded boundary. Reuse actor noise
        # to keep diagnostics from changing the training RNG stream.
        index = batch["return_end"].squeeze(-1)
        rows, worlds = index // prior.num_envs, index % prior.num_envs
        end = prior.storage[rows, worlds]
        if prior.compact:
            prior._resolve(end, rows, worlds)
        symmetry = learner.experience.replay.symmetry
        if symmetry is not None:
            end = symmetry.pair(end[::2])
        successor = end["next", "observation"]
        inputs = learner.policy_norm.normalize(stack_groups(successor, cfg.policy_obs_keys))
        mean, std = learner.actor_target(inputs)
        target_action = mean + std * batch["policy_noise"]
        target_obs = learner.critic_norm.normalize(stack_groups(successor, cfg.critic_obs_keys))
        target = values(learner.critic_target, target_obs, target_action,
                        partial(aggregate_critics, aggregation=cfg.target_q_aggregation))
        length = end["mdp_state", "episode_step"] - batch["mdp_state", "episode_step"] + 1
        gap = gap - torch.where(complete[:, None], 0., cfg.gamma ** length * target)
    log("bootstrapped_advantage", gap)
    return metrics
