"""Collect, record and sample transitions for off-policy learners."""

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from newrl.algos.rollout import EpisodeStats, collect_rollout
from newrl.core.hindsight import Hindsight
from newrl.core.learners import CollectionStats, TrainingLearner

from .batch import stack_groups
from .normalization import EmpiricalNormalization
from .prior import load_prior
from .replay import (
    ReplayBuffer, ReplaySymmetry, compact_observations, make_hindsight, sample_replay_batches,
)
from .reward_units import RewardUnits

if TYPE_CHECKING:
    from newrl.core.env import StatefulEnvironment


class OffPolicyExperience:
    """Online replay, optional prior data and hindsight relabeling behind one learner.

    The learner keeps its config and update logic. It owns one of these objects
    and forwards ``collect`` and ``record`` to it. ``window`` is the longest
    window it samples. Collection also updates the learner's observation
    normalizers and ``units``.

    Not an ``nn.Module``: replay is not checkpointed, and the learner registers
    the normalizers.
    """

    def __init__(
        self, num_envs: int, action_dim: int, *, window: int, buffer_steps: int,
        policy_norm: EmpiricalNormalization, critic_norm: EmpiricalNormalization,
        policy_obs_keys: tuple[str, ...], critic_obs_keys: tuple[str, ...],
        device: torch.device | str,
        units: RewardUnits | None = None,
        symmetry_augmentation: bool = False,
        her_ratio: float = 0.0,
        prior_data: str | None = None,
        prior_data_ratio: float = 0.0,
        prior_reset_probability: float = 0.0,
        prior_fraction: float = 1.0,
        prior_fraction_seed: int = 0,
    ) -> None:
        if prior_data is not None and units is None:
            raise ValueError("Prior data needs reward units to compute recorded returns")
        self.num_envs, self.action_dim, self.device = num_envs, action_dim, device
        self.window, self.buffer_steps = window, buffer_steps
        self.observations = ((policy_norm, policy_obs_keys), (critic_norm, critic_obs_keys))
        self.units = units
        self.symmetry_augmentation, self.her_ratio = symmetry_augmentation, her_ratio
        self.prior_data, self.prior_data_ratio = prior_data, prior_data_ratio
        self.prior_reset_probability = prior_reset_probability
        self.prior_fraction, self.prior_fraction_seed = prior_fraction, prior_fraction_seed
        self.episode_stats = EpisodeStats(split_origins=prior_data is not None and prior_reset_probability > 0)
        # Built from the environment at the first collection.
        self.replay: ReplayBuffer | None = None
        self.prior: ReplayBuffer | None = None
        self.hindsight: Hindsight | None = None
        self._clear_moments()

    @property
    def prior_ratio(self) -> float:
        """Fraction of each sampled batch that comes from prior data."""
        return 0.0 if self.prior is None else self.prior_data_ratio

    def collect(
        self, env: "StatefulEnvironment", learner: TrainingLearner, steps: int, carry: TensorDict,
    ) -> tuple[TensorDict, CollectionStats]:
        """Run ``learner`` for ``steps`` transitions per world, recording each through ``learner.record``."""
        if self.replay is None:
            self._build(env)
        self._clear_moments()
        carry, stats = collect_rollout(
            env, learner, steps, carry, self.episode_stats, reset_fn=self._reset_after_done,
        )
        # Fold the statistics in once, so acting saw fixed normalizers throughout.
        for (norm, _), moments in zip(self.observations, self._moments, strict=True):
            norm.sum.mul_(norm.decay).add_(moments[0])
            norm.sum_sq.mul_(norm.decay).add_(moments[1])
            norm.count.mul_(norm.decay).add_(steps * env.num_envs)
        return carry, stats

    @torch.no_grad()
    def record(self, transition: TensorDict) -> None:
        """Store the retained fields of one environment step and accumulate its statistics."""
        row = transition.select(
            "observation", "action", ("mdp_state", "episode_step"),
            ("next", "observation"), ("next", "reward"), ("next", "terminated"), ("next", "done"),
        )
        if self.hindsight is not None and self.hindsight.fields:
            memory = transition["next", "mdp_state"].select(*self.hindsight.fields)
            if self.episode_stats.split_origins:
                prior = self.episode_stats.prior
                memory["prior_reset"] = prior if prior is not None else torch.zeros_like(transition["next", "done"])
            row["hindsight"] = memory
        if self.replay.storage is None:
            self.replay.build(row)
        self.replay.add(row)
        for (_, keys), moments in zip(self.observations, self._moments, strict=True):
            values = stack_groups(transition["observation"], keys).float()
            moments[0].add_(values.sum(0))
            moments[1].add_(values.square().sum(0))
        if self.units is not None:
            self.units.update(transition["next", "reward"], transition["next", "done"])

    def sample(
        self, batch_size: int, window: int, count: int, *, metrics: dict[str, torch.Tensor] | None = None,
    ) -> tuple[tuple[TensorDict, ...], int]:
        """Return ``count`` batches of windows and the online prefix length of each, reflections included.

        Relabeling statistics are written to ``metrics``.
        """
        return sample_replay_batches(
            self.replay, self.prior, batch_size, self.prior_data_ratio, window, count,
            hindsight=self.hindsight, her_ratio=self.her_ratio, metrics=metrics,
        )

    def _clear_moments(self) -> None:
        self._moments = [norm.sum.new_zeros((2, *norm.sum.shape)) for norm, _ in self.observations]

    def _build(self, env: "StatefulEnvironment") -> None:
        if self.her_ratio:
            self.hindsight = make_hindsight(env, self.buffer_steps, self.window)
        (_, policy_keys), (_, critic_keys) = self.observations
        self.replay = ReplayBuffer(
            self.buffer_steps, self.num_envs, self.device,
            compact=compact_observations(env),
            symmetry=ReplaySymmetry(env, policy_keys + critic_keys) if self.symmetry_augmentation else None,
        )
        if self.prior_data is not None:
            self.prior = self._load_prior(env)

    def _load_prior(self, env: "StatefulEnvironment") -> ReplayBuffer:
        # The archive carries its own layout, compact fields included.
        prior = load_prior(self.prior_data, env)
        data = prior.storage
        if data["action"].shape[-1] != self.action_dim:
            raise ValueError("Prior action dimensions do not match the environment")
        for key in ("observation", ("next", "observation")):
            for name, (norm, keys) in zip(("policy", "critic"), self.observations, strict=True):
                if stack_groups(data[key], keys).shape[-1] != norm.sum.numel():
                    raise ValueError(f"Prior {name} observation dimensions do not match the environment")
        if set(data["next", "reward"].keys()) != set(self.units.groups):
            raise ValueError("Prior reward groups do not match the environment")
        if self.prior_reset_probability:
            if not prior.checkpoint_rows:
                raise ValueError("Prior resets require a checkpointed archive")
            missing = set(env.mdp.replay_fields) - set(prior.checkpoint_rows[0][1].keys())
            if missing:
                raise ValueError(f"Rebuild prior checkpoints with missing MDP fields: {sorted(missing)}")
        prior.subsample_envs(self.prior_fraction, self.prior_fraction_seed)
        prior.compute_return(self.units.gamma, self.units.group_rewards)
        prior.to(self.device)
        return prior

    @torch.no_grad()
    def _reset_after_done(self, env: "StatefulEnvironment", done: torch.Tensor) -> TensorDict:
        """Reset completed worlds, optionally restoring states from prior data."""
        ids = done.nonzero(as_tuple=True)[0]
        if self.prior is None or self.prior_reset_probability == 0:
            return env.reset(ids)
        selected = done & (torch.rand_like(done.float()) < self.prior_reset_probability)
        # Reset all completed worlds once, then overwrite the selected subset
        # with prior checkpoints. This preserves non-completed worlds.
        result = env.reset(ids)
        ids = selected.nonzero(as_tuple=True)[0]
        if ids.numel():
            sim, mdp = self.prior.sample_checkpoints(
                ids.numel(), env.device, row_sampler=getattr(env.mdp, "prior_reset_rows", None))
            prepare = getattr(env.mdp, "prepare_prior_reset", None)
            if prepare is not None:
                mdp = prepare(mdp, env.mdp_state[ids])
            result = env.reset_to(sim, mdp, env_ids=ids).where(selected, result)
            self.episode_stats.mark_prior(selected)
        return result
