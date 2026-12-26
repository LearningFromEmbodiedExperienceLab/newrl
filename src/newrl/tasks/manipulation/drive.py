"""Reach a ground target with the base, steered by velocity commands."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import TYPE_CHECKING, ClassVar, Self, override

import torch
from tensordict import TensorDict

from newrl.core.mdp import RewardBounds
from newrl.mdp.rewards.common import weighted_bounds
from newrl.utils.config import runtime_field

from .external_command import ExternalCommandMDP

if TYPE_CHECKING:
    from newrl.core.scene import Scene


def target_offset(
    physical_state: TensorDict,
    mdp_state: TensorDict,
    entity: str,
    root_index: int,
) -> torch.Tensor:
    """``mdp_state["target_xy"]`` relative to the base, in its yaw frame."""
    from newrl.utils.math import quat_rotate_inverse, yaw_quat

    pose = physical_state[entity, "body_pose_w"][..., root_index, :]
    offset = mdp_state["target_xy"] - pose[..., :2]
    planar = torch.cat((offset, torch.zeros_like(offset[..., :1])), -1)
    return quat_rotate_inverse(yaw_quat(pose[..., 3:7]), planar)[..., :2]


@dataclass
class DriveToTargetMDP(ExternalCommandMDP):
    """Drive the base to a ground target sampled around its spawn.

    The simplest downstream task for a frozen locomotion controller: one goal,
    no objects, and a cost a planner reads directly, so a failure points at the
    command loop rather than at contact or manipulation.
    """

    target_range: tuple[float, float] = (2.0, 6.0)

    def __post_init__(self) -> None:
        super().__post_init__()
        low, high = self.target_range
        if not 0 < low <= high < float("inf"):
            raise ValueError("target_range must be a finite, ordered positive range")

    @override
    def initial_state(
        self, num_envs: int, action_dim: int, device: torch.device
    ) -> TensorDict:
        state = super().initial_state(num_envs, action_dim, device)
        state["target_xy"] = state["velocity_command"].new_zeros((num_envs, 2))
        return state

    @property
    @override
    def replay_fields(self) -> tuple[str, ...]:
        return (*super().replay_fields, "target_xy")

    @override
    def prepare_reset(
        self, mdp_state: TensorDict, ids: torch.Tensor | slice
    ) -> tuple[TensorDict, dict[str, TensorDict]]:
        state, poses = super().prepare_reset(mdp_state, ids)
        spawn = poses[self.entity]["root_pose"][:, :2]
        # A bearing and a distance, so targets spread evenly in every direction
        # instead of clustering along the diagonals of a box.
        samples, rng = self._uniform(state["reset_rng"][ids], 2, spawn.dtype)
        state["reset_rng"][ids] = rng
        low, high = self.target_range
        bearing = (2 * torch.pi) * samples[:, 0]
        distance = low + (high - low) * samples[:, 1]
        offset = torch.stack((distance * bearing.cos(), distance * bearing.sin()), -1)
        state["target_xy"][ids] = spawn + offset
        return state, poses


@dataclass(frozen=True)
class _TargetTerm:
    """Shared binding for terms reading the target through the base pose."""

    entity: str = "robot"
    root_body: str = "base_link"
    _root_index: int | None = runtime_field()

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "body_pose_w")})

    def _initialize(self, scene: "Scene") -> Self:
        (index,), _ = scene.entities[self.entity].find_bodies(self.root_body)
        return replace(self, _root_index=index)

    def _offset(
        self, physical_state: TensorDict, mdp_state: TensorDict
    ) -> torch.Tensor:
        if self._root_index is None:
            raise RuntimeError(f"Bind {type(self).__name__} to a scene first")
        return target_offset(physical_state, mdp_state, self.entity, self._root_index)


@dataclass(frozen=True)
class TargetOffset(_TargetTerm):
    """The target in the base's yaw frame, with its distance."""

    shape: ClassVar[torch.Size] = torch.Size((3,))

    def __call__(
        self, physical_state: TensorDict, mdp_state: TensorDict
    ) -> torch.Tensor:
        offset = self._offset(physical_state, mdp_state)
        return torch.cat((offset, offset.norm(dim=-1, keepdim=True)), -1)


@dataclass(frozen=True)
class TargetDistance(_TargetTerm):
    """Penalize the distance left to the target, capped.

    ``-w min(d, cap) / cap``. The cap bounds the per-step penalty so the reward
    range stays finite, and makes the slope independent of how far out the
    target was sampled.
    """

    weight: float = 1.0
    cap: float = 6.0

    def __post_init__(self) -> None:
        if not isfinite(self.cap) or self.cap <= 0:
            raise ValueError("TargetDistance cap must be finite and positive")

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight, 1.0)

    def __call__(
        self, physical_state: TensorDict, mdp_state: TensorDict
    ) -> torch.Tensor:
        offset = self._offset(physical_state, mdp_state)
        # Floor the squared norm so the gradient stays finite at the target.
        distance = offset.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        return -self.weight * distance.clamp_max(self.cap) / self.cap
