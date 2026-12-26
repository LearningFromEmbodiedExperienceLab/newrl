"""Shared regularizers and joint-selection helpers for reward terms."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import inf
from typing import ClassVar, Self, TYPE_CHECKING, override

import torch
from tensordict import TensorDict

from newrl.core.mdp import RewardBounds
from newrl.utils.config import runtime_field

if TYPE_CHECKING:
    from newrl.core.scene import Entity, Scene


def weighted_bounds(weight: float, maximum: float = inf) -> RewardBounds:
    """Bounds for a weighted quantity between zero and maximum, paid at any step."""
    if weight == 0:
        return RewardBounds(0.0, 0.0)
    endpoint = weight * maximum
    return RewardBounds(min(0.0, endpoint), max(0.0, endpoint))


def resolve_joint_indices(
    entity: "Entity",
    joint_names: str | Sequence[str],
    preserve_order: str | Sequence[str] = False,
) -> torch.Tensor:
    """Full-match joint labels, or their final path component, in scene order."""
    try:
        selected, _ = entity.find_joints(joint_names, preserve_order)
    except ValueError as exc:
        raise ValueError(f"Invalid joint selection {joint_names!r}: {exc}") from exc
    return torch.tensor(selected, device=entity.joint_qd_indices.device, dtype=torch.long)


@dataclass(frozen=True)
class JointTerm:
    weight: float
    entity: str = "robot"
    joint_names: str | Sequence[str] = ".*"
    preserve_order: bool = field(default=False, kw_only=True)
    _indices: torch.Tensor | None = runtime_field()

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "joint_vel")})

    def _initialize(self, scene: "Scene") -> Self:
        entity = scene.entities[self.entity]
        indices = resolve_joint_indices(entity, self.joint_names, self.preserve_order)
        return replace(self, _indices=indices)

    def _select(self, values: torch.Tensor) -> torch.Tensor:
        if self._indices is None:
            raise RuntimeError("Bind the joint term to a scene before evaluating it")
        return values.index_select(-1, self._indices)

    def _velocity(self, physical_state: TensorDict) -> torch.Tensor:
        return self._select(physical_state[self.entity, "joint_vel"])


@dataclass(frozen=True)
class Survival:
    """Constant reward on every transition, including terminal transitions."""

    weight: float = 1.0
    physical_fields: ClassVar[frozenset] = frozenset()

    @property
    def bounds(self) -> RewardBounds:
        return RewardBounds(self.weight, self.weight)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return torch.full_like(mdp_state["episode_step"], self.weight, dtype=torch.float32)


@dataclass(frozen=True)
class ActionRate:
    """Penalize the squared finite difference of normalized actions per environment.

    ``order=1`` penalizes the change from the previous action, ``order=2`` the
    second difference ``a - 2 a[-1] + a[-2]`` (action jerk).
    """

    weight: float
    order: int = 1
    physical_fields: ClassVar[frozenset] = frozenset()

    def __post_init__(self) -> None:
        if self.order not in (1, 2):
            raise ValueError("ActionRate order must be 1 or 2")

    @property
    def action_history_steps(self) -> int:
        return self.order

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        history = mdp_state["action_history"]
        delta = mdp_state["action"] - history[..., -1, :]
        if self.order == 2:
            delta = delta - (history[..., -1, :] - history[..., -2, :])
        return -self.weight * delta.square().sum(dim=-1, keepdim=True)