"""Whole-body orientation and velocity regularizers."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Self, TYPE_CHECKING

import torch
from tensordict import TensorDict

from newrl.core.mdp import RewardBounds
from newrl.utils.config import runtime_field

from ..observations import BodyAngularVelocity, BodyLinearVelocity
from .common import weighted_bounds

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass(frozen=True)
class BodyUpright:
    """Reward the body's up axis aligning with world up, in ``[0, 1]`` per body.

    Uses ``-projected_gravity_z`` (1 when upright, 0 at 90° or inverted). Multiple
    bodies are averaged. ``weight`` scales that unit score.
    """

    entity: str
    body_names: str | Sequence[str]
    weight: float = 1.0
    preserve_order: bool = field(default=False, kw_only=True)
    _indices: torch.Tensor | None = runtime_field()

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(self.weight, 1.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "projected_gravity")})

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        selected, _ = scene.entities[self.entity].find_bodies(self.body_names, self.preserve_order)
        return replace(self, _indices=torch.tensor(selected, device=scene.entities[self.entity].body_indices.device, dtype=torch.long))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        gravity = physical_state[self.entity, "projected_gravity"].index_select(-2, self._indices)
        upright = (-gravity[..., 2]).clamp(0.0, 1.0)
        return self.weight * upright.mean(dim=-1, keepdim=True)


@dataclass(frozen=True)
class BodyAngularVelocity2:
    """Penalize squared angular velocity after scaling each axis in the chosen frame."""

    entity: str
    body_names: str | Sequence[str]
    weight: float
    axis: tuple[float, float, float] = (1.0, 1.0, 1.0)
    frame: str = "world"
    preserve_order: bool = field(default=False, kw_only=True)
    _velocity: BodyAngularVelocity | None = runtime_field()
    _axis: torch.Tensor | None = runtime_field()

    def __post_init__(self) -> None:
        if len(self.axis) != 3 or not all(isfinite(scale) for scale in self.axis):
            raise ValueError("axis must contain three finite component scales")
        self._velocity_term()

    def _velocity_term(self) -> BodyAngularVelocity:
        return BodyAngularVelocity(
            self.entity, self.body_names, frame=self.frame, preserve_order=self.preserve_order
        )

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight if any(self.axis) else 0.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return self._velocity_term().physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        velocity = self._velocity_term()._initialize(scene)
        device = scene.entities[self.entity].body_indices.device
        return replace(self, _velocity=velocity, _axis=torch.tensor(self.axis, device=device))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        velocity = self._velocity(physical_state, mdp_state)
        squared_speed = (velocity * self._axis).square().sum(dim=(-2, -1))
        return -self.weight * squared_speed.unsqueeze(-1)


@dataclass(frozen=True)
class BodyLinearVelocity2:
    """Penalize squared linear velocity after scaling each axis in the chosen frame."""

    entity: str
    body_names: str | Sequence[str]
    weight: float
    axis: tuple[float, float, float] = (1.0, 1.0, 1.0)
    frame: str = "world"
    preserve_order: bool = field(default=False, kw_only=True)
    _velocity: BodyLinearVelocity | None = runtime_field()
    _axis: torch.Tensor | None = runtime_field()

    def __post_init__(self) -> None:
        if len(self.axis) != 3 or not all(isfinite(scale) for scale in self.axis):
            raise ValueError("axis must contain three finite component scales")
        self._velocity_term()

    def _velocity_term(self) -> BodyLinearVelocity:
        return BodyLinearVelocity(
            self.entity, self.body_names, frame=self.frame, preserve_order=self.preserve_order
        )

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight if any(self.axis) else 0.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return self._velocity_term().physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        velocity = self._velocity_term()._initialize(scene)
        device = scene.entities[self.entity].body_indices.device
        return replace(self, _velocity=velocity, _axis=torch.tensor(self.axis, device=device))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        velocity = self._velocity(physical_state, mdp_state)
        squared_speed = (velocity * self._axis).square().sum(dim=(-2, -1))
        return -self.weight * squared_speed.unsqueeze(-1)