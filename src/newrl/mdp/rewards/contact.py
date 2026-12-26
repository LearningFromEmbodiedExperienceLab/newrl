"""Contact load, slip, and landing penalties."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import cos, inf, isfinite, radians
from typing import Self, TYPE_CHECKING

import torch
from tensordict import TensorDict

from newrl.core.mdp import RewardBounds
from newrl.utils.config import runtime_field

from ..observations import BodyLinearVelocity
from .common import weighted_bounds

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass(frozen=True)
class FootSlip:
    """Penalize horizontal foot body velocity while the foot carries load."""

    sensor: str
    weight: float
    _velocity: BodyLinearVelocity | None = runtime_field()

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        fields = frozenset({(self.sensor, "loaded")})
        return (
            fields
            if self._velocity is None
            else fields | self._velocity.physical_fields
        )

    def _initialize(self, scene: "Scene") -> Self:
        config = scene.sensors[self.sensor].config
        velocity = BodyLinearVelocity(config.entity, config.body_names)._initialize(
            scene
        )
        return replace(self, _velocity=velocity)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        velocity = self._velocity(physical_state, mdp_state)
        loaded = physical_state[self.sensor, "loaded"]
        speed_sq = velocity[..., :2].square().sum(-1)
        return -self.weight * (speed_sq * loaded).sum(-1, keepdim=True)


@dataclass(frozen=True)
class StanceFootTilt:
    """Penalize loaded feet whose local +Z tilts away from world up.

    Sum the cosine shortfall beyond the tolerance. Yaw and swing are free.
    The sensor must select foot bodies whose +Z is normal to the sole.
    """

    sensor: str
    weight: float
    tolerance_deg: float = 10.0
    entity: str = "robot"
    _indices: torch.Tensor | None = runtime_field()

    def __post_init__(self) -> None:
        if not 0 <= self.tolerance_deg <= 90:
            raise ValueError("StanceFootTilt tolerance_deg must be between 0 and 90")

    @property
    def bounds(self) -> RewardBounds:
        maximum = 1.0 + cos(radians(self.tolerance_deg))
        return weighted_bounds(-self.weight, inf if self._indices is None else len(self._indices) * maximum)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.sensor, "loaded"), (self.entity, "projected_gravity")})

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        sensor = scene.sensors[self.sensor]
        if sensor.config.entity != self.entity:
            raise ValueError(f"StanceFootTilt sensor {self.sensor!r} must observe {self.entity!r}")
        indices = torch.tensor(sensor.local_indices, device=sensor.body_ids.device, dtype=torch.long)
        return replace(self, _indices=indices)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        gravity_z = physical_state[self.entity, "projected_gravity"][..., 2].index_select(-1, self._indices)
        loaded = physical_state[self.sensor, "loaded"]
        excess = (cos(radians(self.tolerance_deg)) + gravity_z.clamp(-1.0, 1.0)).relu()
        return -self.weight * (loaded * excess).sum(-1, keepdim=True)


@dataclass(frozen=True)
class UndesiredContact:
    """Penalize each configured body loaded against the sensor's counterpart."""

    sensor: str
    weight: float
    _num_bodies: int | None = runtime_field()

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight, inf if self._num_bodies is None else self._num_bodies)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.sensor, "loaded")})

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        return replace(self, _num_bodies=scene.sensors[self.sensor].body_ids.shape[-1])

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        loaded = physical_state[self.sensor, "loaded"]
        return -self.weight * loaded.sum(dim=-1, keepdim=True).float()


@dataclass(frozen=True)
class SoftLandingForce:
    """Penalize touchdown force above a deadband, not stance load.

    Reads ``impact_force_w``. Each body's excess over ``threshold`` (newtons)
    is summed. Landings at or below the deadband cost nothing.
    The named sensor must track contact history (air time, first contact, or
    touchdown pose).
    """

    sensor: str
    weight: float
    threshold: float
    entity: str = "robot"
    body_names: str | Sequence[str] = field(default=".*", kw_only=True)
    _indices: torch.Tensor | None = runtime_field()

    def __post_init__(self) -> None:
        if not isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("SoftLandingForce threshold must be finite and nonnegative")

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.sensor, "impact_force_w")})

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        sensor = scene.sensors[self.sensor]
        if sensor.config.entity != self.entity:
            raise ValueError(
                f"SoftLandingForce entity {self.entity!r} does not match sensor "
                f"{self.sensor!r} entity {sensor.config.entity!r}"
            )
        slots, _ = sensor.find_bodies(self.body_names)
        return replace(
            self,
            _indices=torch.tensor(slots, device=sensor.body_ids.device, dtype=torch.long),
        )

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        if self._indices is None:
            raise RuntimeError("Bind SoftLandingForce to a scene before evaluating it")
        force = physical_state[self.sensor, "impact_force_w"].index_select(
            physical_state.ndim, self._indices
        )
        excess = (force.norm(dim=-1) - self.threshold).relu()
        return -self.weight * excess.sum(dim=-1, keepdim=True)


@dataclass(frozen=True)
class SoftLandingSpeed:
    """Penalize downward foot speed at touchdown.

    Relic's ``foot_impact_penalty_2``. Each foot that makes first contact
    during the control step pays for the squared excess world-frame downward
    linear speed (negative ``z``) above ``threshold`` (m/s). Upward motion at
    touchdown is free. Landings at or below the deadband cost nothing.
    The sensor must track first contact.
    """

    sensor: str
    weight: float
    threshold: float = 0.0
    entity: str = "robot"
    body_names: str | Sequence[str] = field(default=".*", kw_only=True)
    _velocity: BodyLinearVelocity | None = runtime_field()
    _indices: torch.Tensor | None = runtime_field()

    def __post_init__(self) -> None:
        if not isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("SoftLandingSpeed threshold must be finite and nonnegative")

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        fields = frozenset({(self.sensor, "first_contact")})
        return fields if self._velocity is None else fields | self._velocity.physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        sensor = scene.sensors[self.sensor]
        if sensor.config.entity != self.entity:
            raise ValueError(
                f"SoftLandingSpeed entity {self.entity!r} does not match sensor "
                f"{self.sensor!r} entity {sensor.config.entity!r}"
            )
        if not sensor.config.track_first_contact and not sensor.track_history:
            raise ValueError(
                f"{self.sensor!r} must track first contact for SoftLandingSpeed"
            )
        slots, _ = sensor.find_bodies(self.body_names)
        velocity = BodyLinearVelocity(sensor.config.entity, sensor.config.body_names)._initialize(
            scene
        )
        return replace(
            self,
            _velocity=velocity,
            _indices=torch.tensor(slots, device=sensor.body_ids.device, dtype=torch.long),
        )

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        if self._velocity is None or self._indices is None:
            raise RuntimeError("Bind SoftLandingSpeed to a scene before evaluating it")
        body_axis = physical_state.ndim
        velocity = self._velocity(physical_state, mdp_state).index_select(
            body_axis, self._indices
        )
        downward = velocity[..., 2].clamp(max=0.0)
        excess = (-downward - self.threshold).relu()
        first = physical_state[self.sensor, "first_contact"].index_select(
            body_axis, self._indices
        ).float()
        while first.ndim > downward.ndim:
            first = first.squeeze(-1)
        impact = first * excess.square()
        return -self.weight * impact.sum(dim=body_axis, keepdim=True)

