"""Command and reference motion tracking rewards."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import TYPE_CHECKING, ClassVar, Self

import torch
from tensordict import TensorDict

from newrl.core.mdp import RewardBounds, RewardGroup
from newrl.mdp.observations import BodyAngularVelocity, BodyLinearVelocity
from newrl.mdp.rewards.common import weighted_bounds
from newrl.utils.symmetry import SymmetryTransform

if TYPE_CHECKING:
    from newrl.core.scene import Scene


def command_error(
    velocity: BodyLinearVelocity | BodyAngularVelocity,
    components: slice,
    physical_state: TensorDict,
    mdp_state: TensorDict,
) -> torch.Tensor:
    """Measured minus commanded velocity for the selected command components."""
    measured = velocity(physical_state, mdp_state)[:, 0, components]
    return measured - mdp_state["velocity_command"][:, components]


@dataclass(frozen=True)
class TrackVelocity:
    """Exponentially reward matching a command component in the yaw frame.

    ``exp(-‖v - cmd‖² / σ²)`` saturates for large error, so a standing robot
    can get almost no gradient. ``auto_scale`` raises σ to √2 ‖cmd‖ so the
    steepest slope sits at the standstill error, never below the configured σ.
    """

    velocity: BodyLinearVelocity | BodyAngularVelocity
    components: slice
    weight: float
    sigma: float
    auto_scale: bool = False # FIXME: deprecated, will be removed

    def __post_init__(self) -> None:
        if not isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("TrackVelocity sigma must be finite and positive")

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(self.weight, 1.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return self.velocity.physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        return replace(self, velocity=self.velocity._initialize(scene))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        error = command_error(self.velocity, self.components, physical_state, mdp_state)
        return self.score(error, mdp_state["velocity_command"][:, self.components])

    def score(self, error, target):
        squared_error = error.square().sum(dim=-1, keepdim=True)
        sigma2 = self.sigma**2
        if self.auto_scale:
            sigma2 = (2.0 * target.square().sum(dim=-1, keepdim=True)).clamp_min(sigma2)
        return self.weight * (-squared_error / sigma2).exp()


@dataclass(frozen=True)
class VelocityCommandError:
    """Penalize the command error norm with a constant slope.

    ``-w ‖v - cmd‖``. The exponential score of :class:`TrackVelocity` flattens
    once the error passes a few sigma, so a policy that stands still feels
    almost no pull toward the command and can settle there to save actuation
    cost. This slope is the same at every error, which removes that plateau.
    """

    velocity: BodyLinearVelocity | BodyAngularVelocity
    components: slice
    weight: float

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return self.velocity.physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        return replace(self, velocity=self.velocity._initialize(scene))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        error = command_error(self.velocity, self.components, physical_state, mdp_state)
        return self.score(error, mdp_state["velocity_command"][:, self.components])

    def score(self, error, target):
        # Floor the squared norm so the gradient stays finite at zero error,
        # which imagined rollouts differentiate through.
        norm = error.square().sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        return -self.weight * norm


@dataclass(frozen=True)
class VelocityCommandObservation:
    physical_fields: ClassVar[frozenset] = frozenset()

    @property
    def shape(self) -> torch.Size:
        return torch.Size((3,))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return mdp_state["velocity_command"]

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        return SymmetryTransform((0, 1, 2), (1, -1, -1))


velocity_command = VelocityCommandObservation()


def twist_tracking(entity: str, base: str) -> RewardGroup:
    return RewardGroup({
        "track_xy_velocity": TrackVelocity(BodyLinearVelocity(entity, base, frame="yaw"), slice(0, 2), weight=2.0, sigma=0.5),
        "xy_velocity_error": VelocityCommandError(BodyLinearVelocity(entity, base, frame="yaw"), slice(0, 2), weight=0.5),
        "track_yaw_rate": TrackVelocity(BodyAngularVelocity(entity, base, frame="yaw"), slice(2, 3), weight=1.2, sigma=0.5),
    })
