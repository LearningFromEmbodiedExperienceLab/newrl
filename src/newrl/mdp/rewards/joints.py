"""Joint velocity, acceleration, limit, and deviation penalties."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Self, TYPE_CHECKING, override

import torch
import warp as wp
from tensordict import TensorDict

from newrl.core.mdp import RewardBounds
from newrl.utils.config import runtime_field

from ..observations import JointVelocity
from .common import JointTerm, resolve_joint_indices, weighted_bounds

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass(frozen=True)
class JointEnergy1(JointTerm):
    """Penalize actuator power at the last physics substep.

    Torque comes from MuJoCo's last force evaluation; joint velocity is the
    successor velocity at the end of the control step.
    """

    @property
    @override
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return super().physical_fields | {(self.entity, "joint_torque")}

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        torque = self._select(physical_state[self.entity, "joint_torque"])
        velocity = self._velocity(physical_state)
        return -self.weight * (torque * velocity).abs().sum(dim=-1, keepdim=True)


@dataclass(frozen=True)
class JointAcc2(JointTerm):
    """Penalize squared average joint acceleration over one control interval.

    The first step of an episode contributes nothing. The velocity used here is
    carried in ``mdp_state`` so a replayed checkpoint reproduces the same penalty.
    """

    _control_dt: float | None = runtime_field()

    @property
    def state_history(self) -> dict[str, JointVelocity]:
        return {"previous_joint_vel": JointVelocity(self.entity)}

    @override
    def _initialize(self, scene: "Scene") -> Self:
        if scene.control_dt <= 0:
            raise ValueError("control_dt must be positive")
        bound = super()._initialize(scene)
        return replace(bound, _control_dt=float(scene.control_dt))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        if self._control_dt is None:
            raise RuntimeError("Bind JointAcc2 to a scene before evaluating it")
        velocity = physical_state[self.entity, "joint_vel"]
        previous = mdp_state.get("previous_joint_vel", velocity)
        selected = self._select(velocity)
        first_step = mdp_state["episode_step"] == 0
        delta = torch.where(
            first_step, torch.zeros_like(selected), selected - self._select(previous)
        )
        acceleration = delta / self._control_dt
        return -self.weight * acceleration.square().sum(dim=-1, keepdim=True)


@dataclass(frozen=True)
class JointVel2(JointTerm):
    """Penalize the squared joint velocity."""

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        velocity = self._velocity(physical_state)
        return -self.weight * velocity.square().sum(dim=-1, keepdim=True)


@dataclass(frozen=True)
class JointLimit:
    """Penalize distance outside a centered fraction of the joint ranges."""

    weight: float
    entity: str = "robot"
    soft_limit_factor: float = 0.9
    joint_names: str | Sequence[str] = field(default='.*', kw_only=True)
    preserve_order: bool = field(default=False, kw_only=True)
    _indices: torch.Tensor | None = runtime_field()
    _lower: torch.Tensor | None = runtime_field()
    _upper: torch.Tensor | None = runtime_field()

    def __post_init__(self) -> None:
        if not 0 < self.soft_limit_factor <= 1:
            raise ValueError("soft_limit_factor must lie in (0, 1]")

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "joint_pos")})

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight)

    def _initialize(self, scene: "Scene") -> Self:
        robot = scene.entities[self.entity]
        indices = resolve_joint_indices(robot, self.joint_names, self.preserve_order)
        lo = wp.to_torch(scene.model.joint_limit_lower)[robot.joint_qd_indices[0]].index_select(-1, indices).clone()
        hi = wp.to_torch(scene.model.joint_limit_upper)[robot.joint_qd_indices[0]].index_select(-1, indices).clone()
        center, half = (lo + hi) / 2, (hi - lo) * self.soft_limit_factor / 2
        return replace(self, _indices=indices, _lower=center - half, _upper=center + half)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        if self._lower is None:
            raise RuntimeError("Bind JointLimit before evaluating it")
        q = physical_state[self.entity, "joint_pos"].index_select(-1, self._indices)
        return -self.weight * ((self._lower - q).relu() + (q - self._upper).relu()).sum(-1, keepdim=True)


@dataclass(frozen=True)
class JointDeviation2(JointTerm):
    """Squared penalty for joint position deviations from the default positions."""

    _default: torch.Tensor | None = runtime_field()

    @property
    @override
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "joint_pos")})

    @override
    def _initialize(self, scene: "Scene") -> Self:
        bound = super()._initialize(scene)
        default = scene.entities[self.entity].default_position[0].index_select(
            0, bound._indices
        ).clone()
        return replace(bound, _default=default)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        if self._default is None:
            raise RuntimeError("Bind JointDeviation2 to a scene before evaluating it")
        q = self._select(physical_state[self.entity, "joint_pos"])
        penalty = (q - self._default).square()
        return -self.weight * penalty.sum(dim=-1, keepdim=True)