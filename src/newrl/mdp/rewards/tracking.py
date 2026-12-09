"""Command and reference motion tracking rewards."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Self, TYPE_CHECKING

import torch
import warp as wp
from tensordict import TensorDict

from newrl.utils.config import runtime_field

from ..observations import BodyAngularVelocity, BodyLinearVelocity
from .common import weighted_range

if TYPE_CHECKING:
    from newrl.scene import Scene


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
    def range(self) -> tuple[float, float]:
        return weighted_range(self.weight, 1.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return self.velocity.physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        return replace(self, velocity=self.velocity._initialize(scene))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        error = command_error(self.velocity, self.components, physical_state, mdp_state)
        squared_error = error.square().sum(dim=-1, keepdim=True)
        sigma2 = self.sigma**2
        if self.auto_scale:
            target = mdp_state["velocity_command"][:, self.components]
            sigma2 = (2.0 * target.square().sum(dim=-1, keepdim=True)).clamp_min(sigma2)
        return self.weight * (-squared_error / sigma2).exp()


@dataclass(frozen=True)
class VelocityCommandError:
    """Penalize the command error norm with a constant, capped slope.

    ``-w ‖v - cmd‖ / cap``, capped at ``-w``. The exponential score of
    :class:`TrackVelocity` flattens out once the error passes a few sigma, so a
    policy that stands still feels almost no pull toward the command and can
    settle there to save actuation cost. This slope is the same at every error,
    which removes that plateau. The cap keeps the per-step penalty bounded, so
    the reward range stays finite for categorical critics and a standing robot
    still scores above a fallen one whenever ``weight`` stays below the
    survival weight.
    """

    velocity: BodyLinearVelocity | BodyAngularVelocity
    components: slice
    weight: float
    cap: float

    def __post_init__(self) -> None:
        if not isfinite(self.cap) or self.cap <= 0:
            raise ValueError("VelocityCommandError cap must be finite and positive")

    @property
    def range(self) -> tuple[float, float]:
        return weighted_range(-self.weight, 1.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return self.velocity.physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        return replace(self, velocity=self.velocity._initialize(scene))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        error = command_error(self.velocity, self.components, physical_state, mdp_state)
        # Floor the squared norm so the gradient stays finite at zero error,
        # which imagined rollouts differentiate through.
        norm = error.square().sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        return -self.weight * norm.clamp_max(self.cap) / self.cap


@dataclass(frozen=True)
class TrackBodyMotion:
    """Exponential mean squared tracking error for selected link origins.

    Position/orientation targets may be aligned to an anchor's current XY/yaw,
    retaining reference height. Velocity targets remain in the world frame.
    ``xy_only`` compares positions horizontally only. ``mean_body_scores``
    averages each body's exponential score instead of exponentiating the mean
    error, so one badly tracked body cannot zero the whole reward.
    Weights apply directly; reward terms never scale rewards by dt.
    """

    weight: float
    sigma: float
    quantity: str = "position"
    entity: str = "robot"
    body_names: str | Sequence[str] = ".*"
    anchor_body: str | None = None
    xy_only: bool = field(default=False, kw_only=True)
    mean_body_scores: bool = field(default=False, kw_only=True)
    preserve_order: bool = field(default=False, kw_only=True)
    _indices: torch.Tensor | None = runtime_field()
    _anchor: int | None = runtime_field()
    _com: torch.Tensor | None = runtime_field()

    def __post_init__(self) -> None:
        if not isfinite(self.sigma) or self.sigma <= 0:
            raise ValueError("Tracking sigma must be finite and positive")
        if self.xy_only and self.quantity != "position":
            raise ValueError("xy_only applies to position tracking")
        if self.quantity not in ("position", "orientation", "linear_velocity", "angular_velocity"):
            raise ValueError(f"Unknown tracking quantity {self.quantity!r}")
        if self.anchor_body is not None and "velocity" in self.quantity:
            raise ValueError("Velocity tracking uses unanchored world targets")

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        fields = {(self.entity, "body_pose_w")}
        if "velocity" in self.quantity:
            fields.add((self.entity, "body_twist_w"))
        return frozenset(fields)

    @property
    def range(self) -> tuple[float, float]:
        return weighted_range(self.weight, 1.0)

    def _initialize(self, scene: "Scene") -> Self:
        robot = scene.entities[self.entity]
        indices, _ = robot.find_bodies(self.body_names, self.preserve_order)
        anchor = None
        if self.anchor_body is not None:
            (anchor,), _ = robot.find_bodies(self.anchor_body)
        return replace(
            self,
            _indices=torch.tensor(indices, device=robot.joint_q_indices.device),
            _anchor=anchor,
            _com=wp.to_torch(scene.model.body_com)[robot.body_indices[0]].clone(),
        )

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        from newrl.utils.math import quat_conjugate, quat_mul, quat_rotate, yaw_quat

        if self._indices is None:
            raise RuntimeError("Bind TrackBodyMotion before evaluating it")
        pose = physical_state[self.entity, "body_pose_w"]
        target_pose = mdp_state["reference", "body_pose_w"]
        actual = pose.index_select(-2, self._indices)
        target = target_pose.index_select(-2, self._indices)
        if self._anchor is not None:
            anchor = self._anchor
            rotation = yaw_quat(quat_mul(pose[..., anchor, 3:], quat_conjugate(target_pose[..., anchor, 3:])))
            origin = torch.cat((pose[..., anchor, :2], target_pose[..., anchor, 2:3]), -1)
            position = origin.unsqueeze(-2) + quat_rotate(rotation.unsqueeze(-2).expand_as(target[..., 3:]), target[..., :3] - target_pose[..., anchor:anchor + 1, :3])
            orientation = quat_mul(rotation.unsqueeze(-2), target[..., 3:])
            target = torch.cat((position, orientation), -1)
        if self.quantity == "position":
            dims = 2 if self.xy_only else 3
            error = (actual[..., :dims] - target[..., :dims]).square().sum(-1)
        elif self.quantity == "orientation":
            relative = quat_mul(actual[..., 3:], quat_conjugate(target[..., 3:]))
            angle = 2 * torch.atan2(relative[..., :3].norm(dim=-1), relative[..., 3].abs())
            error = angle.square()
        else:
            twist = physical_state[self.entity, "body_twist_w"]
            if self.quantity == "linear_velocity":
                com = self._com.expand_as(pose[..., :3])
                offset = quat_rotate(pose[..., 3:], com)
                velocity = twist[..., :3] - torch.linalg.cross(twist[..., 3:], offset)
                target_velocity = mdp_state["reference", "body_twist_w"][..., :3]
            else:
                velocity = twist[..., 3:]
                target_velocity = mdp_state["reference", "body_twist_w"][..., 3:]
            error = (velocity.index_select(-2, self._indices) - target_velocity.index_select(-2, self._indices)).square().sum(-1)
        if self.mean_body_scores:
            return self.weight * (-error / self.sigma**2).exp().mean(-1, keepdim=True)
        return self.weight * (-error.mean(-1, keepdim=True) / self.sigma**2).exp()