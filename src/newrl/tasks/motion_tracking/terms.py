"""Command and reference motion tracking rewards."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import TYPE_CHECKING, ClassVar, Self

import torch
import warp as wp
from tensordict import TensorDict

from newrl.core.mdp import RewardBounds
from newrl.mdp.observations import BodyHeight
from newrl.mdp.rewards.common import weighted_bounds
from newrl.utils.config import runtime_field
from newrl.utils.math import quat_rotate_inverse

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass(frozen=True)
class ReferenceMotion:
    """Current reference root and future root/joints in the robot root frame."""

    entity: str = "robot"
    root_body: str = "pelvis"
    goal_frames: int = 10
    _root: int | None = runtime_field()
    _joints: int | None = runtime_field()

    def __post_init__(self) -> None:
        if self.goal_frames < 1:
            raise ValueError("goal_frames must be positive")

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "body_pose_w")})

    @property
    def shape(self) -> torch.Size:
        if self._joints is None:
            raise RuntimeError("Bind ReferenceMotion before reading its shape")
        return torch.Size((9 + self.goal_frames * (9 + self._joints),))

    def _initialize(self, scene: "Scene") -> Self:
        robot = scene.entities[self.entity]
        (root,), _ = robot.find_bodies(self.root_body)
        return replace(self, _root=root, _joints=robot.joint_q_indices.shape[-1])

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        from newrl.utils.math import quat_conjugate, quat_mul, quat_to_6d

        if self._root is None:
            raise RuntimeError("Bind ReferenceMotion before evaluating it")
        root = physical_state[self.entity, "body_pose_w"][..., self._root, :]
        reference = mdp_state["reference", "root_pose"]
        current = torch.cat((
            quat_rotate_inverse(root[..., 3:], reference[..., :3] - root[..., :3]),
            quat_to_6d(quat_mul(quat_conjugate(root[..., 3:]), reference[..., 3:])),
        ), -1)
        future = mdp_state["future_reference"]
        if future.batch_size[-1] != self.goal_frames:
            raise ValueError("ReferenceMotion goal_frames differs from MotionTrackingMDP")
        q = root[..., None, 3:].expand_as(future["root_pose"][..., 3:])
        goals = torch.cat((
            quat_rotate_inverse(q, future["root_pose"][..., :3] - root[..., None, :3]),
            quat_to_6d(quat_mul(quat_conjugate(q), future["root_pose"][..., 3:])),
            future["joint_pos"],
        ), -1).flatten(-2)
        return torch.cat((current, goals), -1)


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
    def bounds(self) -> RewardBounds:
        return weighted_bounds(self.weight, 1.0)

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

@dataclass(frozen=True)
class ClipEnd:
    """Truncate at the last reference frame without crossing clip boundaries."""

    physical_fields: ClassVar[frozenset] = frozenset()

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return mdp_state["clip_end"]


@dataclass(frozen=True)
class TrackingDeviation:
    """Terminate on reference-relative root height or projected-gravity error."""

    body: BodyHeight
    quantity: str = "height"
    threshold: float = 0.25
    softness: float = 0.02

    def __post_init__(self) -> None:
        if self.quantity not in ("height", "tilt") or self.threshold <= 0 or self.softness <= 0:
            raise ValueError("Tracking deviation requires height/tilt and a positive threshold")

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return self.body.physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        return replace(self, body=self.body._initialize(scene))

    def error(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        pose = physical_state[self.body.entity, "body_pose_w"].index_select(-2, self.body._indices)[..., 0, :]
        target = mdp_state["reference", "root_pose"]
        if self.quantity == "height":
            error = (pose[..., 2:3] - target[..., 2:3]).abs()
        else:
            actual_z = 2 * pose[..., 3:5].square().sum(-1, keepdim=True) - 1
            target_z = 2 * target[..., 3:5].square().sum(-1, keepdim=True) - 1
            error = (actual_z - target_z).abs()
        return error

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return self.error(physical_state, mdp_state) > self.threshold

    def survival(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return ((self.threshold - self.error(physical_state, mdp_state)) / self.softness).sigmoid()
