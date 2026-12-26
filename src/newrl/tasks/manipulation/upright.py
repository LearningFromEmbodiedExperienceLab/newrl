"""Turn a toppled object upright, steered by a frozen controller's commands."""

from dataclasses import dataclass, field, replace
from math import isfinite, pi
from typing import TYPE_CHECKING, ClassVar, Literal, Self, override

import newton
import torch
import warp as wp
from tensordict import TensorDict

from newrl.core.mdp import RewardBounds
from newrl.mdp.rewards.common import weighted_bounds
from newrl.utils.config import runtime_field
from newrl.utils.math import (
    quat_mul,
    quat_rotate,
    quat_rotate_inverse,
    quat_to_6d,
    quat_yaw,
    yaw_quat,
    yaw_rotate,
)

from .external_command import ExternalCommandMDP

if TYPE_CHECKING:
    from newrl.core.scene import Scene

UprightMode = Literal["vertical", "level"]
"""``vertical``: the axis should point up. ``level``: the axis should lie flat."""


def rotate_fixed(quat: torch.Tensor, vec: tuple[float, float, float]) -> torch.Tensor:
    """Rotate a constant vector by quaternions ``(x, y, z, w)``, as ``[..., 3]``.

    The vector's coefficients are Python floats, so no tensor is copied to the
    device per call; a host-to-device copy synchronizes the stream every step.
    """
    x, y, z, w = quat.unbind(-1)
    a, b, c = vec
    rows = (
        (1 - 2 * (y * y + z * z)) * a + 2 * (x * y - z * w) * b + 2 * (x * z + y * w) * c,
        2 * (x * y + z * w) * a + (1 - 2 * (x * x + z * z)) * b + 2 * (y * z - x * w) * c,
        2 * (x * z - y * w) * a + 2 * (y * z + x * w) * b + (1 - 2 * (x * x + y * y)) * c,
    )
    return torch.stack(rows, -1)


def axis_height(quat: torch.Tensor, axis: tuple[float, float, float]) -> torch.Tensor:
    """World Z component ``[..., 1]`` of a body-frame unit axis."""
    return rotate_fixed(quat, axis)[..., 2:3]


def upright_error(height: torch.Tensor, mode: UprightMode) -> torch.Tensor:
    """SUMO's error: 0 when solved; at most 2 for ``vertical`` and 1 for ``level``."""
    return 1.0 - height if mode == "vertical" else height.abs()


def upright_angle(height: torch.Tensor, mode: UprightMode) -> torch.Tensor:
    """Tilt from upright in right angles, over the same range as ``upright_error``."""
    # Keep acos and asin off their infinite-slope endpoints for finite gradients.
    height = height.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    angle = height.acos() if mode == "vertical" else height.abs().asin()
    return angle / (pi / 2)


@dataclass
class UprightMDP(ExternalCommandMDP):
    """Stand a toppled object back up.

    The object spawns ``object_distance`` from a point ``object_center`` given
    in the robot's spawn yaw frame, at any bearing, in a uniformly random
    attitude that does not already count as upright, resting just clear of the
    ground. This follows SUMO's cone and tire upright tasks: the cone starts
    about 1.5 m ahead of the robot, the tire 1-2 m away in any direction.
    """

    object_entity: str = "object"
    object_center: tuple[float, float] = (0.0, 0.0)
    object_distance: tuple[float, float] = (1.0, 2.0)
    upright_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    upright: UprightMode = "vertical"
    tolerance: float = 0.1
    """Reset attitudes with an upright error at most this are excluded.

    The error is ``1 - a_z`` for ``vertical`` and ``|a_z|`` for ``level``.
    SUMO uses 0.1; an object spawned just past that often settles upright.
    """
    ground_clearance: float = 0.02
    _object_shapes: dict[str, torch.Tensor] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        low, high = self.object_distance
        if not 0 <= low <= high < float("inf"):
            raise ValueError("object_distance must be a finite, ordered nonnegative range")
        if self.upright not in ("vertical", "level"):
            raise ValueError("upright must be 'vertical' or 'level'")
        if abs(sum(v * v for v in self.upright_axis) - 1.0) > 1e-6:
            raise ValueError("upright_axis must be a unit vector")
        if not 0 < self.tolerance < 1 or not 0 <= self.ground_clearance < float("inf"):
            raise ValueError("tolerance must lie in (0, 1) and ground_clearance be nonnegative")

    @override
    def _initialize(self, scene: "Scene") -> Self:
        bound = super()._initialize(scene)
        entity = scene.entities[self.object_entity]
        body = int(entity.body_indices[0, entity.root_body_index(scene.model)])
        model = scene.model
        shapes = (wp.to_torch(model.shape_body) == body).nonzero().flatten()
        types = wp.to_torch(model.shape_type)[shapes]
        supported = {int(newton.GeoType.BOX), int(newton.GeoType.CYLINDER),
                     int(newton.GeoType.SPHERE), int(newton.GeoType.CAPSULE)}
        if not len(shapes) or not set(types.tolist()) <= supported:
            raise ValueError(
                f"{self.object_entity!r} needs box, cylinder, sphere or capsule collision "
                "shapes for its reset clearance"
            )
        transform = wp.to_torch(model.shape_transform)[shapes]
        bound._object_shapes = {
            "type": types.long(),
            "scale": wp.to_torch(model.shape_scale)[shapes],
            "position": transform[:, :3],
            "rotation": transform[:, 3:7],
        }
        return bound

    def _clearance(self, quat: torch.Tensor) -> torch.Tensor:
        """Root height ``[n]`` that puts the lowest point ``ground_clearance`` up.

        Each shape's lowest point is its center height less its support along
        world down, as in SUMO's ``ground_clearance_height``.
        """
        if self._object_shapes is None:
            raise RuntimeError("Bind UprightMDP to a scene before resetting")
        shapes = self._object_shapes
        q = quat[:, None, :].expand(-1, len(shapes["type"]), 4)
        center = quat_rotate(q, shapes["position"].expand_as(q[..., :3]))[..., 2]
        world = quat_mul(q, shapes["rotation"].expand_as(q))
        up = quat_rotate_inverse(world, self._reset_vector(quat, (0.0, 0.0, 1.0)).expand_as(world[..., :3]))
        scale, kind = shapes["scale"].expand_as(up), shapes["type"]
        along = up[..., 2].abs()
        box = (scale * up.abs()).sum(-1)
        cylinder = scale[..., 0] * (1 - along.square()).clamp_min(0).sqrt() + scale[..., 1] * along
        sphere = scale[..., 0]
        capsule = scale[..., 0] + scale[..., 1] * along
        support = torch.where(
            kind == int(newton.GeoType.BOX), box,
            torch.where(kind == int(newton.GeoType.CYLINDER), cylinder,
                        torch.where(kind == int(newton.GeoType.SPHERE), sphere, capsule)),
        )
        return (support - center).amax(-1) + self.ground_clearance

    def _toppled_attitude(self, u: torch.Tensor) -> torch.Tensor:
        """Uniform attitudes ``[n, 4]`` restricted to those not counted upright.

        For a uniform attitude the axis's world height is uniform on [-1, 1],
        so drawing it uniformly over the allowed band, with a uniform heading
        and a uniform spin about the axis, is a uniform draw from the toppled
        set. SUMO rejects and redraws instead; this keeps every reset's RNG
        use fixed.
        """
        tol = self.tolerance
        if self.upright == "vertical":
            height = -1 + (2 - tol) * u[:, 0]
        else:
            magnitude = tol + (1 - tol) * u[:, 0]
            height = torch.where(u[:, 1] < 0.5, magnitude, -magnitude)
            u = torch.stack((u[:, 0], 2 * (u[:, 1] % 0.5), u[:, 2]), -1)
        heading = 2 * pi * u[:, 1]
        across = (1 - height.square()).clamp_min(0).sqrt()
        target = torch.stack((across * heading.cos(), across * heading.sin(), height), -1)
        axis = self._reset_vector(target, self.upright_axis).expand_as(target)
        # Shortest rotation taking the body axis to the target direction; a
        # half turn about a fixed perpendicular when they are opposite.
        w = 1 + (axis * target).sum(-1, keepdim=True)
        basis = (1.0, 0.0, 0.0) if abs(self.upright_axis[0]) < 0.9 else (0.0, 1.0, 0.0)
        perpendicular = torch.linalg.cross(axis, self._reset_vector(target, basis).expand_as(axis))
        perpendicular = perpendicular / perpendicular.norm(dim=-1, keepdim=True)
        align = torch.where(
            w > 1e-6,
            torch.cat((torch.linalg.cross(axis, target), w), -1),
            torch.cat((perpendicular, torch.zeros_like(w)), -1),
        )
        align = align / align.norm(dim=-1, keepdim=True)
        spin_angle = pi * u[:, 2:3]  # half angle of a uniform turn
        spin = torch.cat((axis * spin_angle.sin(), spin_angle.cos()), -1)
        return quat_mul(align, spin)

    @override
    def prepare_reset(
        self, mdp_state: TensorDict, ids: torch.Tensor | slice
    ) -> tuple[TensorDict, dict[str, TensorDict]]:
        state, poses = super().prepare_reset(mdp_state, ids)
        spawn = poses[self.entity]["root_pose"]
        count, dtype = len(spawn), spawn.dtype
        samples, rng = self._uniform(state["reset_rng"][ids], 5, dtype)
        state["reset_rng"][ids] = rng

        yaw = quat_yaw(spawn[:, 3:7])
        center = yaw_rotate(yaw, self._reset_vector(spawn, (*self.object_center, 0.0)).expand(count, 3))
        low, high = self.object_distance
        distance = low + (high - low) * samples[:, 0]
        bearing = 2 * pi * samples[:, 1]
        xy = spawn[:, :2] + center[:, :2] + torch.stack(
            (distance * bearing.cos(), distance * bearing.sin()), -1
        )
        quat = self._toppled_attitude(samples[:, 2:5])
        height = state["spawn_height"][ids, 0] + self._clearance(quat)
        poses[self.object_entity] = TensorDict(
            {"root_pose": torch.cat((xy, height[:, None], quat), -1)},
            batch_size=[count], device=spawn.device,
        )
        return state, poses


@dataclass(frozen=True)
class _ObjectTerm:
    """Shared binding for terms reading a robot body and the object."""

    entity: str = "robot"
    body: str = "base_link"
    object_entity: str = "object"
    _body_index: int | None = runtime_field()
    _object_index: int | None = runtime_field()

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "body_pose_w"), (self.object_entity, "body_pose_w")})

    def _initialize(self, scene: "Scene") -> Self:
        (body,), _ = scene.entities[self.entity].find_bodies(self.body)
        obj = scene.entities[self.object_entity].root_body_index(scene.model)
        return replace(self, _body_index=body, _object_index=obj)

    def _poses(self, physical_state: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        if self._body_index is None or self._object_index is None:
            raise RuntimeError(f"Bind {type(self).__name__} to a scene first")
        robot = physical_state[self.entity, "body_pose_w"][..., self._body_index, :]
        obj = physical_state[self.object_entity, "body_pose_w"][..., self._object_index, :]
        return robot, obj


@dataclass(frozen=True)
class ObjectUprightness:
    """Penalize the object's tilt from upright, ``-w`` per right angle.

    SUMO penalizes ``1 - a_z`` for the cone and ``|a_z|`` for the tire, where
    ``a_z`` is the axis's world Z component. Both are cosines of the tilt, so
    they are flat where the tilt is zero or a right angle: a flat tire scores
    1 - x^2/2 for an edge lifted x radians, and a planner sees almost no
    benefit in lifting it. The angle has the same range and constant slope.
    """

    object_entity: str = "object"
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    upright: UprightMode = "vertical"
    weight: float = 1.0
    _object_index: int | None = runtime_field()

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.object_entity, "body_pose_w")})

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight, 2.0 if self.upright == "vertical" else 1.0)

    def _initialize(self, scene: "Scene") -> Self:
        obj = scene.entities[self.object_entity].root_body_index(scene.model)
        return replace(self, _object_index=obj)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        if self._object_index is None:
            raise RuntimeError("Bind ObjectUprightness to a scene first")
        quat = physical_state[self.object_entity, "body_pose_w"][..., self._object_index, 3:7]
        return -self.weight * upright_angle(axis_height(quat, self.axis), self.upright)


@dataclass(frozen=True)
class BodyObjectDistance(_ObjectTerm):
    """Penalize the distance from a robot body to a point on the object, capped.

    ``-w min(d, cap) / cap``; ``point`` is in the object's frame. SUMO's
    gripper proximity term, bounded so the reward range stays finite.
    """

    body: str = "arm_link_fngr"
    point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    weight: float = 1.0
    cap: float = 3.0

    def __post_init__(self) -> None:
        if not isfinite(self.cap) or self.cap <= 0:
            raise ValueError("BodyObjectDistance cap must be finite and positive")

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight, 1.0)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        robot, obj = self._poses(physical_state)
        target = obj[..., :3] + rotate_fixed(obj[..., 3:7], self.point)
        # Floor the squared norm so the gradient stays finite at zero distance.
        distance = (target - robot[..., :3]).square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        return -self.weight * distance.clamp_max(self.cap) / self.cap


@dataclass(frozen=True)
class ObjectState(_ObjectTerm):
    """The object's position and attitude in the base's yaw frame.

    Position (3) and the first two columns of the relative rotation (6).
    """

    shape: ClassVar[torch.Size] = torch.Size((9,))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        base, obj = self._poses(physical_state)
        frame = yaw_quat(base[..., 3:7])
        offset = quat_rotate_inverse(frame, obj[..., :3] - base[..., :3])
        relative = quat_mul(torch.cat((-frame[..., :3], frame[..., 3:]), -1), obj[..., 3:7])
        return torch.cat((offset, quat_to_6d(relative)), -1)
