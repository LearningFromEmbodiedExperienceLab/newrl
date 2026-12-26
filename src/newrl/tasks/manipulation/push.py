"""Push a passive box to a ground goal, steered by velocity commands."""

from dataclasses import dataclass, replace
from math import isfinite, pi
from typing import TYPE_CHECKING, ClassVar, Self, override

import torch
from tensordict import TensorDict

from newrl.core.mdp import RewardBounds
from newrl.mdp.rewards.common import weighted_bounds
from newrl.utils.config import runtime_field
from newrl.utils.math import (
    normalize,
    quat_from_yaw,
    quat_rotate_inverse,
    quat_yaw,
    yaw_quat,
    yaw_rotate,
)

from .external_command import ExternalCommandMDP

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass
class BoxPushMDP(ExternalCommandMDP):
    """Push a passive box from its spawn to a ground goal.

    The box is an object in ``EnvironmentConfig.objects``, so it has no action
    channels: the only way to move it is to walk into it, and the only control
    the task exposes is the velocity command a frozen locomotion controller
    follows. The box spawns a fixed offset ahead of the robot, and the goal is
    sampled on the far side of the box within ``goal_bearing`` of the robot's
    spawn heading, so every episode starts with the robot already roughly
    behind the box. A goal sampled behind the robot would need it to walk
    around the box first, which no per-step cost over a one-second horizon can
    see.
    """

    object_entity: str = "box"
    spawn_offset: tuple[float, float, float] = (1.0, 0.0, 0.254)
    """Object spawn in the robot's spawn yaw frame; Z is its origin's height above the ground."""
    spawn_yaw: tuple[float, float] = (0.0, 0.0)
    """Object heading relative to the robot's spawn heading, in radians."""
    goal_range: tuple[float, float] = (1.5, 3.0)
    """Goal distance from the box spawn."""
    goal_bearing: tuple[float, float] = (-pi / 4, pi / 4)
    """Goal bearing relative to the robot's spawn heading, in radians.

    Any ordered range within two turns is allowed, so a bearing near pi sends
    the goal back toward the robot, as a chair drag needs."""

    def __post_init__(self) -> None:
        super().__post_init__()
        low, high = self.goal_range
        if not 0 < low <= high < float("inf"):
            raise ValueError("goal_range must be a finite, ordered positive range")
        low, high = self.goal_bearing
        if not -2 * pi <= low <= high <= 2 * pi:
            raise ValueError("goal_bearing must be an ordered range within [-2 pi, 2 pi]")
        low, high = self.spawn_yaw
        if not -2 * pi <= low <= high <= 2 * pi:
            raise ValueError("spawn_yaw must be an ordered range within [-2 pi, 2 pi]")
        if not 0 <= self.spawn_offset[2] < float("inf"):
            raise ValueError("The object spawn height must be finite and nonnegative")

    @override
    def initial_state(
        self, num_envs: int, action_dim: int, device: torch.device
    ) -> TensorDict:
        state = super().initial_state(num_envs, action_dim, device)
        state["goal_xy"] = state["velocity_command"].new_zeros((num_envs, 2))
        return state

    @property
    @override
    def replay_fields(self) -> tuple[str, ...]:
        return (*super().replay_fields, "goal_xy")

    @override
    def prepare_reset(
        self, mdp_state: TensorDict, ids: torch.Tensor | slice
    ) -> tuple[TensorDict, dict[str, TensorDict]]:
        state, poses = super().prepare_reset(mdp_state, ids)
        spawn = poses[self.entity]["root_pose"]
        yaw = quat_yaw(spawn[:, 3:7])
        offset = self._reset_vector(spawn, self.spawn_offset).expand(len(yaw), 3)
        box = spawn[:, :3] + yaw_rotate(yaw, offset)
        # The spawn anchor sets the ground height; the offset's Z is the box's
        # own center height above it, not above the robot's base.
        box[:, 2] = state["spawn_height"][ids, 0] + self.spawn_offset[2]
        samples, rng = self._uniform(state["reset_rng"][ids], 3, spawn.dtype)
        state["reset_rng"][ids] = rng
        low, high = self.spawn_yaw
        heading = quat_from_yaw(yaw + low + (high - low) * samples[:, 2])
        poses[self.object_entity] = TensorDict(
            {"root_pose": torch.cat((box, heading), -1)},
            batch_size=[len(yaw)],
            device=spawn.device,
        )
        low, high = self.goal_bearing
        bearing = yaw + low + (high - low) * samples[:, 0]
        low, high = self.goal_range
        distance = low + (high - low) * samples[:, 1]
        state["goal_xy"][ids] = box[:, :2] + torch.stack(
            (distance * bearing.cos(), distance * bearing.sin()), -1
        )
        return state, poses


@dataclass(frozen=True)
class _PushTerm:
    """Shared binding for terms reading the base, the box and the goal."""

    entity: str = "robot"
    root_body: str = "base_link"
    object_entity: str = "box"
    _root_index: int | None = runtime_field()
    _object_index: int | None = runtime_field()

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({
            (self.entity, "body_pose_w"), (self.object_entity, "body_pose_w"),
        })

    def _initialize(self, scene: "Scene") -> Self:
        (root,), _ = scene.entities[self.entity].find_bodies(self.root_body)
        box = scene.entities[self.object_entity].root_body_index(scene.model)
        return replace(self, _root_index=root, _object_index=box)

    def _frames(
        self, physical_state: TensorDict, mdp_state: TensorDict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Base yaw quaternion, base XY, box XY and goal XY."""
        if self._root_index is None or self._object_index is None:
            raise RuntimeError(f"Bind {type(self).__name__} to a scene first")
        base = physical_state[self.entity, "body_pose_w"][..., self._root_index, :]
        box = physical_state[self.object_entity, "body_pose_w"][
            ..., self._object_index, :
        ]
        return yaw_quat(base[..., 3:7]), base[..., :2], box[..., :2], mdp_state["goal_xy"]

    @staticmethod
    def _in_base(frame: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
        """Rotate a planar world offset into the base's yaw frame."""
        planar = torch.cat((offset, torch.zeros_like(offset[..., :1])), -1)
        return quat_rotate_inverse(frame, planar)[..., :2]


@dataclass(frozen=True)
class BoxOffset(_PushTerm):
    """Box position and planar velocity in the base's yaw frame, with distance."""

    shape: ClassVar[torch.Size] = torch.Size((5,))

    @property
    @override
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return super().physical_fields | {(self.object_entity, "body_twist_w")}

    def __call__(
        self, physical_state: TensorDict, mdp_state: TensorDict
    ) -> torch.Tensor:
        frame, base, box, _ = self._frames(physical_state, mdp_state)
        offset = self._in_base(frame, box - base)
        twist = physical_state[self.object_entity, "body_twist_w"][
            ..., self._object_index, :2
        ]
        velocity = self._in_base(frame, twist)
        return torch.cat((offset, offset.norm(dim=-1, keepdim=True), velocity), -1)


@dataclass(frozen=True)
class GoalOffset(_PushTerm):
    """The goal relative to the box, in the base's yaw frame, with distance."""

    shape: ClassVar[torch.Size] = torch.Size((3,))

    def __call__(
        self, physical_state: TensorDict, mdp_state: TensorDict
    ) -> torch.Tensor:
        frame, _, box, goal = self._frames(physical_state, mdp_state)
        offset = self._in_base(frame, goal - box)
        return torch.cat((offset, offset.norm(dim=-1, keepdim=True)), -1)


@dataclass(frozen=True)
class _CappedDistance(_PushTerm):
    """``-w min(d, cap) / cap`` on a distance a subclass measures."""

    weight: float = 1.0
    cap: float = 4.0

    def __post_init__(self) -> None:
        if not isfinite(self.cap) or self.cap <= 0:
            raise ValueError(f"{type(self).__name__} cap must be finite and positive")

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight, 1.0)

    def _distance(
        self, physical_state: TensorDict, mdp_state: TensorDict
    ) -> torch.Tensor:
        raise NotImplementedError

    def __call__(
        self, physical_state: TensorDict, mdp_state: TensorDict
    ) -> torch.Tensor:
        offset = self._distance(physical_state, mdp_state)
        # Floor the squared norm so the gradient stays finite at zero distance.
        distance = offset.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        return -self.weight * distance.clamp_max(self.cap) / self.cap


@dataclass(frozen=True)
class BoxGoalDistance(_CappedDistance):
    """Penalize how far the box still is from the goal: the task objective."""

    @override
    def _distance(
        self, physical_state: TensorDict, mdp_state: TensorDict
    ) -> torch.Tensor:
        _, _, box, goal = self._frames(physical_state, mdp_state)
        return goal - box


@dataclass(frozen=True)
class PushPointDistance(_CappedDistance):
    """Penalize how far a pushing body is from the box's pushing face.

    The push point sits ``standoff`` behind the box center along the
    box-to-goal direction, at the box center's height, so this pulls the
    pusher to the side it has to push from rather than to the box itself.
    ``root_body`` is the pusher, normally the gripper. Without the term a
    planner that sees a second or two ahead has no reason to walk around a box
    it is already touching from the wrong side; SUMO's isotropic gripper
    proximity cost cannot tell the sides apart either.
    """

    cap: float = 2.0
    standoff: float = 0.3

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0 <= self.standoff < float("inf"):
            raise ValueError("standoff must be finite and nonnegative")

    @override
    def _distance(
        self, physical_state: TensorDict, mdp_state: TensorDict
    ) -> torch.Tensor:
        _, _, box, goal = self._frames(physical_state, mdp_state)
        pusher = physical_state[self.entity, "body_pose_w"][..., self._root_index, :3]
        center = physical_state[self.object_entity, "body_pose_w"][
            ..., self._object_index, :3
        ]
        point = box - self.standoff * normalize(goal - box)
        return torch.cat((point, center[..., 2:3]), -1) - pusher


@dataclass(frozen=True)
class BoxSpeed(_PushTerm):
    """Penalize the box's linear speed, squared and capped.

    ``-w min(|v|, cap)^2 / cap^2``. A light box goes further when struck than
    when pushed, so a goal-distance cost alone rewards batting it; SUMO adds
    the same squared-speed penalty for the same reason.
    """

    weight: float = 1.0
    cap: float = 2.0

    def __post_init__(self) -> None:
        if not isfinite(self.cap) or self.cap <= 0:
            raise ValueError("BoxSpeed cap must be finite and positive")

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight, 1.0)

    @property
    @override
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.object_entity, "body_twist_w")})

    @override
    def _initialize(self, scene: "Scene") -> Self:
        box = scene.entities[self.object_entity].root_body_index(scene.model)
        return replace(self, _object_index=box)

    def __call__(
        self, physical_state: TensorDict, mdp_state: TensorDict
    ) -> torch.Tensor:
        if self._object_index is None:
            raise RuntimeError("Bind BoxSpeed to a scene first")
        velocity = physical_state[self.object_entity, "body_twist_w"][
            ..., self._object_index, :3
        ]
        speed = velocity.square().sum(-1, keepdim=True).clamp_max(self.cap**2)
        return -self.weight * speed / self.cap**2
