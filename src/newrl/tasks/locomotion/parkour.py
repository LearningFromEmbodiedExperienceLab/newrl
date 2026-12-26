"""Per-world parkour curriculum and straight-course traversal terms."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from math import exp, pi
from typing import TYPE_CHECKING, ClassVar, Self, override

import torch
from tensordict import TensorDict

from newrl.core.mdp import PlaybackChoice, RewardBounds
from newrl.mdp.observations import BodyLinearVelocity
from newrl.terrains.parkour import FINISH
from newrl.utils.symmetry import SymmetryTransform

from .mdp import VelocityMDP

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass
class ParkourMDP(VelocityMDP):
    """Each world keeps a course family. Only completed episodes change its level."""

    vx: tuple[float, float] = (0.7, 1.2)
    vy: tuple[float, float] = (0.0, 0.0)
    yaw_rate: tuple[float, float] = (-0.6, 0.6)
    heading_range: tuple[float, float] = (0.0, 0.0)
    heading_gain: tuple[float, float] = (1.5, 1.5)
    heading_probability: float = 1.0
    hold_steps: int = 500
    min_base_height: float = 0.19
    curriculum: bool = True
    fixed_course: str | None = None
    fixed_level: int | None = None
    _courses: tuple[str, ...] = field(init=False, repr=False, compare=False)
    _levels: int = field(init=False, repr=False, compare=False)
    _finish: float = field(init=False, repr=False, compare=False)
    _half_width: float = field(init=False, repr=False, compare=False)
    _anchors: torch.Tensor = field(init=False, repr=False, compare=False)

    @override
    def _initialize(self, scene: "Scene") -> Self:
        bound = super()._initialize(scene)
        levels = scene.terrain.meta.get("parkour_levels")
        courses = scene.terrain.meta.get("courses")
        if not isinstance(levels, int) or not isinstance(courses, tuple) or not courses:
            raise ValueError("ParkourMDP needs parkour terrain")
        if len(scene.spawn_locations) != levels * len(courses):
            raise ValueError("Expected one spawn per level and course")
        if self.fixed_course is not None and self.fixed_course not in courses:
            raise ValueError(f"fixed_course must be one of {courses}")
        if self.fixed_level is not None and not 0 <= self.fixed_level < levels:
            raise ValueError("fixed_level is outside the course grid")
        if self.heading_probability != 1.0:
            raise ValueError("Parkour requires heading control")
        bound._courses = courses
        bound._levels = levels
        bound._finish = scene.terrain.meta["finish"]
        bound._half_width = scene.terrain.meta["half_width"]
        bound._anchors = scene.spawn_locations
        # Choose the anchor after sampling the ordinary reset pose.
        bound._spawn_locations = None
        return bound

    @override
    def playback_settings(self) -> dict[str, PlaybackChoice]:
        return {
            "course": PlaybackChoice("Course", ("Auto", *self._courses), self.fixed_course or "Auto"),
            "level": PlaybackChoice(
                "Level", ("Auto", *map(str, range(self._levels))),
                "Auto" if self.fixed_level is None else str(self.fixed_level),
            ),
        }

    @override
    def apply_playback_settings(self, values: Mapping[str, str]) -> None:
        self.fixed_course = None if values["course"] == "Auto" else values["course"]
        self.fixed_level = None if values["level"] == "Auto" else int(values["level"])

    @override
    def initial_state(self, num_envs: int, action_dim: int, device: torch.device) -> TensorDict:
        state = super().initial_state(num_envs, action_dim, device)
        state["course"] = torch.arange(num_envs, device=device)[:, None] % len(self._courses)
        if self.fixed_course is not None:
            state["course"].fill_(self._courses.index(self.fixed_course))
        state["level"] = torch.zeros_like(state["course"])
        if not self.curriculum:
            state["level"] = (torch.arange(num_envs, device=device)[:, None] // len(self._courses)) % self._levels
        state["origin"] = state["velocity_command"].new_zeros((num_envs, 2))
        state["progress"] = torch.zeros_like(state["spawn_height"])
        state["failed"] = torch.zeros_like(state["heading_mode"])
        return state

    @property
    @override
    def replay_fields(self) -> tuple[str, ...]:
        return (*super().replay_fields, "course", "level", "origin", "progress", "failed")

    @override
    def prepare_reset(
        self, mdp_state: TensorDict, ids: torch.Tensor | slice,
    ) -> tuple[TensorDict, dict[str, TensorDict]]:
        state, poses = super().prepare_reset(mdp_state, ids)
        level = mdp_state["level"][ids]
        if self.fixed_level is not None:
            level = torch.full_like(level, self.fixed_level)
        elif self.curriculum:
            # After mastering the last row, revisit a randomly selected level.
            draw, rng = self._uniform(state["reset_rng"][ids], 1, torch.float32)
            state["reset_rng"][ids] = rng
            won = (mdp_state["progress"][ids] >= self._finish) & ~mdp_state["failed"][ids]
            demote = mdp_state["failed"][ids]
            if "timeout" in self.truncations:
                demote = demote | (mdp_state["episode_step"][ids] >= self.truncations["timeout"].steps)
            level = torch.where(won, level + 1, level - demote.long()).clamp_min(0)
            level = torch.where(level >= self._levels, (draw * self._levels).long(), level)
        index = level * len(self._courses) + state["course"][ids]
        anchor = self._anchors[index.flatten()]
        poses[self.entity]["root_pose"][:, :3] += anchor
        state["origin"][ids] = anchor[:, :2]
        state["level"][ids] = level
        state["progress"][ids] = 0
        state["failed"][ids] = False
        return state, poses

    @override
    def _advance_task_state(self, physical_state: TensorDict, state: TensorDict) -> dict[str, torch.Tensor]:
        extra = super()._advance_task_state(physical_state, state)
        pose = physical_state[self.entity, "body_pose_w"][..., self._root_body_index, :]
        xy = pose[..., :2] - state["origin"]
        state["progress"] = xy[..., :1]
        upright = 1 - 2 * pose[..., 3:5].square().sum(-1, keepdim=True)
        state["failed"] = (
            (upright < 0.5) | (pose[..., 2:3] < self.min_base_height)
            | (xy[..., 1:2].abs() > self._half_width - 0.1) | (xy[..., :1] < -1.0)
        )
        return extra


@dataclass(frozen=True)
class CourseFailure:
    physical_fields: ClassVar[frozenset] = frozenset()

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return mdp_state["failed"]


@dataclass(frozen=True)
class CourseFinish:
    distance: float = FINISH

    def _initialize(self, scene: "Scene") -> Self:
        return replace(self, distance=scene.terrain.meta["finish"])

    physical_fields: ClassVar[frozenset] = frozenset()

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return (mdp_state["progress"] >= self.distance) & ~mdp_state["failed"]


@dataclass(frozen=True)
class CourseLevel:
    physical_fields: ClassVar[frozenset] = frozenset()

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return mdp_state["level"].float()


@dataclass(frozen=True)
class CourseTracking:
    """Allow takeoff acceleration while penalizing lateral drift and stalling."""

    velocity: BodyLinearVelocity
    weight: float = 2.0
    stall_weight: float = 0.8
    overspeed: float = 0.1

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return self.velocity.physical_fields

    @property
    def bounds(self) -> RewardBounds:
        return RewardBounds(-self.stall_weight, self.weight)

    def _initialize(self, scene: "Scene") -> Self:
        return replace(self, velocity=self.velocity._initialize(scene))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        velocity = self.velocity(physical_state, mdp_state)[..., 0, :]
        vx = velocity[..., :1]
        target = mdp_state["velocity_command"][..., :1]
        error = (vx - target).clamp_max(self.overspeed)
        score = torch.exp(-4 * (error.square() + velocity[..., 1:2].square()))
        stalled = (target > 0.1) & (vx < 0.1)
        return self.weight * score - self.stall_weight * stalled


def _course_direction(pose: torch.Tensor) -> torch.Tensor:
    """World +X expressed in the robot's yaw frame."""
    x, y, z, w = pose[..., 3:7].unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    return torch.stack((yaw.cos(), -yaw.sin()), dim=-1)


@dataclass
class DirectionParkourMDP(ParkourMDP):
    root_yaw_noise: float = pi / 6
    lateral_noise: float = 0.6
    hold_steps: int = 750
    progress_tau: float = 0.6
    _alpha: float = field(init=False, repr=False, compare=False)

    @override
    def _initialize(self, scene: "Scene") -> Self:
        bound = super()._initialize(scene)
        if not 0 <= self.lateral_noise < bound._half_width - 0.1:
            raise ValueError("Spawn must be inside the course")
        if self.progress_tau <= 0 or self.vx[0] <= 0 or self.heading_range != (0., 0.) or self.vy != (0., 0.):
            raise ValueError("Direction parkour requires positive speed and filter time, along world +X")
        low, high = bound._reset_bounds
        low[1], high[1] = -self.lateral_noise, self.lateral_noise
        bound._alpha = exp(-scene.control_dt / self.progress_tau)
        return bound

    @override
    def initial_state(self, num_envs: int, action_dim: int, device: torch.device) -> TensorDict:
        state = super().initial_state(num_envs, action_dim, device)
        state["speed"] = torch.zeros_like(state["progress"])
        state["filtered_vx"] = torch.zeros_like(state["progress"])
        return state

    @property
    @override
    def replay_fields(self) -> tuple[str, ...]:
        return (*super().replay_fields, "speed", "filtered_vx")

    @override
    def _sample_command(self, mdp_state: TensorDict, selected: torch.Tensor, *, reset: bool = False) -> None:
        draw, rng = self._uniform(mdp_state["command_rng"], 1, mdp_state["speed"].dtype)
        sampled = self.vx[0] + draw * (self.vx[1] - self.vx[0])
        mdp_state["command_rng"] = torch.where(selected, rng, mdp_state["command_rng"])
        mdp_state["speed"] = torch.where(selected, sampled, mdp_state["speed"])
        mdp_state["heading_mode"] = mdp_state["heading_mode"] | selected
        mdp_state["command_steps_left"] = torch.where(selected, self.hold_steps, mdp_state["command_steps_left"])
        if reset:
            mdp_state["filtered_vx"] = torch.where(selected, sampled, mdp_state["filtered_vx"])

    @override
    def _update_heading(self, physical_state: TensorDict, state: TensorDict, selected: torch.Tensor) -> None:
        pose = physical_state[self.entity, "body_pose_w"][..., self._root_body_index, :]
        velocity = state["speed"] * _course_direction(pose)
        command = torch.cat((velocity, torch.zeros_like(state["speed"])), dim=-1)
        state["velocity_command"] = torch.where(selected, command, state["velocity_command"])

    @override
    def _advance_task_state(self, physical_state: TensorDict, state: TensorDict) -> dict[str, torch.Tensor]:
        extra = super()._advance_task_state(physical_state, state)
        vx = physical_state[self.entity, "body_twist_w"][..., self._root_body_index, :1]
        state["filtered_vx"] = torch.lerp(vx, state["filtered_vx"], self._alpha)
        return extra


@dataclass
class PerceptiveParkourMDP(DirectionParkourMDP):
    min_base_height: float = -0.15

    @override
    def _advance_task_state(self, physical_state: TensorDict, state: TensorDict) -> dict[str, torch.Tensor]:
        extra = super()._advance_task_state(physical_state, state)
        # Include a ground strike in both curriculum demotion and finish exclusion.
        state["failed"] = state["failed"] | physical_state["base_ground", "loaded"]
        return extra


@dataclass(frozen=True)
class CourseCommand:
    shape: ClassVar[torch.Size] = torch.Size((3,))
    physical_fields: ClassVar[frozenset] = frozenset()

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        speed = mdp_state["speed"]
        return torch.cat((speed, mdp_state["velocity_command"][..., :2] / speed), dim=-1)

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        return SymmetryTransform((0, 1, 2), (1, 1, -1))


@dataclass(frozen=True)
class DirectionTracking:
    speed_floor: float = field(default=1.0, kw_only=True)
    stall_weight: float = 0.8
    overspeed_cap: float = 0.1
    _base: int = field(default=0, repr=False)
    physical_fields: ClassVar[frozenset] = frozenset({("robot", "body_pose_w"), ("robot", "body_twist_w")})

    @property
    def bounds(self) -> RewardBounds:
        return RewardBounds(-1.7 - self.stall_weight, 2.2)

    def _initialize(self, scene: "Scene") -> Self:
        (base,), _ = scene.entities["robot"].find_bodies("base_link")
        return replace(self, _base=base)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        velocity = physical_state["robot", "body_twist_w"][..., self._base, :2]
        pose = physical_state["robot", "body_pose_w"][..., self._base, :]
        target = mdp_state["speed"]
        minimum = self.speed_floor * target
        progress = (velocity[..., :1] / minimum).clamp(-1, 1)
        speed = velocity.norm(dim=-1, keepdim=True)
        error = (speed - minimum).clamp_max(0) + (speed - target).clamp(0, self.overspeed_cap)
        heading = _course_direction(pose)[..., :1]
        stall = (1 - mdp_state["filtered_vx"] / (0.25 * target)).clamp(0, 1)
        return 1.5 * progress + 0.5 * torch.exp(-4 * error.square()) + 0.2 * heading - self.stall_weight * stall


@dataclass(frozen=True)
class PrecisionTouchdown:
    """Reward clearance from a stone edge once per landing after a swing."""

    weight: float
    _course: int = field(default=-1, repr=False)
    _pads: torch.Tensor | None = field(default=None, repr=False, compare=False)
    physical_fields: ClassVar[frozenset] = frozenset(
        ("feet_ground", key) for key in ("first_contact", "last_air_time", "current_contact_pose_w",
                                         "current_contact_pose_valid")
    )

    @property
    def bounds(self) -> RewardBounds:
        return RewardBounds(0., 4 * self.weight)

    def _initialize(self, scene: "Scene") -> Self:
        meta = scene.terrain.meta
        pads = scene.spawn_locations.new_tensor(meta["footholds"])
        return replace(self, _course=meta["courses"].index("precision_stones"), _pads=pads)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        feet = physical_state["feet_ground"]
        contact = feet["current_contact_pose_w"][..., :3]
        pads = self._pads.index_select(0, mdp_state["level"].flatten())
        delta = (contact.unsqueeze(-2) - pads[:, None, :, :3]).abs()
        margin = pads[:, None, :, 3] - delta[..., :2].amax(-1)
        # Reject side contacts below the top. Full credit at one AS2 foot radius.
        clearance = torch.where(delta[..., 2] <= 0.012, margin, 0.).amax(-1)
        landed = feet["first_contact"] & feet["current_contact_pose_valid"] & (feet["last_air_time"] >= 0.06)
        moving = (mdp_state["course"] == self._course) & (mdp_state["filtered_vx"] > 0.20)
        score = (clearance / 0.028).clamp(0, 1)
        return self.weight * (score * (landed & moving)).sum(-1, keepdim=True)


@dataclass(frozen=True)
class StanceWidth:
    """Penalize excessive front and rear foot separation in the yaw frame."""

    weight: float
    limit: float = 0.36
    feet: tuple[str, ...] = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
    _base: int = 0
    _feet: tuple[int, ...] = ()
    physical_fields: ClassVar = frozenset({("robot", "body_pose_w")})

    @property
    def bounds(self) -> RewardBounds:
        return RewardBounds(-float("inf"), 0.)

    def _initialize(self, scene: "Scene") -> Self:
        robot = scene.entities["robot"]
        (base,), _ = robot.find_bodies("base_link")
        feet, _ = robot.find_bodies(self.feet, preserve_order=True)
        return replace(self, _base=base, _feet=tuple(feet))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        pose = physical_state["robot", "body_pose_w"]
        lateral = _course_direction(pose[..., self._base, :]).flip(-1)
        feet = pose[..., self._feet, :2]
        delta = feet[..., ::2, :] - feet[..., 1::2, :]
        width = (delta * lateral.unsqueeze(-2)).sum(-1).abs()
        return -self.weight * (width - self.limit).clamp_min(0).square().sum(-1, keepdim=True)
