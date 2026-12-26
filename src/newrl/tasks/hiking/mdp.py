"""Route following for the procedural hiking track."""

from dataclasses import dataclass, field, replace
from math import isfinite
from typing import TYPE_CHECKING, ClassVar, Self, override

import torch
import warp as wp
from tensordict import TensorDict

from newrl.core.mdp import MDP, RewardBounds
from newrl.sensors.height_map import HeightMap
from newrl.terrains.hiking import HikingTrack
from newrl.utils.math import quat_from_yaw, quat_mul, quat_rotate_inverse, yaw_quat
from newrl.utils.symmetry import SymmetryTransform

if TYPE_CHECKING:
    from newrl.core.scene import Scene


def _track(scene: "Scene") -> HikingTrack:
    track = scene.terrain.meta.get("hiking_track")
    if not isinstance(track, HikingTrack):
        raise ValueError("HikingMDP requires a hiking track terrain")
    return track


def _interpolate(
    query: torch.Tensor, knots: torch.Tensor, values: torch.Tensor, *, branch: torch.Tensor | None = None,
) -> torch.Tensor:
    query = query.clamp(knots[0], knots[-1])
    right = torch.searchsorted(knots, query.contiguous(), right=True).clamp(1, len(knots) - 1)
    left = right - 1
    fraction = (query - knots[left]) / (knots[right] - knots[left])
    if branch is None:
        return torch.lerp(values[left], values[right], fraction)
    return torch.lerp(values[branch, left], values[branch, right], fraction)


@dataclass(frozen=True)
class HikingProgress:
    """Reward signed distance traveled along the route since the last decision.

    Forward progress is capped at ``max_speed`` times the control period, which
    gives the reward a finite upper bound.
    """

    entity: str = "robot"
    body: str = "base"
    weight: float = 1.0
    max_speed: float = 3.0
    _body_index: int = field(default=-1, init=False, repr=False, compare=False)
    _max_step: float = field(default=float("inf"), init=False, repr=False, compare=False)
    _x: torch.Tensor = field(init=False, repr=False, compare=False)
    _distance: torch.Tensor = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isfinite(self.max_speed) or self.max_speed <= 0 or self.weight < 0:
            raise ValueError("HikingProgress needs a finite positive max_speed and a nonnegative weight")

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "body_pose_w")})

    @property
    def bounds(self) -> RewardBounds:
        return RewardBounds(-float("inf"), self.weight * self._max_step)

    def _initialize(self, scene: "Scene") -> Self:
        track = _track(scene)
        entity = scene.entities[self.entity]
        (body,), _ = entity.find_bodies(self.body)
        bound = replace(self)
        device = entity.default_position.device
        object.__setattr__(bound, "_body_index", body)
        object.__setattr__(bound, "_max_step", self.max_speed * float(scene.control_dt))
        object.__setattr__(bound, "_x", torch.tensor(track.x, device=device))
        object.__setattr__(bound, "_distance", torch.tensor(track.route_distance, device=device))
        return bound

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        x = physical_state[self.entity, "body_pose_w"][:, self._body_index, :1]
        distance = _interpolate(x, self._x, self._distance, branch=mdp_state["track_branch"])
        return self.weight * (distance - mdp_state["track_progress"]).clamp_max(self._max_step)


@dataclass(frozen=True)
class HikingGoal:
    """Planar lookahead displacement in the robot's yaw frame, in meters."""

    shape: ClassVar[torch.Size] = torch.Size((2,))
    physical_fields: ClassVar[frozenset] = frozenset()

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return mdp_state["track_goal"]

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        return SymmetryTransform((0, 1), (1, -1))


@dataclass(frozen=True)
class HikingFailure:
    physical_fields: ClassVar[frozenset] = frozenset()

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return mdp_state["track_failed"]


@dataclass(frozen=True)
class HikingFinish:
    physical_fields: ClassVar[frozenset] = frozenset()

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return mdp_state["track_finished"]


@dataclass
class HikingMDP(MDP):
    entity: str = "robot"
    body: str = "base"
    clearance_sensor: str = "trail_clearance"
    lookahead_distance: float = 0.9
    min_clearance: float = 0.20
    spawn_index: int | None = None
    spawn_seed: int = 0
    _body_index: int = field(default=-1, init=False, repr=False, compare=False)
    _reset_pose: TensorDict = field(init=False, repr=False, compare=False)
    _x: torch.Tensor = field(init=False, repr=False, compare=False)
    _center_y: torch.Tensor = field(init=False, repr=False, compare=False)
    _half_width: torch.Tensor = field(init=False, repr=False, compare=False)
    _half_gap: torch.Tensor = field(init=False, repr=False, compare=False)
    _route_y: torch.Tensor = field(init=False, repr=False, compare=False)
    _distance: torch.Tensor = field(init=False, repr=False, compare=False)
    _finish_x: float = field(init=False, repr=False, compare=False)
    _spawn_offsets: torch.Tensor = field(init=False, repr=False, compare=False)
    _spawn_rotations: torch.Tensor = field(init=False, repr=False, compare=False)
    _spawn_branches: torch.Tensor = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if any(not isfinite(v) or v <= 0 for v in (self.lookahead_distance, self.min_clearance)):
            raise ValueError("Hiking lookahead and clearance must be finite and positive")
        if self.spawn_seed < 0 or (self.spawn_index is not None and self.spawn_index < 0):
            raise ValueError("Hiking spawn seed and index must be nonnegative")

    @property
    @override
    def physical_fields(self) -> frozenset[tuple[str, str]] | None:
        fields = super().physical_fields
        return None if fields is None else fields | {
            (self.entity, "body_pose_w"), (self.clearance_sensor, "height"), (self.clearance_sensor, "valid"),
        }

    @override
    def _initialize(self, scene: "Scene") -> Self:
        bound = super()._initialize(scene)
        track = _track(scene)
        entity = scene.entities[self.entity]
        if entity.root_q_indices is None:
            raise ValueError("HikingMDP requires a robot with one free root joint")
        (bound._body_index,), _ = entity.find_bodies(self.body)
        sensor = scene.sensors.get(self.clearance_sensor)
        if not isinstance(sensor, HeightMap) or sensor.shape != (1, 1) or sensor.config.forward_offset != 0:
            raise ValueError("HikingMDP needs a centered single-ray height map for ground clearance")
        (sensor_body,), _ = entity.find_bodies(sensor.config.body)
        if sensor.config.entity != self.entity or sensor_body != bound._body_index:
            raise ValueError("The hiking clearance ray must be mounted on the task's body")
        if self.spawn_index is not None and self.spawn_index >= len(scene.terrain.spawn_locations):
            raise ValueError("Hiking spawn index exceeds the number of terrain spawn locations")
        root = wp.to_torch(scene.model.joint_q)[entity.root_q_indices].clone()
        bound._spawn_offsets = scene.spawn_locations
        bound._spawn_rotations = quat_from_yaw(root.new_tensor(track.spawn_headings))
        bound._spawn_branches = torch.tensor(track.spawn_branches, dtype=torch.long, device=root.device)
        bound._reset_pose = TensorDict(
            {"root_pose": root, "joint_pos": entity.default_position},
            batch_size=[len(root)], device=root.device,
        )
        bound._x = root.new_tensor(track.x)
        bound._center_y = root.new_tensor(track.center_y)
        bound._half_width = root.new_tensor(track.half_width)
        bound._half_gap = root.new_tensor(track.half_gap)
        bound._route_y = root.new_tensor(track.route_y)
        bound._distance = root.new_tensor(track.route_distance)
        bound._finish_x = track.finish_x
        return bound

    @override
    def initial_state(self, num_envs: int, action_dim: int, device: torch.device) -> TensorDict:
        state = super().initial_state(num_envs, action_dim, device)
        state["track_progress"] = torch.zeros((num_envs, 1), device=device)
        state["track_goal"] = torch.zeros((num_envs, 2), device=device)
        state["track_failed"] = torch.zeros((num_envs, 1), dtype=torch.bool, device=device)
        state["track_finished"] = torch.zeros_like(state["track_failed"])
        # Stagger the first branch across worlds and alternate it on each reset.
        worlds = torch.arange(num_envs, device=device)[:, None]
        state["track_branch"] = (worlds - 1) % len(self._distance)
        state["spawn_index"] = torch.zeros_like(worlds)
        stream = ((self.spawn_seed % 2147483646) + worlds * 104729) % 2147483646 + 1
        for _ in range(2):
            stream = (stream * 48271 + 7919) % 2147483646 + 1
        state["spawn_rng"] = stream
        return state

    @property
    @override
    def replay_fields(self) -> tuple[str, ...]:
        return (
            *super().replay_fields, "track_progress", "track_goal", "track_failed",
            "track_finished", "track_branch", "spawn_index", "spawn_rng",
        )

    def _route_state(
        self, pose: torch.Tensor, branch: torch.Tensor, *, low_clearance: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        x, y = pose[:, :2].split(1, dim=-1)
        distance = _interpolate(x, self._x, self._distance, branch=branch)
        target = distance + self.lookahead_distance
        target_x = _interpolate(target, self._distance[0], self._x)
        if len(self._distance) == 2:
            target_x = torch.where(branch == 0, target_x, _interpolate(target, self._distance[1], self._x))
        target_y = _interpolate(target_x, self._x, self._route_y, branch=branch)
        displacement = torch.cat((target_x - x, target_y - y, torch.zeros_like(x)), dim=-1)
        goal = quat_rotate_inverse(yaw_quat(pose[:, 3:7]), displacement)[:, :2]
        center_y = _interpolate(x, self._x, self._center_y)
        half_width = _interpolate(x, self._x, self._half_width)
        half_gap = _interpolate(x, self._x, self._half_gap)
        lateral = y - center_y
        wrong_branch = (half_gap > 0) & (torch.where(branch == 0, lateral, -lateral) < half_gap)
        failed = (
            (lateral.abs() > half_width) | (x < self._x[0]) | (x > self._x[-1])
            | wrong_branch | low_clearance
        )
        return {
            "track_progress": distance,
            "track_goal": goal,
            "track_failed": failed,
            "track_finished": (x >= self._finish_x) & ~failed,
        }

    @override
    def prepare_reset(self, mdp_state: TensorDict, ids: torch.Tensor | slice) -> tuple[TensorDict, dict[str, TensorDict]]:
        state, poses = super().prepare_reset(mdp_state, ids)
        if self.spawn_index is None:
            # Advance only the selected worlds' Park–Miller streams.
            rng = (state["spawn_rng"][ids] * 48271) % 2147483647
            state["spawn_rng"][ids] = rng
            index = rng * len(self._spawn_offsets) // 2147483647
        else:
            index = torch.full_like(state["spawn_index"][ids], self.spawn_index)
        state["spawn_index"][ids] = index
        selected = index[:, 0]
        pose = self._reset_pose[ids].clone()
        root = pose["root_pose"]
        root[:, :3] += self._spawn_offsets[selected]
        root[:, 3:7] = quat_mul(self._spawn_rotations[selected], root[:, 3:7])
        branch = (state["track_branch"][ids] + 1) % len(self._distance)
        spawn_branch = self._spawn_branches[index]
        branch = torch.where(spawn_branch < 0, branch, spawn_branch)
        state["track_branch"][ids] = branch
        start = self._route_state(root, branch, low_clearance=torch.zeros_like(branch, dtype=torch.bool))
        for name, value in start.items():
            state[name][ids] = value
        poses[self.entity] = pose
        return state, poses

    @override
    def _advance_task_state(self, physical_state: TensorDict, state: TensorDict) -> dict[str, torch.Tensor]:
        pose = physical_state[self.entity, "body_pose_w"][:, self._body_index]
        clearance = physical_state[self.clearance_sensor]
        low = ~clearance["valid"][:, 0] | (-clearance["height"][:, 0] < self.min_clearance)
        state.update(self._route_state(pose, state["track_branch"], low_clearance=low))
        return {}
