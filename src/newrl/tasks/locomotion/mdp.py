"""Shared locomotion resets and velocity tracking."""

from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, Self, override

import torch
import warp as wp
from tensordict import TensorDict

from newrl.core.mdp import MDP
from newrl.utils.math import quat_from_yaw, quat_mul, wrap_to_pi
from newrl.utils.string import resolve_matching_names_values

if TYPE_CHECKING:
    from newrl.core.scene import Scene
    from newrl.core.visualization import TaskVisualization


@dataclass
class LocomotionMDP(MDP):
    """Sample legged reset poses independently of task commands."""

    entity: str = "robot"
    root_body: str = "base"
    seed: int = 0
    # Additive offsets from the default position, keyed by joint name or regex.
    uniform_joint_position: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {".*": (-0.2, 0.2)}
    )
    # World-frame COM velocity in m/s. Unspecified axes start at rest.
    uniform_root_linear_velocity: dict[str, tuple[float, float]] = field(default_factory=dict)
    root_xy_noise: float = 0.10
    root_yaw_noise: float = 0.15
    _nominal_pose: TensorDict | None = field(default=None, init=False, repr=False)
    _spawn_locations: torch.Tensor | None = field(default=None, init=False, repr=False)
    _reset_bounds: tuple[torch.Tensor, torch.Tensor] = field(init=False, repr=False, compare=False)
    _pose_multipliers: torch.Tensor = field(init=False, repr=False, compare=False)
    _joint_limits: tuple[torch.Tensor, torch.Tensor] | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if min(self.root_xy_noise, self.root_yaw_noise) < 0:
            raise ValueError("Reset noise amplitudes must be nonnegative")
        if self.uniform_root_linear_velocity.keys() - {"x", "y", "z"}:
            raise ValueError("uniform_root_linear_velocity accepts only x, y and z")
        for name, ranges in (
            ("uniform_joint_position", self.uniform_joint_position),
            ("uniform_root_linear_velocity", self.uniform_root_linear_velocity),
        ):
            for key, (lo, hi) in ranges.items():
                if not (isfinite(lo) and isfinite(hi) and lo <= hi):
                    raise ValueError(f"{name}[{key!r}] must be a finite, ordered range")

    @override
    def _initialize(self, scene: "Scene") -> Self:
        bound = super()._initialize(scene)
        robot = scene.entities[self.entity]
        if robot.root_q_indices is None:
            raise ValueError("LocomotionMDP requires a robot with one free root joint")
        bound._nominal_pose = TensorDict(
            {
                "root_pose": wp.to_torch(scene.model.joint_q)[robot.root_q_indices],
                "joint_pos": robot.default_position,
            },
            batch_size=[len(robot.joint_q_indices)],
            device=robot.joint_q_indices.device,
        )
        bound._spawn_locations = scene.spawn_locations
        # Keep draws in scene order regardless of dictionary order or selection.
        offsets = [(0.0, 0.0)] * len(robot.joint_names)
        indices, _, ranges = resolve_matching_names_values(
            self.uniform_joint_position, robot.joint_names, scene_labels=True,
        )
        for index, bounds in zip(indices, ranges, strict=True):
            offsets[index] = bounds
        xy = (-self.root_xy_noise, self.root_xy_noise)
        bounds = [xy, xy, (-self.root_yaw_noise, self.root_yaw_noise), *offsets]
        if self.uniform_root_linear_velocity:
            bounds.extend(self.uniform_root_linear_velocity.get(axis, (0.0, 0.0)) for axis in "xyz")
        low, high = robot.default_position.new_tensor(bounds).unbind(-1)
        bound._reset_bounds = (low.contiguous(), high.contiguous())
        bound._pose_multipliers = torch.tensor(
            [pow(48271, draw, 2147483647) for draw in range(1, len(bounds) + 1)],
            device=robot.joint_q_indices.device, dtype=torch.long,
        )
        bound._joint_limits = (
            wp.to_torch(scene.model.joint_limit_lower)[robot.joint_qd_indices],
            wp.to_torch(scene.model.joint_limit_upper)[robot.joint_qd_indices],
        )
        return bound

    @override
    def initial_state(self, num_envs: int, action_dim: int, device: torch.device) -> TensorDict:
        mdp_state = super().initial_state(num_envs, action_dim, device)
        worlds = torch.arange(num_envs, device=device, dtype=torch.long).unsqueeze(-1)
        mdp_state["command_rng"] = (
            (self.seed % 2147483646) + worlds * 104729
        ) % 2147483646 + 1
        # Separate streams keep physical pose samples independent of the number
        # of command changes during the previous episode.
        mdp_state["reset_rng"] = (
            mdp_state["command_rng"] * 48271 + 7919
        ) % 2147483646 + 1
        mdp_state["spawn_height"] = mdp_state["action_history"].new_zeros((num_envs, 1))
        return mdp_state

    @property
    @override
    def replay_fields(self) -> tuple[str, ...]:
        return (*super().replay_fields, "command_rng", "reset_rng", "spawn_height")

    @override
    def prepare_reset(
        self,
        mdp_state: TensorDict,
        ids: torch.Tensor | slice,
    ) -> tuple[TensorDict, dict[str, TensorDict]]:
        next_mdp_state, poses = super().prepare_reset(mdp_state, ids)
        if self._nominal_pose is None or self._joint_limits is None:
            raise RuntimeError(
                "Bind LocomotionMDP to a scene before sampling reset poses"
            )
        pose = self._nominal_pose[ids]
        if isinstance(ids, slice):
            pose = pose.clone()
        root, joints = pose["root_pose"], pose["joint_pos"]
        rng = next_mdp_state["reset_rng"][ids]
        if self._spawn_locations is not None and len(self._spawn_locations):
            sample, rng = self._uniform(rng, 1, joints.dtype)
            index = (sample[:, 0] * len(self._spawn_locations)).long()
            anchor = self._spawn_locations[index]
            root[:, :3] += anchor
            next_mdp_state["spawn_height"][ids] = anchor[:, 2:3]
        draws = (rng * self._pose_multipliers) % 2147483647
        noise = (draws >> 7).to(joints.dtype) * (1.0 / (1 << 24))
        next_mdp_state["reset_rng"][ids] = draws[:, -1:]
        samples = torch.lerp(*self._reset_bounds, noise)
        root[:, :2] += samples[:, :2]
        yaw = samples[:, 2]
        root[:, 3:7] = quat_mul(quat_from_yaw(yaw), root[:, 3:7])
        lower, upper = self._joint_limits
        end = 3 + joints.shape[-1]
        pose["joint_pos"] = (joints + samples[:, 3:end]).clamp(min=lower[ids], max=upper[ids])
        if self.uniform_root_linear_velocity:
            linear = samples[:, end:]
            pose["root_twist"] = torch.cat((linear, torch.zeros_like(linear)), dim=-1)
        poses[self.entity] = pose
        return next_mdp_state, poses

    @staticmethod
    def _uniform(
        rng: torch.Tensor,
        count: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Park–Miller with one explicit RNG state per world.
        samples = []
        for _ in range(count):
            rng = (rng * 48271) % 2147483647
            samples.append((rng >> 7).to(dtype) * (1.0 / (1 << 24)))
        return torch.cat(samples, dim=-1), rng


@dataclass
class VelocityMDP(LocomotionMDP):
    uniform_root_linear_velocity: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.1, 0.1)}
    )
    hindsight: str | None = None
    hindsight_steps: int = 10
    vx: tuple[float, float] = (-1.0, 1.0)
    vy: tuple[float, float] = (-0.8, 0.8)
    yaw_rate: tuple[float, float] = (-1.0, 1.0)
    hold_steps: int = 250
    xy_resample_probability: float = 0.5
    yaw_resample_probability: float = 0.5
    heading_probability: float = 0.5
    heading_range: tuple[float, float] = (-torch.pi, torch.pi)
    heading_gain: tuple[float, float] = (0.5, 1.0)
    _root_body_index: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.hold_steps < 1:
            raise ValueError("hold_steps must be positive")
        if any(lo > hi for lo, hi in (self.vx, self.vy, self.yaw_rate, self.heading_range)):
            raise ValueError("Command ranges must be ordered")
        if any(not 0 <= p <= 1 for p in (
            self.xy_resample_probability, self.yaw_resample_probability, self.heading_probability,
        )):
            raise ValueError("Command probabilities must be between zero and one")
        if not 0 <= self.heading_gain[0] <= self.heading_gain[1] < float("inf"):
            raise ValueError("heading_gain must be a finite, ordered nonnegative range")

    def make_hindsight(self):
        from .hindsight import TrajectoryHindsight, TwistHindsight
        from .terms import TrackVelocity, VelocityCommandError

        command = self.observations["command"]
        native = [name for name, _ in command.terms if name != "goal"]
        if len(native) != 1 or "tracking" not in self.rewards:
            raise ValueError("Expected one locomotion command and a tracking reward group")
        twist = native == ["velocity_command"] and all(
            isinstance(term, (TrackVelocity, VelocityCommandError)) for _, term in self.rewards["tracking"].terms
        )
        if self.hindsight == "twist":
            return TwistHindsight(self.hindsight_steps, separate=not twist)
        if self.hindsight == "trajectory" and twist:
            return TrajectoryHindsight(self.hindsight_steps)
        raise ValueError("Set task.mdp.hindsight=twist or use trajectory on a twist tracking task")

    @override
    def _initialize(self, scene: "Scene") -> Self:
        bound = super()._initialize(scene)
        if self.hindsight is not None:
            from .hindsight import bind_hindsight

            bind_hindsight(bound, scene)
        if self.heading_probability:
            (bound._root_body_index,), _ = scene.entities[self.entity].find_bodies(self.root_body)
        return bound

    @property
    @override
    def physical_fields(self) -> frozenset[tuple[str, str]] | None:
        fields = super().physical_fields
        if fields is None or not self.heading_probability:
            return fields
        return fields | {(self.entity, "body_pose_w")}

    @override
    def visualizations(self) -> tuple["TaskVisualization", ...]:
        from newrl.visualizations.velocity import VelocityVectors

        return (*super().visualizations(), VelocityVectors(self.entity))

    @override
    def initial_state(self, num_envs: int, action_dim: int, device: torch.device) -> TensorDict:
        mdp_state = super().initial_state(num_envs, action_dim, device)
        mdp_state["command_steps_left"] = torch.zeros_like(mdp_state["command_rng"])
        mdp_state["velocity_command"] = mdp_state["action_history"].new_zeros(
            (num_envs, 3)
        )
        mdp_state["heading_target"] = mdp_state["velocity_command"].new_zeros((num_envs, 1))
        mdp_state["heading_gain"] = mdp_state["velocity_command"].new_zeros((num_envs, 1))
        mdp_state["heading_mode"] = torch.zeros((num_envs, 1), dtype=torch.bool, device=device)
        return mdp_state

    @property
    @override
    def replay_fields(self) -> tuple[str, ...]:
        return (
            *super().replay_fields, "command_steps_left", "velocity_command",
            "heading_target", "heading_mode", "heading_gain",
        )

    @override
    def prepare_reset(
        self,
        mdp_state: TensorDict,
        ids: torch.Tensor | slice,
    ) -> tuple[TensorDict, dict[str, TensorDict]]:
        next_mdp_state, poses = super().prepare_reset(mdp_state, ids)
        selected = torch.zeros_like(
            next_mdp_state["command_steps_left"], dtype=torch.bool
        )
        selected[ids] = True
        self._sample_command(next_mdp_state, selected, reset=True)

        return next_mdp_state, poses

    @override
    def finalize_reset(
        self, physical_state: TensorDict, mdp_state: TensorDict, ids: torch.Tensor | slice,
    ) -> TensorDict:
        state = super().finalize_reset(physical_state, mdp_state, ids)
        if self.heading_probability:
            selected = torch.zeros_like(state["heading_mode"])
            selected[ids] = True
            self._update_heading(physical_state, state, selected)
        return state

    @override
    def _advance_task_state(
        self,
        physical_state: TensorDict,
        state: TensorDict,
    ) -> dict[str, torch.Tensor]:
        command = state["velocity_command"]
        steps_left = (state["command_steps_left"] - 1).clamp_min(0)
        state["command_steps_left"] = steps_left
        self._sample_command(state, steps_left == 0)
        if self.heading_probability:
            self._update_heading(physical_state, state, state["heading_mode"])
        return {"velocity_command": command}

    def _update_heading(
        self, physical_state: TensorDict, state: TensorDict, selected: torch.Tensor,
    ) -> None:
        if self._root_body_index is None:
            raise RuntimeError("Bind VelocityMDP to a scene before computing headings")
        q = physical_state[self.entity, "body_pose_w"][..., self._root_body_index, 3:7]
        x, y, z, w = q.unbind(-1)
        heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square())).unsqueeze(-1)
        yaw = (state["heading_gain"] * wrap_to_pi(state["heading_target"] - heading)).clamp(*self.yaw_rate)
        command = state["velocity_command"]
        state["velocity_command"] = torch.cat((
            command[..., :2], torch.where(selected & state["heading_mode"], yaw, command[..., 2:3]),
        ), dim=-1)

    def _sample_command(self, mdp_state: TensorDict, selected: torch.Tensor, *, reset: bool = False) -> None:
        """Set commands and hold counters for selected worlds at reset or resampling."""
        previous = mdp_state["velocity_command"]
        samples, rng = self._uniform(mdp_state["command_rng"], 8, previous.dtype)
        mdp_state["command_rng"] = torch.where(selected, rng, mdp_state["command_rng"])
        xy_selected = selected & ((samples[..., 3:4] < self.xy_resample_probability) | reset)
        yaw_selected = selected & ((samples[..., 4:5] < self.yaw_resample_probability) | reset)
        # Scalar bounds avoid host-to-device copies during reset capture.
        sampled = torch.stack([
            low + (high - low) * samples[..., axis]
            for axis, (low, high) in enumerate((self.vx, self.vy, self.yaw_rate))
        ], dim=-1)
        mdp_state["velocity_command"] = torch.cat((
            torch.where(xy_selected, sampled[..., :2], previous[..., :2]),
            torch.where(yaw_selected, sampled[..., 2:3], previous[..., 2:3]),
        ), dim=-1)
        mdp_state["heading_mode"] = torch.where(
            yaw_selected, samples[..., 5:6] < self.heading_probability, mdp_state["heading_mode"],
        )
        target = self.heading_range[0] + (self.heading_range[1] - self.heading_range[0]) * samples[..., 6:7]
        mdp_state["heading_target"] = torch.where(yaw_selected, target, mdp_state["heading_target"])
        gain = self.heading_gain[0] + (self.heading_gain[1] - self.heading_gain[0]) * samples[..., 7:8]
        mdp_state["heading_gain"] = torch.where(yaw_selected, gain, mdp_state["heading_gain"])
        mdp_state["command_steps_left"] = torch.where(
            selected, self.hold_steps, mdp_state["command_steps_left"]
        )
