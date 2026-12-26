"""Locomotion with an arm driven outside the policy, for planner-steered loco-manipulation.

The policy controls the legs only. The MDP samples a body command (base
height and pitch) and absolute arm joint targets; a ``CommandedJointPosition``
action writes those targets to the arm drives every control step, so the
policy learns to stay balanced and track base commands while the arm moves.
"""

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar, Self, override

import torch
from tensordict import TensorDict

from newrl.core.mdp import RewardBounds
from newrl.mdp.observations import BodyHeight, ProjectedGravity
from newrl.mdp.rewards import weighted_bounds
from newrl.tasks.locomotion.mdp import VelocityMDP
from newrl.utils.config import runtime_field
from newrl.utils.symmetry import SymmetryTransform

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass
class ArmLocomotionMDP(VelocityMDP):
    """Velocity tracking plus a body command and planner-like arm joint commands.

    ``arm_command`` moves toward a sampled goal at a sampled joint speed and
    holds there until the next goal, so commands range from slow sweeps to
    near-steps, as a sampling planner issues them. Goals are uniform within
    ``arm_ranges`` (joint-name pattern -> (low, high) rad). With probability
    ``stand_probability`` a velocity resample commands standing still.
    """

    arm_joints: str | tuple[str, ...] = "arm_.*"
    arm_ranges: dict[str, tuple[float, float]] = field(default_factory=dict)
    arm_hold_steps: tuple[int, int] = (25, 150)
    arm_speed: tuple[float, float] = (0.5, 4.0)
    height: tuple[float, float] = (0.40, 0.55)
    pitch: tuple[float, float] = (-0.3, 0.3)
    stand_probability: float = 0.2
    _arm_indices: torch.Tensor | None = field(default=None, init=False, repr=False)
    _arm_bounds: tuple[torch.Tensor, torch.Tensor] | None = field(default=None, init=False, repr=False)
    _control_dt: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 1 <= self.arm_hold_steps[0] <= self.arm_hold_steps[1]:
            raise ValueError("arm_hold_steps must be a positive, ordered range")
        if not 0 < self.arm_speed[0] <= self.arm_speed[1]:
            raise ValueError("arm_speed must be a positive, ordered range")
        if self.height[0] > self.height[1] or self.pitch[0] > self.pitch[1]:
            raise ValueError("Body command ranges must be ordered")
        if any(lo > hi for lo, hi in self.arm_ranges.values()):
            raise ValueError("arm_ranges must be ordered")
        if not 0 <= self.stand_probability <= 1:
            raise ValueError("stand_probability must be between zero and one")

    @override
    def _initialize(self, scene: "Scene") -> Self:
        bound = super()._initialize(scene)
        robot = scene.entities[self.entity]
        indices, names = robot.find_joints(self.arm_joints)
        if not indices:
            raise ValueError(f"No arm joints match {self.arm_joints!r}")
        bound._arm_indices = torch.tensor(indices, device=robot.joint_q_indices.device)
        lower, upper = (limit[0, bound._arm_indices] for limit in bound._joint_limits)
        lower, upper = lower.clone(), upper.clone()
        for pattern, (lo, hi) in self.arm_ranges.items():
            matched, _ = robot.find_joints(pattern)
            columns = [indices.index(index) for index in matched if index in indices]
            if not columns:
                raise ValueError(f"arm_ranges pattern {pattern!r} matches no arm joint")
            lower[columns], upper[columns] = lo, hi
        if torch.any(lower > upper):
            raise ValueError("arm_ranges must lie within the joint limits")
        bound._arm_bounds = (lower, upper)
        bound._control_dt = scene.control_dt
        return bound

    @property
    def arm_width(self) -> int:
        if self._arm_indices is None:
            raise RuntimeError("Bind ArmLocomotionMDP to a scene first")
        return len(self._arm_indices)

    @override
    def initial_state(self, num_envs: int, action_dim: int, device: torch.device) -> TensorDict:
        state = super().initial_state(num_envs, action_dim, device)
        worlds = torch.arange(num_envs, device=device, dtype=torch.long).unsqueeze(-1)
        state["arm_rng"] = (state["reset_rng"] * 69621 + 104723) % 2147483646 + 1
        zeros = state["velocity_command"].new_zeros
        state["arm_command"] = zeros((num_envs, self.arm_width))
        state["arm_goal"] = zeros((num_envs, self.arm_width))
        state["arm_speed"] = zeros((num_envs, 1))
        state["arm_steps_left"] = torch.zeros_like(worlds)
        state["body_command"] = zeros((num_envs, 2))
        return state

    @property
    @override
    def replay_fields(self) -> tuple[str, ...]:
        return (
            *super().replay_fields, "arm_rng", "arm_command", "arm_goal", "arm_speed",
            "arm_steps_left", "body_command",
        )

    @override
    def prepare_reset(
        self, mdp_state: TensorDict, ids: torch.Tensor | slice,
    ) -> tuple[TensorDict, dict[str, TensorDict]]:
        state, poses = super().prepare_reset(mdp_state, ids)
        selected = torch.zeros_like(state["arm_steps_left"], dtype=torch.bool)
        selected[ids] = True
        # Start from the nominal arm pose so the first command does not jump.
        nominal = self._nominal_pose["joint_pos"][:, self._arm_indices]
        state["arm_command"] = torch.where(selected, nominal, state["arm_command"])
        self._sample_arm_goal(state, selected)
        return state, poses

    @override
    def _advance_task_state(self, physical_state: TensorDict, state: TensorDict) -> dict[str, torch.Tensor]:
        extra = super()._advance_task_state(physical_state, state)
        steps_left = (state["arm_steps_left"] - 1).clamp_min(0)
        state["arm_steps_left"] = steps_left
        self._sample_arm_goal(state, steps_left == 0)
        limit = state["arm_speed"] * self._control_dt
        state["arm_command"] = state["arm_command"] + (
            state["arm_goal"] - state["arm_command"]
        ).clamp(-limit, limit)
        return extra

    @override
    def _sample_command(self, mdp_state: TensorDict, selected: torch.Tensor, *, reset: bool = False) -> None:
        super()._sample_command(mdp_state, selected, reset=reset)
        samples, rng = self._uniform(mdp_state["command_rng"], 3, mdp_state["velocity_command"].dtype)
        mdp_state["command_rng"] = torch.where(selected, rng, mdp_state["command_rng"])
        stand = selected & (samples[..., :1] < self.stand_probability)
        mdp_state["velocity_command"] = torch.where(stand, 0.0, mdp_state["velocity_command"])
        mdp_state["heading_mode"] = mdp_state["heading_mode"] & ~stand
        body = torch.stack([
            lo + (hi - lo) * samples[..., i + 1]
            for i, (lo, hi) in enumerate((self.height, self.pitch))
        ], dim=-1)
        mdp_state["body_command"] = torch.where(selected, body, mdp_state["body_command"])

    def _sample_arm_goal(self, state: TensorDict, selected: torch.Tensor) -> None:
        """Sample a new goal, speed and hold for the selected worlds."""
        width = self.arm_width
        samples, rng = self._uniform(state["arm_rng"], width + 2, state["arm_goal"].dtype)
        state["arm_rng"] = torch.where(selected, rng, state["arm_rng"])
        lower, upper = self._arm_bounds
        goal = lower + (upper - lower) * samples[..., :width]
        speed = self.arm_speed[0] + (self.arm_speed[1] - self.arm_speed[0]) * samples[..., width:width + 1]
        low, high = self.arm_hold_steps
        hold = (low + ((high - low + 1) * samples[..., width + 1:]).long()).clamp_max(high)
        state["arm_goal"] = torch.where(selected, goal, state["arm_goal"])
        state["arm_speed"] = torch.where(selected, speed, state["arm_speed"])
        state["arm_steps_left"] = torch.where(selected, hold, state["arm_steps_left"])


@dataclass(frozen=True)
class ArmCommandObservation:
    """The commanded arm joint targets, mirrored with the entity's joint map.

    ``arm_joints`` must match the MDP's ``arm_joints``.
    """

    entity: str = "robot"
    arm_joints: str | tuple[str, ...] = "arm_.*"
    physical_fields: ClassVar[frozenset] = frozenset()
    _names: tuple[str, ...] | None = runtime_field()

    def _initialize(self, scene: "Scene") -> Self:
        _, names = scene.entities[self.entity].find_joints(self.arm_joints)
        return replace(self, _names=tuple(names))

    @property
    def shape(self) -> torch.Size:
        if self._names is None:
            raise RuntimeError("Initialize the observation against a scene before reading its shape")
        return torch.Size((len(self._names),))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return mdp_state["arm_command"]

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        return SymmetryTransform.from_names(self._names, scene.entities[self.entity].joint_mirror)


@dataclass(frozen=True)
class BodyCommandObservation:
    """The commanded base height and pitch."""

    physical_fields: ClassVar[frozenset] = frozenset()

    @property
    def shape(self) -> torch.Size:
        return torch.Size((2,))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return mdp_state["body_command"]

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        return SymmetryTransform((0, 1), (1, 1))


@dataclass(frozen=True)
class TrackBodyHeight:
    """Exponentially reward base height above the spawn ground matching the command."""

    height: BodyHeight
    weight: float
    sigma: float

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(self.weight, 1.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return self.height.physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        return replace(self, height=self.height._initialize(scene))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        height = self.height(physical_state, mdp_state)[:, :1] - mdp_state["spawn_height"]
        error = height - mdp_state["body_command"][:, :1]
        return self.weight * (-error.square() / self.sigma**2).exp()


@dataclass(frozen=True)
class TrackBodyPitch:
    """Exponentially reward zero roll and the commanded pitch (positive nose down).

    The target projected gravity is (sin p, 0, -cos p) in the base frame.
    """

    gravity: ProjectedGravity
    weight: float
    sigma: float

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(self.weight, 1.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return self.gravity.physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        return replace(self, gravity=self.gravity._initialize(scene))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        gravity = self.gravity(physical_state, mdp_state)[:, 0]
        pitch = mdp_state["body_command"][:, 1:2]
        target = torch.cat((pitch.sin(), torch.zeros_like(pitch), -pitch.cos()), dim=-1)
        error = (gravity - target).square().sum(dim=-1, keepdim=True)
        return self.weight * (-error / self.sigma**2).exp()
