from tensordict import TensorDict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from math import inf, isfinite
from typing import override, ClassVar, Self, TYPE_CHECKING

import torch
import warp as wp

from newrl.utils.config import runtime_field
from newrl.utils.math import yaw_rotate

from .observations import (
    BodyAngularVelocity,
    BodyHeight,
    BodyLinearVelocity,
    JointVelocity,
)

if TYPE_CHECKING:
    from newrl.scene import Scene
    from newrl.scene import Entity


def _weighted_range(weight: float, maximum: float = inf) -> tuple[float, float]:
    """Bounds for a weighted quantity between zero and maximum."""
    if weight == 0:
        return 0.0, 0.0
    endpoint = weight * maximum
    return min(0.0, endpoint), max(0.0, endpoint)


@dataclass(frozen=True)
class Survival:
    """Constant reward on every transition, including terminal transitions."""

    weight: float = 1.0
    physical_fields: ClassVar[frozenset] = frozenset()

    @property
    def range(self) -> tuple[float, float]:
        return self.weight, self.weight

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return torch.full_like(mdp_state["episode_step"], self.weight, dtype=torch.float32)


@dataclass(frozen=True)
class ActionRate:
    """Penalize the squared finite difference of normalized actions per environment.

    ``order=1`` penalizes the change from the previous action, ``order=2`` the
    second difference ``a - 2 a[-1] + a[-2]`` (action jerk).
    """

    weight: float
    order: int = 1
    physical_fields: ClassVar[frozenset] = frozenset()

    def __post_init__(self) -> None:
        if self.order not in (1, 2):
            raise ValueError("ActionRate order must be 1 or 2")

    @property
    def action_history_steps(self) -> int:
        return self.order

    @property
    def range(self) -> tuple[float, float]:
        return _weighted_range(-self.weight)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        history = mdp_state["action_history"]
        delta = mdp_state["action"] - history[..., -1, :]
        if self.order == 2:
            delta = delta - (history[..., -1, :] - history[..., -2, :])
        return -self.weight * delta.square().sum(dim=-1, keepdim=True)


def _resolve_joint_indices(
    entity: "Entity",
    joint_names: str | Sequence[str],
    preserve_order: str | Sequence[str] = False,
) -> torch.Tensor:
    """Full-match joint labels, or their final path component, in scene order."""
    try:
        selected, _ = entity.find_joints(joint_names, preserve_order)
    except ValueError as exc:
        raise ValueError(f"Invalid joint selection {joint_names!r}: {exc}") from exc
    return torch.tensor(selected, device=entity.joint_qd_indices.device, dtype=torch.long)


@dataclass(frozen=True)
class _JointTerm:
    weight: float
    entity: str = "robot"
    joint_names: str | Sequence[str] = ".*"
    preserve_order: bool = field(default=False, kw_only=True)
    _indices: torch.Tensor | None = runtime_field()

    @property
    def range(self) -> tuple[float, float]:
        return _weighted_range(-self.weight)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "joint_vel")})

    def _initialize(self, scene: "Scene") -> Self:
        entity = scene.entities[self.entity]
        indices = _resolve_joint_indices(entity, self.joint_names, self.preserve_order)
        return replace(self, _indices=indices)

    def _select(self, values: torch.Tensor) -> torch.Tensor:
        if self._indices is None:
            raise RuntimeError("Bind the joint term to a scene before evaluating it")
        return values.index_select(-1, self._indices)

    def _velocity(self, physical_state: TensorDict) -> torch.Tensor:
        return self._select(physical_state[self.entity, "joint_vel"])


@dataclass(frozen=True)
class JointEnergy1(_JointTerm):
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
class JointAcc2(_JointTerm):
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
class JointVel2(_JointTerm):
    """Penalize the squared joint velocity."""

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        velocity = self._velocity(physical_state)
        return -self.weight * velocity.square().sum(dim=-1, keepdim=True)


@dataclass(frozen=True)
class TrackVelocity:
    """Exponentially reward matching a command component in the yaw frame."""

    velocity: BodyLinearVelocity | BodyAngularVelocity
    components: slice
    weight: float
    sigma: float

    @property
    def range(self) -> tuple[float, float]:
        return _weighted_range(self.weight, 1.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return self.velocity.physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        return replace(self, velocity=self.velocity._initialize(scene))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        measured = self.velocity(physical_state, mdp_state)[:, 0, self.components]
        target = mdp_state["velocity_command"][:, self.components]
        squared_error = (measured - target).square().sum(dim=-1, keepdim=True)
        return self.weight * (-squared_error / self.sigma**2).exp()


@dataclass(frozen=True)
class FootSlip:
    """Penalize horizontal foot body velocity while the foot carries load."""

    sensor: str
    weight: float
    _velocity: BodyLinearVelocity | None = runtime_field()

    @property
    def range(self) -> tuple[float, float]:
        return _weighted_range(-self.weight)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        fields = frozenset({(self.sensor, "loaded")})
        return (
            fields
            if self._velocity is None
            else fields | self._velocity.physical_fields
        )

    def _initialize(self, scene: "Scene") -> Self:
        config = scene.sensors[self.sensor].config
        velocity = BodyLinearVelocity(config.entity, config.body_names)._initialize(
            scene
        )
        return replace(self, _velocity=velocity)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        velocity = self._velocity(physical_state, mdp_state)
        loaded = physical_state[self.sensor, "loaded"]
        speed_sq = velocity[..., :2].square().sum(-1)
        return -self.weight * (speed_sq * loaded).sum(-1, keepdim=True)


@dataclass(frozen=True)
class UndesiredContact:
    """Penalize each configured body loaded against the sensor's counterpart."""

    sensor: str
    weight: float
    _num_bodies: int | None = runtime_field()

    @property
    def range(self) -> tuple[float, float]:
        return _weighted_range(-self.weight, inf if self._num_bodies is None else self._num_bodies)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.sensor, "loaded")})

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        return replace(self, _num_bodies=scene.sensors[self.sensor].body_ids.shape[-1])

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        loaded = physical_state[self.sensor, "loaded"]
        return -self.weight * loaded.sum(dim=-1, keepdim=True).float()


@dataclass(frozen=True)
class FeetAirTimeInRange:
    """Reward the number of feet whose current air time lies strictly in a range.

    This is mjlab's velocity-task feet_air_time, without command gating.
    """

    sensor: str
    weight: float
    threshold_min: float = 0.05
    threshold_max: float = 0.5
    _num_feet: int | None = runtime_field()

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold_min < self.threshold_max:
            raise ValueError("Air-time thresholds must satisfy 0 <= min < max")

    @property
    def range(self) -> tuple[float, float]:
        """Use a conservative bound until the scene supplies the foot count."""
        maximum = inf if self._num_feet is None else self._num_feet
        return _weighted_range(self.weight, maximum)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.sensor, "current_air_time")})

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        sensor = scene.sensors[self.sensor]
        return replace(self, _num_feet=sensor.body_ids.shape[-1])

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        air = physical_state[self.sensor, "current_air_time"]
        in_range = (air > self.threshold_min) & (air < self.threshold_max)
        return self.weight * in_range.sum(dim=-1, keepdim=True).float()


@dataclass(frozen=True)
class FeetAirTimeOnContact:
    """Reward completed air time above a threshold at first contact.

    This is Isaac Lab's velocity-task feet_air_time, without command gating.
    Each foot that touched down this control step contributes
    ``min(last_air_time, threshold_max) - threshold``. The upper clamp stops
    a hovering foot from accumulating unbounded credit.
    """

    sensor: str
    weight: float
    threshold: float = 0.5
    threshold_max: float = 1.0
    _num_feet: int | None = runtime_field()

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold < self.threshold_max < inf:
            raise ValueError("Air-time thresholds must satisfy 0 <= threshold < threshold_max")

    @property
    def range(self) -> tuple[float, float]:
        n = inf if self._num_feet is None else self._num_feet
        lo, hi = -self.threshold * n, (self.threshold_max - self.threshold) * n
        if self.weight == 0.0:
            return 0.0, 0.0
        a, b = self.weight * lo, self.weight * hi
        return min(a, b), max(a, b)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.sensor, "first_contact"), (self.sensor, "last_air_time")})

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        sensor = scene.sensors[self.sensor]
        return replace(self, _num_feet=sensor.body_ids.shape[-1])

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        first = physical_state[self.sensor, "first_contact"].float()
        last_air = physical_state[self.sensor, "last_air_time"].clamp(max=self.threshold_max)
        return self.weight * ((last_air - self.threshold) * first).sum(dim=-1, keepdim=True)


@dataclass(frozen=True)
class FeetDutyCycle:
    """Reward feet for holding a symmetric swing-stance duty cycle.

    This is relic's ``adaptive_air_time_reward``. Each foot earns the time it
    has spent in its current phase, and nothing once that time exceeds half
    the cycle, so the gradient pulls every swing and every stance towards the
    same duration without prescribing a phase offset between feet. While no
    motion is commanded and the base is slower than ``velocity_threshold``,
    the term instead rewards standing: stance time minus swing time, clipped
    to the same half cycle.
    """

    sensor: str
    base: BodyLinearVelocity
    weight: float
    cycle_time: float = 0.6
    velocity_threshold: float = 0.5
    _num_feet: int | None = runtime_field()

    def __post_init__(self) -> None:
        if not 0.0 < self.cycle_time < inf:
            raise ValueError("cycle_time must be positive and finite")

    @property
    def range(self) -> tuple[float, float]:
        """The standing branch is signed, so the reward is bounded either way."""
        feet = inf if self._num_feet is None else self._num_feet
        bound = abs(self.weight) * feet * self.cycle_time / 2.0
        return -bound, bound

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({
            (self.sensor, "current_air_time"),
            (self.sensor, "current_contact_time"),
        }) | self.base.physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        sensor = scene.sensors[self.sensor]
        return replace(
            self, base=self.base._initialize(scene), _num_feet=sensor.body_ids.shape[-1]
        )

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        mode_time = self.cycle_time / 2.0
        air = physical_state[self.sensor, "current_air_time"]
        contact = physical_state[self.sensor, "current_contact_time"]
        zero = torch.zeros((), device=air.device, dtype=air.dtype)
        swing = torch.where((air > 0.0) & (air < mode_time), air, zero)
        stance = torch.where((contact > 0.0) & (contact < mode_time), contact, zero)
        standing = (contact - air).clamp(-mode_time, mode_time)
        speed = self.base(physical_state, mdp_state)[:, 0, :2].norm(dim=-1, keepdim=True)
        commanded = mdp_state["velocity_command"].norm(dim=-1, keepdim=True)
        moving = (commanded > 0.0) | (speed > self.velocity_threshold)
        per_foot = torch.where(moving, swing + stance, standing)
        return self.weight * per_foot.sum(dim=-1, keepdim=True)


@dataclass(frozen=True)
class FeetTimingVariance:
    """Penalize feet whose completed swing and stance durations disagree.

    This is relic's ``air_time_variance_penalty``, over the population
    variance of the last completed swing and stance of each foot. Durations
    are clipped at ``cap`` so one foot left in the air cannot dominate.
    """

    sensor: str
    weight: float
    cap: float = 0.5
    _num_feet: int | None = runtime_field()

    def __post_init__(self) -> None:
        if not 0.0 < self.cap < inf:
            raise ValueError("cap must be positive and finite")

    @property
    def range(self) -> tuple[float, float]:
        """Each variance peaks at ``cap**2 / 4``, with half the feet at each end."""
        return _weighted_range(-self.weight, self.cap**2 / 2.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({
            (self.sensor, "last_air_time"), (self.sensor, "last_contact_time"),
        })

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        sensor = scene.sensors[self.sensor]
        feet = sensor.body_ids.shape[-1]
        if feet < 2:
            raise ValueError(f"Timing variance needs at least two feet, got {feet}")
        return replace(self, _num_feet=feet)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        spread = torch.zeros_like(physical_state[self.sensor, "last_air_time"][..., :1])
        for name in ("last_air_time", "last_contact_time"):
            duration = physical_state[self.sensor, name].clamp(max=self.cap)
            spread = spread + duration.var(dim=-1, keepdim=True, correction=0)
        return -self.weight * spread


@dataclass(frozen=True)
class FootClearance:
    """Reward swinging feet for clearing a target height over flat ground.

    This is relic's ``foot_clearance_reward``. Each foot's squared height
    error is weighted by ``tanh(speed_scale * horizontal speed)``, so a
    planted foot is not asked to lift while a swinging one is. The height is
    absolute, so the term assumes the feet swing over level ground.
    """

    sensor: str
    weight: float
    target_height: float = 0.1
    scale: float = 0.2236  # relic's sqrt(0.05)
    speed_scale: float = 2.0
    _height: BodyHeight | None = runtime_field()
    _velocity: BodyLinearVelocity | None = runtime_field()

    def __post_init__(self) -> None:
        if not 0.0 < self.scale < inf:
            raise ValueError("scale must be positive and finite")

    @property
    def range(self) -> tuple[float, float]:
        return _weighted_range(self.weight, 1.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        if self._height is None or self._velocity is None:
            return frozenset()
        return self._height.physical_fields | self._velocity.physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        config = scene.sensors[self.sensor].config
        return replace(
            self,
            _height=BodyHeight(config.entity, config.body_names)._initialize(scene),
            _velocity=BodyLinearVelocity(
                config.entity, config.body_names
            )._initialize(scene),
        )

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        if self._height is None or self._velocity is None:
            raise RuntimeError("Initialize foot clearance against a scene before evaluation")
        error = (self._height(physical_state, mdp_state) - self.target_height).square()
        speed = self._velocity(physical_state, mdp_state)[..., :2].norm(dim=-1)
        weighted = error * (self.speed_scale * speed).tanh()
        return self.weight * (-weighted.sum(dim=-1, keepdim=True) / self.scale).exp()


@dataclass(frozen=True)
class BodyUpright:
    """Reward the body's up axis aligning with world up, in ``[0, 1]`` per body.

    Uses ``-projected_gravity_z`` (1 when upright, 0 at 90° or inverted). Multiple
    bodies are averaged. ``weight`` scales that unit score.
    """

    entity: str
    body_names: str | Sequence[str]
    weight: float = 1.0
    preserve_order: bool = field(default=False, kw_only=True)
    _indices: torch.Tensor | None = runtime_field()

    @property
    def range(self) -> tuple[float, float]:
        return _weighted_range(self.weight, 1.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "projected_gravity")})

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        selected, _ = scene.entities[self.entity].find_bodies(self.body_names, self.preserve_order)
        return replace(self, _indices=torch.tensor(selected, device=scene.entities[self.entity].body_indices.device, dtype=torch.long))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        gravity = physical_state[self.entity, "projected_gravity"].index_select(-2, self._indices)
        upright = (-gravity[..., 2]).clamp(0.0, 1.0)
        return self.weight * upright.mean(dim=-1, keepdim=True)


@dataclass(frozen=True)
class BodyAngularVelocity2:
    """Penalize squared angular velocity after scaling each axis in the chosen frame."""

    entity: str
    body_names: str | Sequence[str]
    weight: float
    axis: tuple[float, float, float] = (1.0, 1.0, 1.0)
    frame: str = "world"
    preserve_order: bool = field(default=False, kw_only=True)
    _velocity: BodyAngularVelocity | None = runtime_field()
    _axis: torch.Tensor | None = runtime_field()

    def __post_init__(self) -> None:
        if len(self.axis) != 3 or not all(isfinite(scale) for scale in self.axis):
            raise ValueError("axis must contain three finite component scales")
        self._velocity_term()

    def _velocity_term(self) -> BodyAngularVelocity:
        return BodyAngularVelocity(
            self.entity, self.body_names, frame=self.frame, preserve_order=self.preserve_order
        )

    @property
    def range(self) -> tuple[float, float]:
        return _weighted_range(-self.weight if any(self.axis) else 0.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return self._velocity_term().physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        velocity = self._velocity_term()._initialize(scene)
        device = scene.entities[self.entity].body_indices.device
        return replace(self, _velocity=velocity, _axis=torch.tensor(self.axis, device=device))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        velocity = self._velocity(physical_state, mdp_state)
        squared_speed = (velocity * self._axis).square().sum(dim=(-2, -1))
        return -self.weight * squared_speed.unsqueeze(-1)


@dataclass(frozen=True)
class BodyLinearVelocity2:
    """Penalize squared linear velocity after scaling each axis in the chosen frame."""

    entity: str
    body_names: str | Sequence[str]
    weight: float
    axis: tuple[float, float, float] = (1.0, 1.0, 1.0)
    frame: str = "world"
    preserve_order: bool = field(default=False, kw_only=True)
    _velocity: BodyLinearVelocity | None = runtime_field()
    _axis: torch.Tensor | None = runtime_field()

    def __post_init__(self) -> None:
        if len(self.axis) != 3 or not all(isfinite(scale) for scale in self.axis):
            raise ValueError("axis must contain three finite component scales")
        self._velocity_term()

    def _velocity_term(self) -> BodyLinearVelocity:
        return BodyLinearVelocity(
            self.entity, self.body_names, frame=self.frame, preserve_order=self.preserve_order
        )

    @property
    def range(self) -> tuple[float, float]:
        return _weighted_range(-self.weight if any(self.axis) else 0.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return self._velocity_term().physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        velocity = self._velocity_term()._initialize(scene)
        device = scene.entities[self.entity].body_indices.device
        return replace(self, _velocity=velocity, _axis=torch.tensor(self.axis, device=device))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        velocity = self._velocity(physical_state, mdp_state)
        squared_speed = (velocity * self._axis).square().sum(dim=(-2, -1))
        return -self.weight * squared_speed.unsqueeze(-1)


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
        return _weighted_range(self.weight, 1.0)

    def _initialize(self, scene: "Scene") -> Self:
        import warp as wp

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
    def range(self) -> tuple[float, float]:
        return _weighted_range(-self.weight)

    def _initialize(self, scene: "Scene") -> Self:
        import warp as wp

        robot = scene.entities[self.entity]
        indices = _resolve_joint_indices(robot, self.joint_names, self.preserve_order)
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
class JointDeviation2(_JointTerm):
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


@dataclass(frozen=True)
class SoftLanding:
    """Penalize touchdown force above a deadband, not stance load.

    Reads ``impact_force_w``. Each body's excess over ``threshold`` (newtons)
    is summed. Landings at or below the deadband cost nothing.
    The named sensor must track contact history (air time, first contact, or
    touchdown pose).
    """

    sensor: str
    weight: float
    threshold: float
    entity: str = "robot"
    body_names: str | Sequence[str] = field(default=".*", kw_only=True)
    _indices: torch.Tensor | None = runtime_field()

    def __post_init__(self) -> None:
        if not isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("SoftLanding threshold must be finite and nonnegative")

    @property
    def range(self) -> tuple[float, float]:
        return _weighted_range(-self.weight)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.sensor, "impact_force_w")})

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        sensor = scene.sensors[self.sensor]
        if sensor.config.entity != self.entity:
            raise ValueError(
                f"SoftLanding entity {self.entity!r} does not match sensor "
                f"{self.sensor!r} entity {sensor.config.entity!r}"
            )
        slots, _ = sensor.find_bodies(self.body_names)
        return replace(
            self,
            _indices=torch.tensor(slots, device=sensor.body_ids.device, dtype=torch.long),
        )

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        if self._indices is None:
            raise RuntimeError("Bind SoftLanding to a scene before evaluating it")
        force = physical_state[self.sensor, "impact_force_w"].index_select(-2, self._indices)
        excess = (force.norm(dim=-1) - self.threshold).relu()
        return -self.weight * excess.sum(dim=-1, keepdim=True)


def _yaw(quat: torch.Tensor) -> torch.Tensor:
    """Yaw of an ``(x, y, z, w)`` quaternion."""
    x, y, z, w = quat.unbind(dim=-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))


@dataclass(frozen=True)
class RaibertHeuristic:
    """Penalize horizontal foot position against the Raibert landing target.

    Raibert's placement rule (*Legged Robots That Balance*) puts a foot where
    the hip will be halfway through the next stance if the body keeps its
    current horizontal velocity. Here that velocity is the commanded planar
    velocity plus the tangential velocity of the yaw command at the foot's
    neutral point, and the neutral point is the foot's default origin in the
    root yaw frame:

        p_des = p_nom + (stance_time / 2) * (v_xy + ω ẑ × p_nom)

    ``p_nom`` is read once from the model's authored pose. The penalty is the
    sum of squared horizontal errors of the current foot origins, in the root
    yaw frame, so a swing foot is drawn toward its landing point and a stance
    foot is kept there. ``velocity_command`` is the command that selected the
    action. The sensor only names the feet; it is not read at scoring time.
    """

    sensor: str
    weight: float
    stance_time: float = 0.3
    entity: str = "robot"
    _root: int | None = runtime_field()
    _indices: torch.Tensor | None = runtime_field()
    _nominal: torch.Tensor | None = runtime_field()

    def __post_init__(self) -> None:
        if not isfinite(self.stance_time) or self.stance_time <= 0:
            raise ValueError("stance_time must be finite and positive")

    @property
    def range(self) -> tuple[float, float]:
        return _weighted_range(-self.weight)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "body_pose_w")})

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        sensor = scene.sensors[self.sensor]
        if sensor.config.entity != self.entity:
            raise ValueError(
                f"RaibertHeuristic entity {self.entity!r} does not match sensor "
                f"{self.sensor!r} entity {sensor.config.entity!r}"
            )
        robot = scene.entities[self.entity]
        selected, _ = robot.find_bodies(sensor.config.body_names)
        root = robot.root_body_index(scene.model)
        pose = wp.to_torch(scene.model.body_q)
        root_pose = pose[robot.body_indices[0, root]]
        feet = pose[robot.body_indices[0, selected]]
        delta = feet[:, :3] - root_pose[:3]
        nominal = yaw_rotate(-_yaw(root_pose[3:7]).expand(delta.shape[0]), delta)[:, :2]
        return replace(
            self,
            _root=root,
            _indices=torch.tensor(selected, device=robot.body_indices.device, dtype=torch.long),
            _nominal=nominal.detach().clone(),
        )

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        if self._nominal is None or self._indices is None or self._root is None:
            raise RuntimeError("Bind RaibertHeuristic to a scene before evaluating it")
        bodies = physical_state[self.entity, "body_pose_w"]
        root = bodies[..., self._root, :]
        delta = bodies.index_select(-2, self._indices)[..., :3] - root[..., None, :3]
        foot_xy = yaw_rotate(
            -_yaw(root[..., 3:7]).unsqueeze(-1).expand(delta.shape[:-1]), delta
        )[..., :2]
        command = mdp_state["velocity_command"]
        vx, vy, yaw_rate = command.unbind(-1)
        vx, vy, yaw_rate = vx.unsqueeze(-1), vy.unsqueeze(-1), yaw_rate.unsqueeze(-1)
        neutral = self._nominal
        half = self.stance_time / 2
        target = neutral + half * torch.stack(
            (vx - yaw_rate * neutral[..., 1], vy + yaw_rate * neutral[..., 0]), dim=-1
        )
        error = (foot_xy - target).square().sum(dim=(-2, -1))
        return -self.weight * error.unsqueeze(-1)

