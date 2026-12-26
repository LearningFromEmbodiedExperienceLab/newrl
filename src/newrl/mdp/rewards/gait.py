"""Legged gait shaping: air time, duty cycle, clearance, and foot placement."""

from dataclasses import dataclass, replace
from math import inf, isfinite
from typing import Self, TYPE_CHECKING

import torch
import warp as wp
from tensordict import TensorDict

from newrl.core.mdp import RewardBounds
from newrl.utils.config import runtime_field
from newrl.utils.math import yaw_rotate

from ..observations import BodyHeight, BodyLinearVelocity
from .common import weighted_bounds

if TYPE_CHECKING:
    from newrl.core.scene import Scene


def _yaw(quat: torch.Tensor) -> torch.Tensor:
    """Yaw of an ``(x, y, z, w)`` quaternion."""
    x, y, z, w = quat.unbind(dim=-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))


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
    def bounds(self) -> RewardBounds:
        """Use a conservative bound until the scene supplies the foot count."""
        maximum = inf if self._num_feet is None else self._num_feet
        return weighted_bounds(self.weight, maximum)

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
    def bounds(self) -> RewardBounds:
        n = inf if self._num_feet is None else self._num_feet
        lo, hi = -self.threshold * n, (self.threshold_max - self.threshold) * n
        if self.weight == 0.0:
            return RewardBounds(0.0, 0.0)
        a, b = self.weight * lo, self.weight * hi
        return RewardBounds(min(a, b), max(a, b))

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
    to the same half cycle. Set ``always_moving`` for continuous navigation
    without velocity commands.
    """

    sensor: str
    base: BodyLinearVelocity
    weight: float
    cycle_time: float = 0.6
    velocity_threshold: float = 0.5
    always_moving: bool = False
    _num_feet: int | None = runtime_field()

    def __post_init__(self) -> None:
        if not 0.0 < self.cycle_time < inf:
            raise ValueError("cycle_time must be positive and finite")

    @property
    def bounds(self) -> RewardBounds:
        """The standing branch is signed, so the reward is bounded either way."""
        feet = inf if self._num_feet is None else self._num_feet
        bound = abs(self.weight) * feet * self.cycle_time / 2.0
        return RewardBounds(-bound, bound)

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
        if self.always_moving:
            return self.weight * (swing + stance).sum(dim=-1, keepdim=True)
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
    def bounds(self) -> RewardBounds:
        """Each variance peaks at ``cap**2 / 4``, with half the feet at each end."""
        return weighted_bounds(-self.weight, self.cap**2 / 2.0)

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
    """Reward swinging feet for clearing a target height.

    This is relic's ``foot_clearance_reward``. Each foot's squared height
    error is weighted by ``tanh(speed_scale * horizontal speed)``, so a
    planted foot is not asked to lift while a swinging one is. By default the
    target is above world zero. On stairs, use the support point at lift-off
    for each swinging foot and ignore feet without a recorded stance.
    """

    sensor: str
    weight: float
    target_height: float = 0.1
    scale: float = 0.2236  # relic's sqrt(0.05)
    speed_scale: float = 2.0
    relative_to_liftoff: bool = False
    _height: BodyHeight | None = runtime_field()
    _velocity: BodyLinearVelocity | None = runtime_field()

    def __post_init__(self) -> None:
        if not 0.0 < self.scale < inf:
            raise ValueError("scale must be positive and finite")

    @property
    def bounds(self) -> RewardBounds:
        return weighted_bounds(self.weight, 1.0)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        if self._height is None or self._velocity is None:
            return frozenset()
        fields = self._height.physical_fields | self._velocity.physical_fields
        if self.relative_to_liftoff:
            fields |= {(self.sensor, name) for name in (
                "last_contact_pose_w", "last_contact_pose_valid", "loaded",
            )}
        return fields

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
        height = self._height(physical_state, mdp_state)
        if self.relative_to_liftoff:
            contact = physical_state[self.sensor]
            swing = contact["last_contact_pose_valid"] & ~contact["loaded"]
            height = height - contact["last_contact_pose_w"][..., 2]
            height = torch.where(swing, height, self.target_height)
        error = (height - self.target_height).square()
        speed = self._velocity(physical_state, mdp_state)[..., :2].norm(dim=-1)
        weighted = error * (self.speed_scale * speed).tanh()
        return self.weight * (-weighted.sum(dim=-1, keepdim=True) / self.scale).exp()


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
    def bounds(self) -> RewardBounds:
        return weighted_bounds(-self.weight)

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