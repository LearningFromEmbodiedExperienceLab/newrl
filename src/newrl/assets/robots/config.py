"""Newton robot configuration and actuator binding."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import newton
import warp as wp

from newrl.utils.string import resolve_scene_names


ValueSpec = float | dict[str, float]
FrictionValue = float | tuple[float, ...]
_DEFAULT_CONTACT_FRICTION = 0.75
_DEFAULT_CONTACT_CONDIM = 3
_DEFAULT_CONTACT_PRIORITY = 1
_CONDIM_TO_FRICTION_MODE = {
    1: newton.ShapeFrictionMode.NONE,
    3: newton.ShapeFrictionMode.SLIDING,
    4: newton.ShapeFrictionMode.SLIDING_TORSIONAL,
    6: newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING,
}

_FOOT_CONTACT_FRICTION = (1.0, 5e-3, 5e-4)
_FOOT_CONTACT_PRIORITY = 2


def legged_foot_contact(
    foot_bodies: str, *, body_condim: int = 1,
) -> dict[str, int | dict[str, int | FrictionValue]]:
    """mjlab-style foot contact: condim 6 on feet; ``body_condim`` on other bodies (default 1)."""
    return {
        "contact_condim": {foot_bodies: 6, ".*": body_condim},
        "contact_friction": {foot_bodies: _FOOT_CONTACT_FRICTION},
        "contact_priority": {foot_bodies: _FOOT_CONTACT_PRIORITY},
    }


@dataclass(frozen=True, kw_only=True)
class ActuatorGroup:
    """Gains for the joints selected by ``joint_names``.

    Patterns full-match a joint label or its final path component.
    """

    joint_names: tuple[str, ...]
    stiffness: float
    damping: float
    armature: float
    effort_limit: float | None = None
    velocity_limit: float | None = None
    friction: float | None = None
    viscous_damping: float | None = None
    """Passive velocity damping; None preserves the imported asset value.

    ``damping`` above is the active PD derivative gain.
    """

    def __post_init__(self) -> None:
        if self.viscous_damping is not None and (
            not math.isfinite(self.viscous_damping) or self.viscous_damping < 0
        ):
            raise ValueError("viscous_damping must be finite and non-negative")


@dataclass(frozen=True)
class RoundedWheel:
    """Disk swept by a sphere of radius half_width, spinning around body Y.

    The support distance along a unit direction n is half_width plus
    (radius - half_width) times the length of n projected into the disk.
    Replace the body's collision shape in place to preserve material, sensor
    IDs, visual shapes and imported rigid-body inertia.
    """

    bodies: tuple[str, ...]
    radius: float
    half_width: float
    center_y: float = 0.0

    def apply(self, builder: newton.ModelBuilder, *, mesh_segments: int | None) -> None:
        if not 0 < self.half_width < self.radius:
            raise ValueError("wheel dimensions require 0 < half_width < radius")
        core = self.radius - self.half_width
        mesh = None
        if mesh_segments is not None:
            mesh = newton.Mesh.create_cylinder(
                core, self.half_width, barrel_radius=self.half_width, up_axis=newton.Axis.Z,
                segments=mesh_segments, compute_normals=False, compute_uvs=False, compute_inertia=False,
            )
            mesh.maxhullvert = len(mesh.vertices)
        for body in resolve_scene_names(self.bodies, builder.body_label):
            (shape,) = [
                i for i in builder.body_shapes[body]
                if builder.shape_flags[i] & newton.ShapeFlags.COLLIDE_SHAPES
            ]
            builder.shape_type[shape] = newton.GeoType.CYLINDER if mesh is None else newton.GeoType.CONVEX_MESH
            builder.shape_source[shape] = mesh
            builder.shape_scale[shape] = (
                (core, self.half_width, self.half_width) if mesh is None else (1.0, 1.0, 1.0)
            )
            builder.shape_transform[shape] = wp.transform(
                wp.vec3(0.0, self.center_y, 0.0),
                wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.pi / 2),
            )
            builder.shape_collision_radius[shape] = self.radius


@dataclass(frozen=True)
class RobotConfig:
    asset: Path
    position: tuple[float, float, float]
    joint_position: tuple[float, ...] | dict[str, float]
    stiffness: tuple[float, ...] | dict[str, float] | None = None
    damping: tuple[float, ...] | dict[str, float] | None = None
    armature: tuple[float, ...] | dict[str, float] | None = None
    actuators: tuple[ActuatorGroup, ...] = ()
    default_armature: float = 0.1
    joint_limit_stiffness: float = 1.0e3
    joint_limit_damping: float = 1.0e1
    contact_stiffness: float = 5.0e4
    contact_damping: float = 5.0e2
    contact_friction_stiffness: float = 1.0e3
    contact_friction: FrictionValue | dict[str, FrictionValue] = _DEFAULT_CONTACT_FRICTION
    """Sliding, optional torsional, and optional rolling friction per body.

    Accepts a float, a 1-/2-/3-tuple ``(sliding[, torsional[, rolling]])``, or a
    body-pattern dict evaluated in order (unmatched bodies keep the default).
    """
    contact_condim: int | dict[str, int] = _DEFAULT_CONTACT_CONDIM
    """MuJoCo contact dimension (1, 3, 4, or 6) per body, or a body-pattern dict."""
    contact_priority: int | dict[str, int] = _DEFAULT_CONTACT_PRIORITY
    """MuJoCo geom priority per body (defaults to 1, above terrain's 0)."""
    joint_mirror: dict[str, tuple[str, int]] = field(default_factory=dict)
    body_mirror: dict[str, tuple[str, int]] = field(default_factory=dict)
    wheels: tuple[RoundedWheel, ...] = ()
    self_collision_groups: tuple[tuple[str, ...], ...] = ()
    """Body-name patterns whose matched bodies may collide with one another."""

    def __post_init__(self) -> None:
        if self.actuators and any(
            value is not None for value in (self.stiffness, self.damping, self.armature)
        ):
            raise ValueError("Pass either actuators or per-joint gain sequences, not both")
        if not self.actuators and any(
            value is None for value in (self.stiffness, self.damping, self.armature)
        ):
            raise ValueError("Actuator gains require actuators or explicit sequences")
        _validate_body_spec(self.contact_condim, _parse_condim)
        _validate_body_spec(self.contact_friction, _parse_friction)
        _validate_body_spec(self.contact_priority, _parse_priority)

    def build(self, *, wheel_mesh_segments: int | None = None) -> newton.ModelBuilder:
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.default_joint_cfg = newton.ModelBuilder.JointDofConfig(
            armature=self.default_armature,
            limit_ke=self.joint_limit_stiffness,
            limit_kd=self.joint_limit_damping,
        )
        builder.default_shape_cfg.ke = self.contact_stiffness
        builder.default_shape_cfg.kd = self.contact_damping
        builder.default_shape_cfg.kf = self.contact_friction_stiffness
        builder.default_shape_cfg.mu = _DEFAULT_CONTACT_FRICTION
        if not self.asset.is_file():
            raise FileNotFoundError(f"Missing robot asset {self.asset}")
        builder.add_usd(
            str(self.asset),
            xform=wp.transform(wp.vec3(*self.position), wp.quat_identity()),
            joint_ordering="dfs",
            collapse_fixed_joints=False,
            enable_self_collisions=False,
        )
        friction_modes = _resolve_body_values(
            self.contact_condim, builder.body_label, _DEFAULT_CONTACT_CONDIM, _parse_condim, "contact_condim",
        )
        frictions = _resolve_body_values(
            self.contact_friction, builder.body_label, _DEFAULT_CONTACT_FRICTION, _parse_friction, "contact_friction",
        )
        priorities = _resolve_body_values(
            self.contact_priority, builder.body_label, _DEFAULT_CONTACT_PRIORITY, _parse_priority, "contact_priority",
        )
        priority_values = builder.custom_attributes["mujoco:geom_priority"].values
        for body, (mode, friction, priority) in enumerate(
            zip(friction_modes, frictions, priorities, strict=True)
        ):
            for shape in builder.body_shapes[body]:
                if not builder.shape_flags[shape] & newton.ShapeFlags.COLLIDE_SHAPES:
                    continue
                builder.shape_material_friction_mode[shape] = int(mode)
                builder.shape_material_mu[shape] = friction[0]
                if len(friction) >= 2:
                    builder.shape_material_mu_torsional[shape] = friction[1]
                if len(friction) == 3:
                    builder.shape_material_mu_rolling[shape] = friction[2]
                priority_values[shape] = priority
        if self.self_collision_groups:
            allowed = set()
            for patterns in self.self_collision_groups:
                bodies = resolve_scene_names(patterns, builder.body_label)
                if len(bodies) < 2:
                    raise ValueError("A self-collision group must match at least two bodies")
                for first, second in combinations(bodies, 2):
                    for shape_a in builder.body_shapes[first]:
                        if not builder.shape_flags[shape_a] & newton.ShapeFlags.COLLIDE_SHAPES:
                            continue
                        for shape_b in builder.body_shapes[second]:
                            if builder.shape_flags[shape_b] & newton.ShapeFlags.COLLIDE_SHAPES:
                                allowed.add((min(shape_a, shape_b), max(shape_a, shape_b)))
            filtered = {
                tuple(sorted(pair)) for pair in builder.shape_collision_filter_pairs
            }
            # Explicit groups define the complete set of enabled body pairs,
            # even if the USD articulation authored self-collision settings.
            for first, second in combinations(range(builder.body_count), 2):
                for shape_a in builder.body_shapes[first]:
                    if not builder.shape_flags[shape_a] & newton.ShapeFlags.COLLIDE_SHAPES:
                        continue
                    for shape_b in builder.body_shapes[second]:
                        if builder.shape_flags[shape_b] & newton.ShapeFlags.COLLIDE_SHAPES:
                            pair = (min(shape_a, shape_b), max(shape_a, shape_b))
                            if pair not in allowed:
                                filtered.add(pair)
            builder.shape_collision_filter_pairs = sorted(filtered - allowed)
        for wheel in self.wheels:
            wheel.apply(builder, mesh_segments=wheel_mesh_segments)
        joints = scalar_joints(builder)
        labels = [builder.joint_label[joint] for joint in joints]
        position = _resolve_values(self.joint_position, labels, "joint_position")
        stiffness, damping, armature, effort, velocity, friction, viscous = self._gains(labels)
        values = zip(
            joints, position, stiffness, damping, armature, effort, velocity, friction, viscous,
            strict=True,
        )
        for joint, pos, ke, kd, arm, limit, speed, joint_friction, passive_damping in values:
            q = builder.joint_q_start[joint]
            dof = builder.joint_qd_start[joint]
            builder.joint_q[q] = pos
            builder.joint_target_ke[dof] = ke
            builder.joint_target_kd[dof] = kd
            builder.joint_armature[dof] = arm
            # The task selects the mode for driven channels. Joints outside
            # the action layout hold their nominal position or zero velocity.
            mode = newton.JointTargetMode.POSITION if ke > 0 else (
                newton.JointTargetMode.VELOCITY if kd > 0 else newton.JointTargetMode.NONE
            )
            builder.joint_target_mode[dof] = int(mode)
            if limit is not None:
                builder.joint_effort_limit[dof] = limit
            if speed is not None:
                builder.joint_velocity_limit[dof] = speed
            if joint_friction is not None:
                builder.joint_friction[dof] = joint_friction
            if passive_damping is not None:
                builder.joint_damping[dof] = passive_damping
        return builder

    def _gains(self, labels: Sequence[str]) -> tuple[list[float | None], ...]:
        if not self.actuators:
            return (
                _resolve_values(self.stiffness, labels, "stiffness"),
                _resolve_values(self.damping, labels, "damping"),
                _resolve_values(self.armature, labels, "armature"),
                [None] * len(labels),
                [None] * len(labels),
                [None] * len(labels),
                [None] * len(labels),
            )
        stiffness = [None] * len(labels)
        damping = [None] * len(labels)
        armature = [None] * len(labels)
        effort = [None] * len(labels)
        velocity = [None] * len(labels)
        friction = [None] * len(labels)
        viscous = [None] * len(labels)
        claimed = [None] * len(labels)
        for group in self.actuators:
            for index in resolve_scene_names(group.joint_names, labels):
                if claimed[index] is not None:
                    raise ValueError(
                        f"Joint {labels[index]!r} matches both {claimed[index]!r} and {group.joint_names!r}"
                    )
                claimed[index] = group.joint_names
                stiffness[index] = group.stiffness
                damping[index] = group.damping
                armature[index] = group.armature
                effort[index] = group.effort_limit
                velocity[index] = group.velocity_limit
                friction[index] = group.friction
                viscous[index] = group.viscous_damping
        missing = [label for label, owner in zip(labels, claimed) if owner is None]
        if missing:
            raise ValueError(f"Actuator groups do not cover {missing}")
        return stiffness, damping, armature, effort, velocity, friction, viscous


def _parse_condim(value: int) -> newton.ShapeFrictionMode:
    if type(value) is not int or value not in _CONDIM_TO_FRICTION_MODE:
        raise ValueError(f"contact_condim must be 1, 3, 4, or 6 (got {value!r})")
    return _CONDIM_TO_FRICTION_MODE[value]


def _parse_priority(value: int) -> int:
    if type(value) is not int:
        raise ValueError(f"contact_priority must be an integer (got {value!r})")
    return value


def _parse_friction(value: FrictionValue) -> tuple[float, ...]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        values = (float(value),)
    elif (
        isinstance(value, tuple)
        and 1 <= len(value) <= 3
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
    ):
        values = tuple(float(v) for v in value)
    else:
        raise ValueError(
            "contact_friction must be a number or a 1-, 2-, or 3-tuple "
            f"(sliding[, torsional[, rolling]]), got {value!r}"
        )
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError(f"contact_friction values must be finite and non-negative (got {value!r})")
    return values


def _validate_body_spec(spec, parse) -> None:
    if isinstance(spec, dict):
        for value in spec.values():
            parse(value)
    else:
        parse(spec)


def _resolve_body_values(spec, labels: Sequence[str], default, parse, name: str) -> list:
    if not isinstance(spec, dict):
        return [parse(spec)] * len(labels)
    assigned = [parse(default)] * len(labels)
    claimed = [False] * len(labels)
    for pattern, value in spec.items():
        parsed = parse(value)
        applied = False
        for index in resolve_scene_names(pattern, labels):
            if not claimed[index]:
                claimed[index] = True
                assigned[index] = parsed
                applied = True
        if not applied:
            raise ValueError(f"{name} pattern {pattern!r} was shadowed by earlier patterns")
    return assigned


def _resolve_values(spec: ValueSpec, labels: Sequence[str], name: str) -> list[float]:
    if isinstance(spec, (int, float)):
        return [float(spec)] * len(labels)
    if isinstance(spec, tuple):
        if len(spec) != len(labels):
            raise ValueError(f"Expected {len(labels)} {name} values, got {len(spec)}")
        return [float(value) for value in spec]
    assigned = [None] * len(labels)
    claimed = [None] * len(labels)
    for pattern, value in spec.items():
        for index in resolve_scene_names(pattern, labels):
            if claimed[index] is not None:
                raise ValueError(
                    f"{name} pattern {pattern!r} overlaps {claimed[index]!r} on {labels[index]!r}"
                )
            claimed[index] = pattern
            assigned[index] = float(value)
    missing = [label for label, value in zip(labels, assigned) if value is None]
    if missing:
        raise ValueError(f"{name} patterns do not cover {missing}")
    return assigned


def scalar_joints(builder: newton.ModelBuilder) -> list[int]:
    return [
        j
        for j, kind in enumerate(builder.joint_type)
        if kind in (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC)
    ]
