"""Procedural hinged door with a lever handle and a latch.

The door is a fixed fixture robot without action channels:

    frame (welded to the world) --hinge--> panel --handle--> handle

Door frame: the origin is on the floor under the opening's center, +Z is up,
+X runs along the width, and +Y points through the door. The hinge sits on
the panel's -X edge and turns about +Z; positive angles swing the panel toward
+Y, so a robot on the +Y side pulls the door open. The lever turns about +Y at
its latch-side end. Its free end points toward the hinge, so pressing it down
gives a negative handle angle. Lever bars on both faces share that joint.

The handle's drive is a return spring toward horizontal. The hinge has only
viscous damping. A :class:`~newrl.mechanisms.Latch` holds the hinge shut until
the handle turns past ``release``, and engages again once the door is shut
with the handle back at rest.
"""

from dataclasses import dataclass
from math import isfinite

import newton
import warp as wp

from newrl.mechanisms import Latch

from newrl.core.robots import ActuatorGroup, RobotConfig


def _pose(position: tuple[float, float, float], rotation: wp.quat | None = None) -> wp.transform:
    return wp.transform(position, wp.quat_identity() if rotation is None else rotation)


# Capsules extend along their local Z; this turns them along X.
_ALONG_X = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), wp.pi / 2)


@dataclass(frozen=True, kw_only=True)
class DoorAsset:
    """Door geometry and inertial properties. Lengths in meters, angles in radians."""

    width: float = 0.9
    height: float = 2.0
    thickness: float = 0.04
    frame_thickness: float = 0.08
    # Gap under the panel, so the floor never drags on it.
    floor_clearance: float = 0.02
    panel_density: float = 300.0
    hinge_range: tuple[float, float] = (0.0, 1.8)
    # Lever bar center (x, z) in the door frame while the door is shut.
    handle_position: tuple[float, float] = (0.33, 1.0)
    handle_length: float = 0.14
    handle_radius: float = 0.011
    # Gap between each panel face and the inner side of its lever bar.
    handle_standoff: float = 0.045
    handle_density: float = 2700.0
    handle_range: tuple[float, float] = (-1.0, 0.1)

    def __post_init__(self) -> None:
        lengths = (
            self.width, self.height, self.thickness, self.frame_thickness,
            self.handle_length, self.handle_radius, self.panel_density, self.handle_density,
        )
        if not all(isfinite(x) and x > 0 for x in lengths):
            raise ValueError("Door dimensions and densities must be finite and positive")
        if not 0 <= self.floor_clearance < self.height / 2 or self.handle_standoff < 0:
            raise ValueError("floor_clearance and handle_standoff must be nonnegative and small")
        x, z = self.handle_position
        if not (-self.width / 2 < x - self.handle_length / 2 and x + self.handle_length / 2 < self.width / 2):
            raise ValueError("The lever must fit within the panel width")
        if not self.floor_clearance < z < self.height:
            raise ValueError("The lever height must be within the panel")
        for name in ("hinge_range", "handle_range"):
            lower, upper = getattr(self, name)
            if not lower <= 0 <= upper or lower == upper:
                raise ValueError(f"{name} must contain the shut position 0")

    def build(self, builder: newton.ModelBuilder, xform: wp.transform) -> None:
        nominal = builder.default_shape_cfg
        half_w, half_t, half_h = self.width / 2, self.thickness / 2, self.height / 2
        half_ft = self.frame_thickness / 2
        # Jambs and lintel stand 1 cm proud of each panel face.
        frame_half_t = half_t + 0.01

        frame = builder.add_link(xform=xform, label="frame")
        for x in (-half_w - half_ft, half_w + half_ft):
            builder.add_shape_box(frame, xform=_pose((x, 0, half_h)),
                                  hx=half_ft, hy=frame_half_t, hz=half_h)
        builder.add_shape_box(frame, xform=_pose((0, 0, self.height + half_ft)),
                              hx=half_w + self.frame_thickness, hy=frame_half_t, hz=half_ft)
        root = builder.add_joint_fixed(-1, frame, parent_xform=xform, label="root")

        panel_cfg = nominal.copy()
        panel_cfg.density = self.panel_density
        panel = builder.add_link(label="panel")
        panel_half_h = (self.height - self.floor_clearance) / 2
        builder.add_shape_box(panel, xform=_pose((half_w, 0, self.floor_clearance + panel_half_h)),
                              hx=half_w, hy=half_t, hz=panel_half_h, cfg=panel_cfg)
        hinge = builder.add_joint_revolute(
            frame, panel, parent_xform=_pose((-half_w, 0, 0)), axis=newton.Axis.Z,
            limit_lower=self.hinge_range[0], limit_upper=self.hinge_range[1], label="hinge",
        )

        handle_cfg = nominal.copy()
        handle_cfg.density = self.handle_density
        handle = builder.add_link(label="handle")
        x, z = self.handle_position
        half_l, radius = self.handle_length / 2, self.handle_radius
        bar_y = half_t + self.handle_standoff + radius
        for side in (-1.0, 1.0):
            builder.add_shape_capsule(handle, xform=_pose((-half_l, side * bar_y, 0), _ALONG_X),
                                      radius=radius, half_height=half_l, cfg=handle_cfg)
        # Spindle through the panel, joining both bars at the pivot.
        builder.add_shape_box(handle, hx=radius, hy=bar_y, hz=radius, cfg=handle_cfg)
        pivot = (x + half_l + half_w, 0, z)
        lever = builder.add_joint_revolute(
            panel, handle, parent_xform=_pose(pivot), axis=newton.Axis.Y,
            limit_lower=self.handle_range[0], limit_upper=self.handle_range[1], label="handle",
        )
        builder.add_articulation([root, hinge, lever])


def door(
    asset: DoorAsset = DoorAsset(),
    *,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    latch: Latch | None = Latch(held=("hinge",), trigger="handle", release=0.5),
) -> RobotConfig:
    """Door fixture. Call without arguments for the registered default."""
    return RobotConfig(
        asset=asset,
        position=position,
        joint_position={".*": 0.0},
        actuators=(
            ActuatorGroup(joint_names=("hinge",), stiffness=0.0, damping=2.0, armature=0.1),
            ActuatorGroup(joint_names=("handle",), stiffness=5.0, damping=0.2, armature=0.002),
        ),
        default_armature=0.01,
        contact_friction=0.6,
        mechanisms=() if latch is None else (latch,),
    )
