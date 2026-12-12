"""Procedural cabinet of stacked drawers with bar handles.

The cabinet is a fixed fixture robot without action channels:

    carcass (welded to the world) --slide_i--> drawer_i,  i = 0 (bottom) .. n-1

Cabinet frame: the origin is on the floor under the cabinet's center, +X
points out of the front, +Y runs along the width, and +Z is up. Each drawer
slides along +X from shut (0) to ``travel``. Its bar handle runs along Y in
front of the drawer face, standing off it on two posts.

Slides have viscous damping. Drawers do not lock; by default a
:class:`~newrl.mechanisms.Snap` pulls a nearly shut drawer closed and holds it
until pulled with about 20 N.
"""

from dataclasses import dataclass
from math import isfinite

import newton
import warp as wp

from newrl.mechanisms import Snap

from newrl.core.robots import ActuatorGroup, RobotConfig


def _pose(position: tuple[float, float, float], rotation: wp.quat | None = None) -> wp.transform:
    return wp.transform(position, wp.quat_identity() if rotation is None else rotation)


# Capsules extend along their local Z; this turns them along Y.
_ALONG_Y = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi / 2)


@dataclass(frozen=True, kw_only=True)
class DrawerAsset:
    """Cabinet and drawer geometry. Lengths in meters."""

    num_drawers: int = 2
    width: float = 0.5
    depth: float = 0.45
    height: float = 0.7
    wall: float = 0.018
    # Drawer walls and bottom.
    drawer_wall: float = 0.012
    # Clearance between a drawer and its compartment on every side.
    gap: float = 0.004
    # Fraction of the inner depth a drawer can slide out.
    travel_fraction: float = 0.8
    carcass_density: float = 600.0
    drawer_density: float = 500.0
    handle_length: float = 0.2
    handle_radius: float = 0.01
    # Gap between the drawer face and the inner side of the bar.
    handle_standoff: float = 0.035
    handle_density: float = 2700.0

    def __post_init__(self) -> None:
        values = (
            self.width, self.depth, self.height, self.wall, self.drawer_wall, self.gap,
            self.carcass_density, self.drawer_density, self.handle_length, self.handle_radius,
            self.handle_standoff, self.handle_density,
        )
        if not all(isfinite(x) and x > 0 for x in values):
            raise ValueError("Cabinet dimensions and densities must be finite and positive")
        if self.num_drawers < 1:
            raise ValueError("A cabinet needs at least one drawer")
        if not 0 < self.travel_fraction < 1:
            raise ValueError("travel_fraction must be in (0, 1)")
        if self.compartment_height <= 2 * (self.drawer_wall + self.gap):
            raise ValueError("The drawers do not fit in the cabinet height")
        if self.drawer_width <= 2 * self.drawer_wall or self.handle_length >= self.drawer_width:
            raise ValueError("The drawers or handles do not fit in the cabinet width")

    @property
    def compartment_height(self) -> float:
        """Opening height of each compartment between shelves."""
        return (self.height - (self.num_drawers + 1) * self.wall) / self.num_drawers

    @property
    def drawer_width(self) -> float:
        return self.width - 2 * (self.wall + self.gap)

    @property
    def drawer_depth(self) -> float:
        return self.depth - self.wall - self.gap

    @property
    def travel(self) -> float:
        """Slide limit in meters."""
        return self.travel_fraction * self.drawer_depth

    def build(self, builder: newton.ModelBuilder, xform: wp.transform) -> None:
        def material(density: float) -> newton.ModelBuilder.ShapeConfig:
            cfg = builder.default_shape_cfg.copy()
            cfg.density = density
            return cfg

        half_w, half_d, wall = self.width / 2, self.depth / 2, self.wall
        carcass_cfg = material(self.carcass_density)
        carcass = builder.add_link(xform=xform, label="carcass")

        def box(body, cfg, center, half):
            builder.add_shape_box(body, xform=_pose(center), hx=half[0], hy=half[1], hz=half[2], cfg=cfg)

        for y in (-half_w + wall / 2, half_w - wall / 2):
            box(carcass, carcass_cfg, (0, y, self.height / 2), (half_d, wall / 2, self.height / 2))
        box(carcass, carcass_cfg, (-half_d + wall / 2, 0, self.height / 2),
            (wall / 2, half_w - wall, self.height / 2))
        # Bottom, shelves between compartments, and top.
        pitch = self.compartment_height + wall
        for level in range(self.num_drawers + 1):
            box(carcass, carcass_cfg, (wall / 2, 0, wall / 2 + level * pitch),
                (half_d - wall / 2, half_w - wall, wall / 2))
        joints = [builder.add_joint_fixed(-1, carcass, parent_xform=xform, label="root")]

        drawer_cfg = material(self.drawer_density)
        handle_cfg = material(self.handle_density)
        t, depth, half_dw = self.drawer_wall, self.drawer_depth, self.drawer_width / 2
        tray_h = self.compartment_height - 2 * self.gap
        r, half_l = self.handle_radius, self.handle_length / 2
        bar_x = t + self.handle_standoff + r
        for index in range(self.num_drawers):
            drawer = builder.add_link(label=f"drawer_{index}")
            # Drawer frame: origin on the cabinet's front plane at the tray bottom.
            box(drawer, drawer_cfg, (-depth / 2, 0, t / 2), (depth / 2, half_dw, t / 2))
            for y in (-half_dw + t / 2, half_dw - t / 2):
                box(drawer, drawer_cfg, (-depth / 2, y, tray_h / 2), (depth / 2, t / 2, tray_h / 2))
            box(drawer, drawer_cfg, (-depth + t / 2, 0, tray_h / 2), (t / 2, half_dw, tray_h / 2))
            # An overlay face in front of the carcass, reaching halfway over the shelves.
            face_half_h = (self.compartment_height + wall - self.gap) / 2
            box(drawer, drawer_cfg, (t / 2, 0, tray_h / 2), (t / 2, half_w - wall / 2, face_half_h))
            builder.add_shape_capsule(drawer, xform=_pose((bar_x, 0, tray_h / 2), _ALONG_Y),
                                      radius=r, half_height=half_l, cfg=handle_cfg)
            for y in (-half_l + r, half_l - r):
                box(drawer, handle_cfg, ((t + bar_x) / 2, y, tray_h / 2), ((bar_x - t) / 2, r, r))
            bottom = wall + index * pitch + self.gap
            joints.append(builder.add_joint_prismatic(
                carcass, drawer, parent_xform=_pose((half_d, 0, bottom)), axis=newton.Axis.X,
                limit_lower=0.0, limit_upper=self.travel, label=f"slide_{index}",
            ))
        builder.add_articulation(joints)


def drawer(
    asset: DrawerAsset = DrawerAsset(),
    *,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    snap: Snap | None = Snap(joints=("slide_.*",), engage=0.01, force=20.0, damping=20.0),
) -> RobotConfig:
    """Two-drawer cabinet fixture. Call without arguments for the registered default."""
    return RobotConfig(
        asset=asset,
        position=position,
        joint_position={".*": 0.0},
        actuators=(
            ActuatorGroup(joint_names=("slide_.*",), stiffness=0.0, damping=5.0, armature=0.05),
        ),
        default_armature=0.01,
        contact_friction=0.6,
        mechanisms=() if snap is None else (snap,),
    )
