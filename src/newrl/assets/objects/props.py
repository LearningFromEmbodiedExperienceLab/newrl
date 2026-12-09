"""Props from SUMO's Spot manipulation tasks, as primitive compounds.

Collision geometry and mass properties follow SUMO's MuJoCo models, so the
tasks built on them pose the same physical problem. Each prop has one rigid
body; its origin sits where SUMO's does.
"""

from dataclasses import dataclass
from math import cos, pi, sin, tan

import newton
import warp as wp

from .config import _Procedural


def _at(position: tuple[float, float, float], rotation: wp.quat | None = None) -> wp.transform:
    return wp.transform(position, wp.quat_identity() if rotation is None else rotation)


@dataclass(frozen=True)
class TrafficConeConfig(_Procedural):
    """A 28 in PVC traffic cone, 3.36 kg, its axis along body Z.

    A square base plate with four feet and four stacked cylinders tapering to
    the tip at 0.70 m. The plate and feet grip at friction 1.5, the PVC body
    at 0.5, as in SUMO's model.
    """

    base_friction: float = 1.5
    body_friction: float = 0.5

    def build(self) -> newton.ModelBuilder:
        # SUMO's measured mass properties: the cone is a hollow shell, so its
        # center of mass sits higher than solid stacked cylinders would put it.
        b, body, root = self._root(inertial=(3.36, (0.0, 0.0, 0.24), (0.25, 0.25, 0.09)))
        base = b.default_shape_cfg.copy()
        base.mu = self.base_friction
        shell = b.default_shape_cfg.copy()
        shell.mu = self.body_friction
        b.add_shape_box(body, hx=0.18415, hy=0.18415, hz=0.01, xform=_at((0, 0, 0.033)), cfg=base)
        for x, y in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
            b.add_shape_box(
                body, hx=0.03, hy=0.03, hz=0.01, xform=_at((0.15 * x, 0.15 * y, 0.008)), cfg=base,
            )
        for radius, half_height, z in (
            (0.13335, 0.0889, 0.1139),
            (0.10, 0.0889, 0.2917),
            (0.07, 0.0889, 0.4695),
            (0.025, 0.0489, 0.6473),
        ):
            b.add_shape_cylinder(
                body, radius=radius, half_height=half_height, xform=_at((0, 0, z)), cfg=shell,
            )
        b.add_articulation([root])
        return b


@dataclass(frozen=True)
class TireConfig(_Procedural):
    """A 15.3 kg car tire, its axle along body Y, its origin at its center.

    SUMO collides a 50-piece convex decomposition of the tire mesh; this is a
    ring of ``segments`` boxes with the same outer radius and width, and an
    open center a gripper can reach into. Friction 1.15 as in SUMO.
    """

    friction: float = 1.15
    outer_radius: float = 0.33
    inner_radius: float = 0.20
    half_width: float = 0.17
    segments: int = 16

    def __post_init__(self) -> None:
        if not 0 < self.inner_radius < self.outer_radius or self.half_width <= 0:
            raise ValueError("TireConfig needs 0 < inner_radius < outer_radius and a positive width")
        if self.segments < 6:
            raise ValueError("TireConfig needs at least 6 segments")

    def build(self) -> newton.ModelBuilder:
        # SUMO's measured mass properties: a solid ring's inertia about the axle.
        b, body, root = self._root(inertial=(15.3, (0.0, 0.0, 0.0), (0.57, 0.96, 0.57)))
        mean = (self.outer_radius + self.inner_radius) / 2
        radial = (self.outer_radius - self.inner_radius) / 2
        tangential = mean * tan(pi / self.segments)
        for index in range(self.segments):
            angle = 2 * pi * index / self.segments
            # Each box's local X points out from the axle, in the body XZ plane.
            spin = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -angle)
            b.add_shape_box(
                body, hx=radial, hy=self.half_width, hz=tangential,
                xform=_at((mean * cos(angle), 0.0, mean * sin(angle)), spin),
            )
        b.add_articulation([root])
        return b
