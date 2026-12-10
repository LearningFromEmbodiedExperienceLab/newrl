from dataclasses import dataclass

import newton
import warp as wp

from .config import _Procedural


def _pose(position: tuple[float, float, float]) -> wp.transform:
    return wp.transform(position, wp.quat_identity())


@dataclass(frozen=True)
class TableConfig(_Procedural):
    """Four-legged table with its origin on the floor and height at the top surface."""

    fixed: bool = True
    width: float = 0.9
    depth: float = 0.6
    height: float = 0.72

    def build(self) -> newton.ModelBuilder:
        builder, body, root = self._root()
        half_depth, half_width = self.depth / 2, self.width / 2
        thickness = 0.04
        leg_radius = 0.025
        leg_half_height = (self.height - thickness) / 2
        builder.add_shape_box(body, hx=half_depth, hy=half_width, hz=thickness / 2,
                              xform=_pose((0, 0, self.height - thickness / 2)))
        for x in (-1, 1):
            for y in (-1, 1):
                center = (x * (half_depth - leg_radius), y * (half_width - leg_radius), leg_half_height)
                builder.add_shape_box(body, hx=leg_radius, hy=leg_radius, hz=leg_half_height,
                                      xform=_pose(center))
        builder.add_articulation([root])
        return builder


@dataclass(frozen=True)
class ChairConfig(_Procedural):
    """Four-legged chair standing on the floor, backrest along -X.

    The seat is a flat plate ``thickness`` thick, and a horizontal rail of the
    same thickness caps the backrest, overhanging it by ``rail_overhang``
    behind. A level parallel gripper can pinch the seat's front and side edges
    or the rail's back edge. ``mass`` sets a uniform density over the shapes.
    """

    seat_height: float = 0.45
    width: float = 0.46
    depth: float = 0.44
    back_height: float = 0.40
    """Backrest height above the seat."""
    thickness: float = 0.04
    """Seat, backrest, rail and leg thickness."""
    rail_depth: float = 0.12
    """Rail depth along X."""
    rail_overhang: float = 0.08
    """How far the rail reaches behind the backrest's back face."""
    mass: float = 2.5
    contact_priority: int = 0
    """MuJoCo ``geom_priority`` of the chair's shapes. MuJoCo takes a pair's
    friction from the higher-priority geom and the larger value on a tie, so
    at 0 the terrain's friction applies whenever it exceeds ``friction``.
    Terrain is 0 and robots default to 1: at 1, ``friction`` sets the
    chair's sliding on the floor while the robot's friction still sets its grip."""

    def build(self) -> newton.ModelBuilder:
        b, body, root = self._root()
        newton.solvers.SolverMuJoCo.register_custom_attributes(b)
        x, y, h, t = self.depth / 2, self.width / 2, self.seat_height, self.thickness / 2
        boxes = [((x, y, t), (0, 0, h - t))]  # seat, its top at seat_height
        leg = (h - 2 * t) / 2
        boxes += [
            ((t, t, leg), (dx * (x - t), dy * (y - t), leg))
            for dx in (-1, 1) for dy in (-1, 1)
        ]
        boxes.append(((t, y, self.back_height / 2), (-x + t, 0, h + self.back_height / 2)))
        rail_back = -x - self.rail_overhang
        boxes.append((
            (self.rail_depth / 2, y, t),
            (rail_back + self.rail_depth / 2, 0, h + self.back_height - t),
        ))
        volume = sum(8 * hx * hy * hz for (hx, hy, hz), _ in boxes)
        b.default_shape_cfg.density = self.mass / volume
        priority = b.custom_attributes["mujoco:geom_priority"].values
        for (hx, hy, hz), center in boxes:
            priority[b.add_shape_box(body, hx=hx, hy=hy, hz=hz, xform=_pose(center))] = self.contact_priority
        b.add_articulation([root])
        return b
