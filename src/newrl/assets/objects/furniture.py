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
    seat_height: float = 0.45
    width: float = 0.46
    depth: float = 0.44

    def build(self) -> newton.ModelBuilder:
        b, body, root = self._root()
        x, y, h = self.depth / 2, self.width / 2, self.seat_height
        b.add_shape_box(body, hx=x, hy=y, hz=0.02, xform=_pose((0, 0, h)))
        for dx in (-1, 1):
            for dy in (-1, 1):
                b.add_shape_box(body, hx=0.02, hy=0.02, hz=h / 2,
                                xform=_pose((dx * (x - 0.02), dy * (y - 0.02), h / 2)))
        b.add_shape_box(body, hx=0.02, hy=y, hz=0.2, xform=_pose((-x, 0, h + 0.2)))
        b.add_articulation([root])
        return b
