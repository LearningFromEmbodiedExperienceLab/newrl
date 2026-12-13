"""Parkour courses with alternating openings and a traversable middle section."""

from dataclasses import dataclass
from math import atan2, hypot
from typing import ClassVar, override

import newton
import numpy as np

from newrl.core.terrain import Terrain, TerrainConfig
from newrl.terrains.core import TerrainMesh, add_terrain_box
from newrl.terrains.parkour import COURSES


@dataclass(frozen=True, kw_only=True)
class ParkourRoutesConfig(TerrainConfig):
    courses: ClassVar[tuple[str, ...]] = (*COURSES, "bridge", "overhang")
    levels: int = 8
    seed: int = 0
    mirrored: bool = False

    @override
    def build(self, builder: newton.ModelBuilder) -> Terrain:
        if self.levels < 2 or self.spawn_locations:
            raise ValueError("Routes need at least two levels and generate their own spawns")
        rng = np.random.default_rng(self.seed)
        # Keep the original three layouts stable when adding new courses.
        extra_rng = np.random.default_rng([self.seed, 1])
        mesh = TerrainMesh()
        anchors = []
        gates = []
        for level in range(self.levels):
            difficulty = level / (self.levels - 1)
            for i, course in enumerate(self.courses):
                x = 12.0 * (level - self.levels // 2)
                y = 4.0 * (i - 1)
                anchors.append((x, y, 0.0))
                side = (-1 if (level + i) % 2 else 1) * (-1 if self.mirrored else 1)

                def box(left, right, height=0.0, center=0.0, width=3.0, bottom=-0.85, yaw=0.0):
                    add_terrain_box(
                        builder, mesh, x + (left + right) / 2, y + side * center,
                        (right - left) / 2, width / 2, height, bottom,
                        f"route_{course}_{level}_{builder.shape_count}", yaw=side * yaw,
                    )

                # Barriers start at the lane edges. At high levels the two
                # openings do not overlap, so no straight line parallel to X works.
                gate_rng = rng if course in COURSES else extra_rng
                first = gate_rng.uniform(1.85, 2.15)
                last = gate_rng.uniform(6.25, 6.55)
                width = 0.65 + 1.15 * difficulty
                box(-1.5, 3.0)
                box(first, first + 0.25, 0.9, -1.5 + width / 2, width, bottom=0.0)
                box(last, last + 0.25, 0.9, 1.5 - width / 2, width, bottom=0.0)
                gates.append((first, last, side, width))

                left = 3.0
                if course == "stairs":
                    heights = np.cumsum(rng.uniform(0.8, 1.0, 3) * (0.03 + 0.14 * difficulty))
                    for height in (*heights, *heights[-2::-1]):
                        right = left + rng.uniform(0.34, 0.44)
                        box(left, right, height)
                        left = right
                elif course == "gaps":
                    # Offset the landing toward the first opening, keeping
                    # its center region wide enough for the change of direction.
                    gaps = rng.uniform(0.8, 1.0, 2) * (0.04 + 0.36 * difficulty)
                    left += gaps[0]
                    right = left + rng.uniform(1.0, 1.25)
                    box(left, right, rng.uniform(-0.05, 0.05) * difficulty,
                        0.35 * difficulty, 3.0 - 1.6 * difficulty)
                    left = right + gaps[1]
                elif course == "stones":
                    # Keep the middle stone of every row. Missing edge stones
                    # and small offsets vary the approach without isolating a row.
                    gap = 0.02 + 0.14 * difficulty
                    for row in range(4):
                        left += gap
                        right = left + rng.uniform(0.51, 0.57) - gap
                        offset = (1.5 - row) * 0.12 * difficulty
                        for lane in (-1, 0, 1):
                            if lane and rng.random() < 0.55 * difficulty:
                                continue
                            center = offset + lane * 0.84 + rng.uniform(-0.04, 0.04) * difficulty
                            box(left, right, rng.uniform(-0.06, 0.06) * difficulty, center, 0.78 - gap)
                        left = right
                    left += gap
                elif course == "bridge":
                    # Overlap the spans at the elbow and embed both ends in
                    # the banks so all three seams support the full deck width.
                    deck = 1.0 - 0.48 * difficulty
                    bend = 0.20 + difficulty * extra_rng.uniform(0.46, 0.56)
                    middle = extra_rng.uniform(4.15, 4.35)
                    end = 5.5
                    points = ((left, 0.0), (middle, bend), (end, 0.0))
                    for (x0, y0), (x1, y1) in zip(points, points[1:]):
                        dx, dy = x1 - x0, y1 - y0
                        center = (x0 + x1) / 2
                        half = hypot(dx, dy) / 2 + deck * abs(dy / dx) / 2 + 0.02
                        box(center - half, center + half, center=(y0 + y1) / 2,
                            width=deck, yaw=atan2(dy, dx))
                    left = end
                elif course == "overhang":
                    # The floor runs continuously under the full-width roof.
                    # Constant thickness makes clearance observable from above.
                    clearance = 0.50 - 0.13 * difficulty
                    start = extra_rng.uniform(3.25, 3.55)
                    box(start, start + 1.0 + 0.75 * difficulty,
                        clearance + 0.55, bottom=clearance)
                box(left, 9.5)
        return Terrain(tuple(anchors), meta={
            "courses": self.courses, "parkour_levels": self.levels, "finish": 8.0, "half_width": 1.5, "gates": tuple(gates),
        }, mesh=mesh.to_mesh())
