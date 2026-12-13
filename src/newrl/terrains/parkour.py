"""Straight parkour courses. Each row holds one difficulty of every course."""

from dataclasses import dataclass
from typing import ClassVar, override

import newton
import numpy as np

from newrl.core.terrain import Terrain, TerrainConfig
from newrl.terrains.core import TerrainMesh, add_terrain_box

COURSES = ("stairs", "gaps", "stones")
FINISH = 5.0
HALF_WIDTH = 1.0


@dataclass(frozen=True, kw_only=True)
class ParkourTerrainConfig(TerrainConfig):
    courses: ClassVar[tuple[str, ...]] = COURSES
    length: float = FINISH
    width: float = 2 * HALF_WIDTH
    levels: int = 8
    seed: int = 0
    max_riser: float = 0.20
    max_gap: float = 0.50
    max_stone_gap: float = 0.22

    @override
    def build(self, builder: newton.ModelBuilder) -> Terrain:
        if self.levels < 2 or self.spawn_locations:
            raise ValueError("Parkour needs at least two levels and generates its own spawns")
        if not (0.03 <= self.max_riser <= 0.3 and 0.04 <= self.max_gap <= 0.9
                and 0.02 <= self.max_stone_gap <= 0.4):
            raise ValueError("Invalid parkour obstacle dimensions")
        if self.length < 5 or self.width < 2:
            raise ValueError("Parkour courses require at least 5 m length and 2 m width")
        rng = np.random.default_rng(self.seed)
        mesh = TerrainMesh()
        anchors = []
        for level in range(self.levels):
            d = level / (self.levels - 1)
            for i, course in enumerate(self.courses):
                x = (self.length + 4.0) * (level - self.levels // 2)
                y = (self.width + 1.0) * (i - 1)
                anchors.append((x, y, 0.0))

                def box(left, right, height=0.0, center=0.0, width=self.width):
                    add_terrain_box(
                        builder, mesh, x + (left + right) / 2, y + center,
                        (right - left) / 2, width / 2, height, -0.85,
                        f"{course}_{level}_{builder.shape_count}",
                    )

                start = rng.uniform(1.25, 1.55)
                box(-1.5, start)
                if course == "stairs":
                    rise = 0.03 + d * (self.max_riser - 0.03)
                    tread = rng.uniform(0.34, 0.40)
                    for j, step in enumerate((1, 2, 3, 4, 3, 2, 1)):
                        box(start + j * tread, start + (j + 1) * tread, step * rise)
                    end = start + 7 * tread
                elif course == "gaps":
                    gap = 0.04 + d * (self.max_gap - 0.04)
                    landing = rng.uniform(1.15, 1.50)
                    box(start + gap, start + gap + landing)
                    end = start + 2 * gap + landing
                else:
                    gap = 0.02 + d * (self.max_stone_gap - 0.02)
                    pitch = rng.uniform(0.58, 0.64)
                    for j in range(4):
                        left = start + j * pitch + gap
                        for k in (-1, 0, 1):
                            box(left, start + (j + 1) * pitch, rng.uniform(-0.07, 0.07) * d,
                                k * 0.66 + rng.uniform(-0.08, 0.08) * d, 0.66 - gap)
                    end = start + 4 * pitch + gap
                box(end, self.length + 1.5)
        return Terrain(tuple(anchors), meta={
            "courses": self.courses, "parkour_levels": self.levels, "finish": self.length, "half_width": self.width / 2,
        }, mesh=mesh.to_mesh())
