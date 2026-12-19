"""Parkour courses with alternating openings and a traversable middle section."""

from dataclasses import dataclass
from math import atan2, cos, hypot, pi, sin
from typing import ClassVar, override

import newton
import numpy as np

from newrl.core.terrain import Terrain, TerrainConfig
from newrl.terrains.core import TerrainMesh, add_terrain_box
from newrl.terrains.parkour import COURSES


@dataclass(frozen=True, kw_only=True)
class ParkourRoutesConfig(TerrainConfig):
    courses: ClassVar[tuple[str, ...]] = (*COURSES, "bridge", "overhang", "platform_gap", "corridor", "precision_stones")
    levels: int = 8
    seed: int = 0
    mirrored: bool = False
    single_route: bool = False
    roof_thickness: tuple[float, float] = (0.55, 0.55)

    @override
    def build(self, builder: newton.ModelBuilder) -> Terrain:
        if self.levels < 2 or self.spawn_locations:
            raise ValueError("Routes need at least two levels and generate their own spawns")
        low, high = self.roof_thickness
        if not 0 < low <= high <= 0.85:
            raise ValueError("Invalid roof thickness range")
        roof_rng = np.random.default_rng([self.seed, 2])
        groups = {name: [] for name in ("ground", "wall", "ceiling")}
        mesh = TerrainMesh()
        anchors = []
        gates = []
        footholds = []
        for level in range(self.levels):
            difficulty = level / (self.levels - 1)
            for i, course in enumerate(self.courses):
                rng = np.random.default_rng([self.seed, level, i])
                x = 17.0 * (level - self.levels // 2)
                y = 4.0 * (i - 1)
                anchors.append((x, y, 0.0))
                side = (-1 if (level + i) % 2 else 1) * (-1 if self.mirrored else 1)

                def box(left, right, height=0.0, center=0.0, width=3.0, bottom=-0.85, yaw=0.0, group="ground"):
                    groups[group].append(builder.shape_count)
                    add_terrain_box(
                        builder, mesh, x + (left + right) / 2, y + side * center,
                        (right - left) / 2, width / 2, height, bottom,
                        f"route_{course}_{level}_{builder.shape_count}", yaw=side * yaw,
                    )

                # Barriers start at the lane edges. At high levels the two
                # openings do not overlap, so no straight line parallel to X works.
                first = rng.uniform(1.85, 2.15)
                last = rng.uniform(10.25, 10.55)
                width = 0.65 + 1.15 * difficulty
                start, end = 3.0, 9.5
                box(-1.5, start)
                box(first, first + 0.25, 0.9, -1.5 + width / 2, width, bottom=0.0, group="wall")
                box(last, last + 0.25, 0.9, 1.5 - width / 2, width, bottom=0.0, group="wall")
                gates.append((first, last, side, width))

                length = end - start
                if course == "stairs":
                    heights = np.cumsum(rng.uniform(0.8, 1.0, 8) * (0.03 + 0.14 * difficulty))
                    treads = np.r_[heights, heights[-2::-1]]
                    widths = rng.uniform(0.36, 0.48, len(treads))
                    edges = start + length * np.cumsum(widths) / widths.sum()
                    left = start
                    for right, height in zip(edges, treads, strict=True):
                        box(left, right, height)
                        left = right
                elif course == "gaps":
                    gaps = rng.uniform(0.8, 1.0, 5) * (0.04 + 0.36 * difficulty)
                    deck = (length - gaps.sum()) / 4
                    left = start
                    for j, gap in enumerate(gaps[:-1]):
                        left += gap
                        box(left, left + deck, rng.uniform(-0.05, 0.05) * difficulty,
                            (-1)**j * 0.35 * difficulty, 3.0 - 1.6 * difficulty)
                        left += deck
                elif course == "stones":
                    # Always retain a middle foothold, even when an edge stone is missing.
                    gap = 0.02 + 0.14 * difficulty
                    pitch = (length - gap) / 12
                    for row in range(12):
                        left = start + row * pitch + gap
                        offset = (5.5 - row) * 0.04 * difficulty
                        for lane in (-1, 0, 1):
                            if lane and rng.random() < 0.55 * difficulty:
                                continue
                            center = offset + lane * 0.84 + rng.uniform(-0.04, 0.04) * difficulty
                            box(left, left + pitch - gap, rng.uniform(-0.06, 0.06) * difficulty,
                                center, 0.78 - gap)
                elif course == "bridge":
                    deck = 1.0 - 0.48 * difficulty
                    bend = 0.20 + difficulty * rng.uniform(0.46, 0.56)
                    rise = difficulty * rng.uniform(0.32, 0.50)
                    # Place the *top face* on the path. Pitch rotates the box about
                    # its center, so offset the center along the downward normal.
                    points = ((start, 0.5 * bend, 0.), (start + 1.9, bend, rise),
                              (end - 1.9, -bend, rise), (end, -0.5 * bend, 0.))
                    for (x0, y0, z0), (x1, y1, z1) in zip(points, points[1:]):
                        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
                        run = hypot(dx, dy)
                        yaw, pitch = atan2(dy, dx), -atan2(dz, run)
                        # Extend each end across the joint to cover the outer corner.
                        half = hypot(run, dz) / 2 + (deck * abs(dy / dx) / 2 + 0.03) / cos(pitch)
                        hz = 0.08
                        cx = (x0 + x1) / 2 - hz * sin(pitch) * cos(yaw)
                        cy = (y0 + y1) / 2 - hz * sin(pitch) * sin(yaw)
                        cz = (z0 + z1) / 2 - hz * cos(pitch)
                        groups["ground"].append(builder.shape_count)
                        add_terrain_box(builder, mesh, x + cx, y + side * cy, half, deck / 2,
                                        cz + hz, cz - hz, f"route_bridge_{level}_{builder.shape_count}",
                                        yaw=side * yaw, tilt_y=pitch)
                elif course == "overhang":
                    box(start, end)
                    clearance = 0.50 - 0.13 * difficulty
                    inset = rng.uniform(0.3, 0.5)
                    box(start + inset, end - inset, clearance + roof_rng.uniform(low, high),
                        bottom=clearance, group="ceiling")
                elif course == "platform_gap":
                    # Both banks are raised, with no floor or side ledge across the void.
                    height = 0.06 + 0.24 * difficulty
                    gap = 0.10 + 0.55 * difficulty
                    lip = rng.uniform(5.6, 6.2)
                    box(start, lip, height)
                    box(lip + gap, end, height)
                elif course == "corridor":
                    # Three angled passages. The only floor lies between the walls.
                    bend = 0.22 + rng.uniform(0.38, 0.44) * difficulty
                    clear = 1.45 - 0.55 * difficulty
                    wall = 0.14
                    dx = length / 3
                    slope = 2 * bend / dx
                    half = hypot(dx, 2 * bend) / 2 + (clear / 2 + wall) * slope + 0.01
                    for j in range(3):
                        yaw = atan2((-1)**(j + 1) * 2 * bend, dx)
                        mid = start + (j + 0.5) * dx
                        box(mid - half, mid + half, width=clear + wall, yaw=yaw)
                        for offset in (-(clear + wall) / 2, (clear + wall) / 2):
                            # Meet the next wall at the same X on both sides.
                            # Extending inside walls like the floor pinches the turn.
                            wall_half = dx / (2 * cos(yaw)) + wall * slope / 2 + 0.01
                            box(mid - wall_half, mid + wall_half, 1.05, offset / cos(yaw), wall,
                                bottom=0.0, yaw=yaw, group="wall")
                elif course == "precision_stones":
                    # Two pairs of foot tracks diverge twice. At the waist all four
                    # tracks have normal stance spacing so the robot can switch sides.
                    size = 0.238 - 0.156 * difficulty
                    jitter = 0.003 + 0.027 * difficulty
                    relief = 0.05 * difficulty
                    footholds.append([])
                    rows = 26
                    bends = rng.uniform(0.8, 1.0, (2, 2)) * (0.08 + 0.56 * difficulty)
                    for row in range(rows):
                        t = (row + 0.5) / rows
                        offset = (0.5 - t) * 0.56 * difficulty
                        fork, step = divmod(row, rows // 2)
                        spread = sin(pi * step / (rows // 2 - 1)) ** 2
                        for branch, bend in zip((-1, 1), bends[fork], strict=True):
                            center = offset + branch * (0.26 + bend * spread)
                            for foot in (-1, 1):
                                dx, dy = rng.uniform(-jitter, jitter, 2)
                                cx = start + t * length + dx
                                cy = center + foot * 0.13 + dy
                                top = rng.uniform(-relief, relief)
                                # Draw both tracks before filtering to preserve paired layouts.
                                if self.single_route and branch != (1 if self.seed % 2 else -1):
                                    continue
                                footholds[-1].append((x + cx, y + side * cy, top, size / 2))
                                box(cx - size / 2, cx + size / 2, top, cy, size, bottom=top - 0.06)
                box(end, 13.5)
        return Terrain(tuple(anchors), meta={
            "footholds": tuple(map(tuple, footholds)),
            "courses": self.courses, "parkour_levels": self.levels, "finish": 12.0, "half_width": 1.5, "gates": tuple(gates),
        }, mesh=mesh.to_mesh(), shape_groups={k: tuple(v) for k, v in groups.items()})
