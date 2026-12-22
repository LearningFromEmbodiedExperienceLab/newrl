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
    courses: ClassVar[tuple[str, ...]] = (
        *COURSES, "bridge", "overhang", "platform_gap", "corridor", "precision_stones",
        "irregular_stones", "pallet_climb", "obstacle_platforms", "debris", "medley",
    )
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

                def box(left, right, height=0.0, center=0.0, width=3.0, bottom=-0.85, yaw=0.0, group="ground",
                        *, roll=0., pitch=0.):
                    groups[group].append(builder.shape_count)
                    add_terrain_box(
                        builder, mesh, x + (left + right) / 2, y + side * center,
                        (right - left) / 2, width / 2, height, bottom,
                        f"route_{course}_{level}_{builder.shape_count}", yaw=side * yaw,
                        tilt_x=side * roll, tilt_y=pitch,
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
                elif course == "irregular_stones":
                    # Independent offsets and yaw break up the grid. Keep the inner
                    # pair continuous while the outside offers alternate steps.
                    pitch = length / 17
                    for row in range(17):
                        for lane in (-1.5, -.5, .5, 1.5):
                            if abs(lane) > 1 and rng.random() < .22 * difficulty:
                                continue
                            cx = start + (row + .5) * pitch + rng.uniform(-.05, .05) * difficulty
                            cy = lane * .37 + rng.uniform(-.055, .055) * difficulty
                            span = .35 - difficulty * rng.uniform(.13, .19)
                            box(cx - span / 2, cx + span / 2, rng.uniform(-.09, .09) * difficulty,
                                cy, span * rng.uniform(.91, 1.04), yaw=rng.uniform(-.65, .65) * difficulty)
                elif course == "pallet_climb":
                    # Climb from paired pillars onto slatted pallets and back down.
                    rise = .035 + .115 * difficulty
                    pitch = length / 18
                    for row in range(18):
                        left = start + row * pitch
                        step = min(row, 17 - row)
                        height = min(step, 5) * rise
                        if step < 5:
                            inset = .012 + .066 * difficulty
                            for sign in (-1, 1):
                                box(left + inset, left + pitch - inset, height,
                                    sign * .20 + rng.uniform(-.045, .045) * difficulty,
                                    .37 - .16 * difficulty)
                        else:
                            # Slats stand above a recessed support deck.
                            if row in (5, 9):
                                box(left, left + 4 * pitch, height - .09, width=1.16)
                            gap = .012 + .048 * difficulty
                            for slat in range(2):
                                edge = left + slat * pitch / 2
                                box(edge, edge + pitch / 2 - gap, height, width=1.16, bottom=height - .09)
                elif course == "obstacle_platforms":
                    gap = .035 + .32 * difficulty
                    stride = (length + gap) / 4
                    for j in range(4):
                        left = start + j * stride
                        right = left + stride - gap
                        height = (.04 + .14 * difficulty) * (1 + j % 2)
                        box(left, right, height, width=2.4)
                        # A pair of crossed boxes forms a faceted post. Both
                        # shapes are walls so brushing them is recoverable.
                        radius = .20 + .17 * difficulty
                        center = (-1)**(j + 1) * (.79 - .45 * difficulty)
                        cx = (left + right) / 2 + rng.uniform(-.08, .08)
                        for yaw in (0., pi / 4):
                            box(cx - radius, cx + radius, height + 1., center,
                                2 * radius, height, yaw, group="wall")
                elif course == "debris":
                    box(start, end, -.055 - .14 * difficulty)
                    for row in range(10):
                        for lane in (-1, 0, 1):
                            cx = start + (row + .5) * length / 10 + rng.uniform(-.08, .08) * difficulty
                            cy = lane * .86 + rng.uniform(-.1, .1) * difficulty
                            top = rng.uniform(-.05, .15) * difficulty
                            half = rng.uniform(.29, .36)
                            box(cx - half, cx + half, top, cy, rng.uniform(.72, .89), top - .17,
                                yaw=rng.uniform(-.5, .5) * difficulty,
                                roll=rng.uniform(-.25, .25) * difficulty,
                                pitch=rng.uniform(-.32, .32) * difficulty)
                elif course == "medley":
                    # One continuous line through beams, stairs, high pillars,
                    # a descending ramp and uneven sleepers.
                    rise = .025 + .105 * difficulty
                    for j in range(5):
                        left = start + .26 * j
                        box(left, left + .24 - .075 * difficulty, rng.uniform(0, .07) * difficulty,
                            width=1.35, yaw=(-1)**j * .14 * difficulty)
                    for j in range(4):
                        left = start + 1.3 + .3 * j
                        box(left, left + .3, (j + 1) * rise, width=1.1)
                    for j in range(5):
                        cx = start + 2.5 + (j + .5) * .34
                        half = .157 - .065 * difficulty
                        for lane in (-1, 1):
                            box(cx - half, cx + half, 4 * rise + rng.uniform(-.06, .06) * difficulty,
                                lane * .19 + rng.uniform(-.04, .04) * difficulty, 2 * half)
                    angle = atan2(4 * rise, 1.4)
                    half = hypot(1.4, 4 * rise) / 2
                    cx = start + 4.9 - .06 * sin(angle)
                    cz = 2 * rise - .06 * cos(angle)
                    box(cx - half, cx + half, cz + .06, width=1.1 - .35 * difficulty,
                        bottom=cz - .06, pitch=angle)
                    for j in range(5):
                        left = end - .9 + j * .18
                        box(left, left + .17, rng.uniform(0, .11) * difficulty,
                            width=1.25, roll=(-1)**j * .1 * difficulty)
                else:
                    raise ValueError(f"Unknown parkour course {course}")
                box(end, 13.5)
        return Terrain(tuple(anchors), meta={
            "footholds": tuple(map(tuple, footholds)),
            "courses": self.courses, "parkour_levels": self.levels, "finish": 12.0, "half_width": 1.5, "gates": tuple(gates),
        }, mesh=mesh.to_mesh(), shape_groups={k: tuple(v) for k, v in groups.items()})
