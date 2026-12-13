"""A two-storey office with switchback stairs in diagonally opposite corners."""

from dataclasses import dataclass
from math import cos, isfinite, pi, sin
from typing import override

import newton
import numpy as np

from newrl.core.terrain import SpawnLocations, Terrain, TerrainConfig

from .core import merge_meshes

Point = tuple[float, float, float]


@dataclass(frozen=True)
class OfficePart:
    kind: str
    floor: int
    low: Point
    high: Point
    well: str = ""


@dataclass(frozen=True)
class Stairwell:
    name: str
    entrance: Point
    landing: Point
    exit: Point


@dataclass(frozen=True)
class Workstation:
    """One fixed desk and chair, including the equipment on the desk."""

    floor: int
    center: Point
    variant: str
    parts: tuple[OfficePart, ...]


def _workstation(floor: int, center: Point, facing: int, variant: str) -> Workstation:
    # Local +Y points from the chair towards the screen. Rotating the whole
    # arrangement keeps the keyboard and pedestal on the same side of the user.
    x, y, z = center
    parts = []

    def add(kind, cx, cy, bottom, width, depth, height):
        a, b = x + facing * cx, y + facing * cy
        parts.append(
            OfficePart(
                kind,
                floor,
                (a - width / 2, b - depth / 2, z + bottom),
                (a + width / 2, b + depth / 2, z + bottom + height),
            )
        )

    # A 75 cm work surface, with a drawer pedestal or an open metal frame.
    add("desktop", 0, 0.35, 0.70, 1.70, 0.80, 0.05)
    for side in (-1, 1):
        if side == -1 and variant != "dual":
            add("cabinet", -0.56, 0.35, 0, 0.42, 0.68, 0.70)
            for level in (0.19, 0.43, 0.61):
                add("frame", -0.56, -0.01, level, 0.18, 0.04, 0.025)
        else:
            for cy in (0.04, 0.66):
                add("frame", side * 0.76, cy, 0, 0.07, 0.07, 0.70)

    if variant == "laptop":
        add("metal", 0, 0.25, 0.75, 0.38, 0.26, 0.025)
        add("monitor", 0, 0.37, 0.775, 0.38, 0.02, 0.24)
        add("screen", 0, 0.355, 0.79, 0.35, 0.01, 0.21)
        add("book", 0.53, 0.44, 0.75, 0.24, 0.30, 0.05)
    else:
        dual = variant == "dual"
        width = 0.58 if dual else 0.82
        for cx in (-0.31, 0.31) if dual else (0.0,):
            add("frame", cx, 0.55, 0.75, 0.26, 0.18, 0.025)
            add("frame", cx, 0.55, 0.775, 0.07, 0.06, 0.135)
            add("monitor", cx, 0.55, 0.91, width, 0.055, 0.36)
            add("screen", cx, 0.5175, 0.93, width - 0.04, 0.01, 0.32)
        add("keyboard", 0, 0.16, 0.75, 0.45, 0.16, 0.025)
    add("mouse", 0.34, 0.16, 0.75, 0.065, 0.10, 0.035)

    # Fixed swivel chair with a cross base, padded back and armrests.
    add("frame", 0, -0.42, 0, 0.60, 0.07, 0.05)
    add("frame", 0, -0.42, 0, 0.07, 0.60, 0.05)
    add("metal", 0, -0.42, 0.05, 0.09, 0.09, 0.36)
    add("seat", 0, -0.42, 0.41, 0.52, 0.48, 0.08)
    add("seat", 0, -0.69, 0.41, 0.48, 0.07, 0.60)
    for side in (-1, 1):
        add("frame", side * 0.25, -0.43, 0.49, 0.04, 0.055, 0.16)
        add("frame", side * 0.25, -0.43, 0.65, 0.06, 0.32, 0.04)
    return Workstation(floor, center, variant, tuple(parts))


@dataclass(frozen=True)
class OfficeRoom:
    """Clear interior bounds and the centre of the open threshold."""

    floor: int
    number: int
    kind: str
    low: Point
    high: Point
    doorway: Point
    furniture: tuple[OfficePart, ...]


def _room_furniture(kind, floor, x, back, z, side):
    """Place fixtures relative to the rear wall, leaving the entry side clear."""
    pieces = []

    def add(material, offset, depth, bottom, width, length, height):
        a, b = side * (x + offset), side * (back - depth)
        pieces.append(
            OfficePart(
                material,
                floor,
                (a - width / 2, b - length / 2, z + bottom),
                (a + width / 2, b + length / 2, z + bottom + height),
            )
        )

    if kind == "Meeting":
        add("oak", 0.40, 1.60, 0.71, 2.10, 0.90, 0.05)
        for dx in (-0.32, 1.12):
            add("frame", dx, 1.60, 0, 0.09, 0.68, 0.71)
        for dx in (-0.32, 0.40, 1.12):
            for direction in (-1, 1):
                cy = 1.60 + direction * 0.76
                add("frame", dx, cy, 0, 0.34, 0.34, 0.42)
                add("fabric", dx, cy, 0.42, 0.48, 0.46, 0.07)
                add("fabric", dx, cy + direction * 0.22, 0.49, 0.48, 0.06, 0.42)
        add("monitor", 0.40, 0.05, 1.04, 1.65, 0.10, 0.96)
        add("screen", 0.40, 0.105, 1.08, 1.56, 0.01, 0.88)
    elif kind == "Lounge":
        add("fabric", 0.25, 0.56, 0, 2.50, 0.84, 0.43)
        add("fabric", 0.25, 0.20, 0.43, 2.50, 0.19, 0.51)
        for dx in (-0.91, 1.41):
            add("fabric", dx, 0.64, 0.43, 0.18, 0.68, 0.23)
        add("frame", 0.25, 1.92, 0, 0.68, 0.36, 0.36)
        add("oak", 0.25, 1.92, 0.36, 1.26, 0.62, 0.05)
        add("book", 0.53, 1.95, 0.41, 0.27, 0.20, 0.035)
    elif kind == "Kitchen":
        add("cabinet", -0.44, 0.33, 0, 2.8, 0.60, 0.87)
        add("oak", -0.44, 0.34, 0.87, 2.85, 0.66, 0.05)
        add("metal", 1.42, 0.42, 0, 0.78, 0.80, 1.94)
        add("frame", 1.14, 0.845, 0.83, 0.035, 0.05, 0.58)
        for dx in (-1.34, -0.44, 0.46):
            add("cabinet", dx, 0.20, 1.53, 0.88, 0.36, 0.66)
            add("frame", dx, 0.39, 1.60, 0.24, 0.02, 0.025)
        add("monitor", 0.53, 0.33, 0.92, 0.48, 0.44, 0.36)
        add("metal", 0.53, 0.56, 0.99, 0.38, 0.02, 0.21)
    return tuple(pieces)


@dataclass(frozen=True)
class PottedPlant:
    """Flat-shaded triangles shared by collision, the scan and the viewer."""

    bounds: OfficePart
    vertices: tuple[Point, ...]
    triangles: tuple[tuple[int, int, int], ...]
    colors: tuple[str, ...]

    def mesh(self) -> newton.Mesh:
        return newton.Mesh(
            np.asarray(self.vertices, dtype=np.float32),
            np.asarray(self.triangles, dtype=np.int32).ravel(),
            compute_inertia=False,
        )


def _plant(floor: int, center: Point, tall: bool) -> PottedPlant:
    x, y, z = center
    vertices, triangles, colors = [], [], []

    def face(a, b, c, color):
        triangles.append((a, b, c))
        colors.append(color)

    # Revolve a tapered pot, raised lip and inset soil surface.
    pot = "#b96747" if tall else "#e4d9bf"
    rings = (
        (0.18, 0),
        (0.23, 0.38),
        (0.25, 0.38),
        (0.25, 0.44),
        (0.21, 0.44),
        (0.21, 0.40),
    )
    n = 12
    for radius, height in rings:
        for i in range(n):
            angle = 2 * pi * i / n
            vertices.append(
                (x + radius * cos(angle), y + radius * sin(angle), z + height)
            )
    last = (len(rings) - 1) * n
    for i in range(n):
        j = (i + 1) % n
        for k in range(0, last, n):
            face(k + i, k + j, k + j + n, pot)
            face(k + i, k + j + n, k + i + n, pot)
        if 0 < i < n - 1:
            face(0, j, i, pot)
            face(last, last + i, last + j, "#49382b")

    # Closed, ridged leaves fan out from the soil in two staggered tiers.
    for i in range(13):
        angle = i * 2.4
        dx, dy = cos(angle), sin(angle)
        reach = 0.39 if i < 8 else 0.17
        height = (0.44 if i < 8 else 0.73) + 0.05 * (i % 3)
        if tall:
            height *= 1.35
        base = len(vertices)
        for r, w, h in (
            (0.06, 0, 0),
            (reach, 0, 1),
            (reach * 0.48, -0.09, 0.57),
            (reach * 0.48 - 0.045, 0, 0.57),
            (reach * 0.48, 0.09, 0.57),
            (reach * 0.48 + 0.025, 0, 0.57),
        ):
            vertices.append(
                (x + r * dx - w * dy, y + r * dy + w * dx, z + 0.40 + h * height)
            )
        green = ("#35764b", "#629641", "#245e46")[i % 3]
        for k in range(4):
            a, b = base + 2 + k, base + 2 + (k + 1) % 4
            face(base, a, b, green)
            face(base + 1, b, a, green)
    bounds = OfficePart(
        "plant", floor, tuple(map(min, zip(*vertices))), tuple(map(max, zip(*vertices)))
    )
    return PottedPlant(bounds, tuple(vertices), tuple(triangles), tuple(colors))


@dataclass(frozen=True)
class OfficeLayout:
    """Floor elevations, stair route points and solid parts in world coordinates."""

    floors: tuple[float, ...]
    stairwells: tuple[Stairwell, ...]
    parts: tuple[OfficePart, ...]
    spawn_locations: SpawnLocations
    workstations: tuple[Workstation, ...]
    rooms: tuple[OfficeRoom, ...]
    plants: tuple[PottedPlant, ...]

    def mesh(self) -> newton.Mesh:
        # Keep the coordinate grid local to each disjoint furniture assembly.
        # A global grid would multiply every desk edge by every stair elevation.
        return merge_meshes(
            _surface(self.parts),
            *(_surface(room.furniture) for room in self.rooms if room.furniture),
            *(_surface(station.parts) for station in self.workstations),
            *(plant.mesh() for plant in self.plants),
        )


def _surface(parts: tuple[OfficePart, ...]) -> newton.Mesh:
    """Extract the outside of the box union on the exact part boundary planes.

    Merge adjacent faces into rectangles so a flat floor doesn't inherit
    collision edges from every stair tread above it.
    """
    bounds = np.array([(part.low, part.high) for part in parts], dtype=np.float32)
    axes = [np.unique(bounds[..., i]) for i in range(3)]
    solid = np.zeros(tuple(len(axis) - 1 for axis in axes), dtype=np.int8)
    for low, high in bounds:
        solid[
            tuple(
                slice(*axis.searchsorted([a, b]))
                for axis, a, b in zip(axes, low, high, strict=True)
            )
        ] = 1

    vertices = []
    faces = []
    for d in range(3):
        # Cyclic order gives positive winding around the outward axis.
        u, v = (d + 1) % 3, (d + 2) % 3
        planes = solid.transpose(d, u, v)
        changes = np.diff(planes, axis=0, prepend=np.int8(0), append=np.int8(0))
        for depth, plane in zip(axes[d], changes, strict=True):
            for i, j in zip(*plane.nonzero(), strict=True):
                sign = plane[i, j]
                if not sign:
                    continue
                end = j + 1
                while end < plane.shape[1] and plane[i, end] == sign:
                    end += 1
                stop = i + 1
                while stop < plane.shape[0] and np.all(plane[stop, j:end] == sign):
                    stop += 1
                plane[i:stop, j:end] = 0
                base = len(vertices)
                for a, b in ((i, j), (stop, j), (stop, end), (i, end)):
                    point = [0.0] * 3
                    point[d], point[u], point[v] = depth, axes[u][a], axes[v][b]
                    vertices.append(point)
                # A negative change leaves solid material in the +d direction.
                order = (0, 1, 2, 0, 2, 3) if sign < 0 else (0, 2, 1, 0, 3, 2)
                faces.extend(base + k for k in order)
    return newton.Mesh(
        np.asarray(vertices, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
        compute_inertia=False,
    )


@dataclass(frozen=True, kw_only=True)
class OfficeTerrainConfig(TerrainConfig):
    length: float = 24.0
    width: float = 16.0
    floor_height: float = 3.2
    slab_thickness: float = 0.20
    wall_thickness: float = 0.15
    stair_width: float = 1.6
    stair_steps_per_flight: int = 10
    stair_tread: float = 0.30
    landing_depth: float = 1.8
    balconies: bool = True
    plants: bool = True
    rooms: bool = True
    workstations: bool = True
    workstation_spacing: float = 3.9

    def layout(self) -> OfficeLayout:
        n = self.stair_steps_per_flight
        if type(n) is not int or n < 2:
            raise ValueError("Each stair flight needs at least two risers")
        h, t, slab = self.floor_height, self.wall_thickness, self.slab_thickness
        w, tread = self.stair_width, self.stair_tread
        if (
            not all(
                isfinite(x) and x > 0
                for x in (
                    self.length,
                    self.width,
                    h,
                    t,
                    slab,
                    w,
                    tread,
                    self.landing_depth,
                )
            )
            or h <= slab + 1.0
        ):
            raise ValueError(
                "Office dimensions must be positive with over 1 m of headroom"
            )
        # Interior bounds. The same plan rotated 180 degrees gives stair B.
        x, y = self.length / 2 - t, self.width / 2 - t
        turn = -x + self.landing_depth
        front = turn + (n - 1) * tread
        inner = y - 2 * w - t
        if front > -1.5 or inner - t < 1.5:
            raise ValueError(
                "Office footprint needs room for stairwells and a 3 m clear aisle"
            )

        parts = []
        wells = []

        def box(kind, floor, x0, x1, y0, y1, z0, z1, well=""):
            if well == "B":
                x0, x1, y0, y1 = -x1, -x0, -y1, -y0
            parts.append(OfficePart(kind, floor, (x0, y0, z0), (x1, y1, z1), well))

        # The east end of the central aisle opens onto a flush deck.
        edge = x + t
        outer = edge + 2.8
        half = min(3.0, inner - t)
        for floor, z in enumerate((0.0, h)):
            box("wall", floor, -x - t, x + t, y, y + t, z, z + h)
            box("wall", floor, -x - t, x + t, -y - t, -y, z, z + h)
            box("wall", floor, -x - t, -x, -y, y, z, z + h)
            if not self.balconies:
                box("wall", floor, x, edge, -y, y, z, z + h)
                continue
            box("wall", floor, x, edge, -y, -1, z, z + h)
            box("wall", floor, x, edge, 1, y, z, z + h)
            if h - slab > 2.2:
                box("wall", floor, x, edge, -1, 1, z + 2.2, z + h - slab)
            if floor == 1:
                box("slab", floor, x, edge, -1, 1, z - slab, z)
            box("balcony", floor, edge, outer, -half, half, z - slab, z)
            box("parapet", floor, outer - 0.12, outer, -half, half, z, z + 1.1)
            for a in (-half, half - 0.12):
                box("parapet", floor, edge, outer - 0.12, a, a + 0.12, z, z + 1.1)

        box("slab", 0, -x - t, x + t, -y - t, y + t, -slab, 0)
        box("slab", 1, front, -front, -y, y, h - slab, h)
        rise = h / (2 * n)
        for name, sign in (("A", 1), ("B", -1)):
            wells.append(
                Stairwell(
                    name,
                    (sign * front, sign * (y - w / 2), 0.0),
                    (
                        sign * (turn - self.landing_depth / 2),
                        sign * (y - w - t / 2),
                        h / 2,
                    ),
                    (sign * front, sign * (inner + w / 2), h),
                )
            )
            box("slab", 1, -x, front, -y, inner, h - slab, h, name)
            box("landing", 0, -x, turn, inner, y, 0, h / 2, name)
            # Each destination surface supplies the final riser.
            for i in range(n - 1):
                a, b = turn + i * tread, turn + (i + 1) * tread
                box("step", 0, a, b, y - w, y, 0, (n - 1 - i) * rise, name)
                box("step", 0, a, b, inner, inner + w, 0, (n + 1 + i) * rise, name)
            box("wall", 0, -x, front, inner - t, inner, 0, h - slab, name)
            box("wall", 0, turn, front, inner + w, y - w, 0, h, name)
            box("guard", 1, -x, front, inner - t, inner, h, h + 1, name)
            box("guard", 1, turn, front, inner + w, y - w, h, h + 1, name)
            box("guard", 1, front, front + t, y - w, y, h, h + 1, name)

        shell_count = len(parts)
        rooms = []
        # Mirror the two wings about the building centre. Leave a cross aisle
        # beside each stair and a continuous corridor along the room fronts.
        start = front + t + 2.5
        corridor = y - 3.50
        if self.rooms:
            if corridor < 4.15 or x - start < 14.4 or h - slab < 2.35:
                raise ValueError(
                    "Room wings need 14.4 m of length, 15.3 m interior width and 2.35 m headroom. Use rooms=false for a smaller shell."
                )
            for floor, z in enumerate((0.0, h)):
                ceiling = z + h - slab
                offices = 1 if floor == 0 else -1
                shared = (
                    ("Meeting", "Lounge", "Kitchen")
                    if floor == 0
                    else ("Kitchen", "Meeting", "Lounge")
                )
                number = (floor + 1) * 100
                for side, kinds in ((offices, ("Office",) * 4), (-offices, shared)):
                    span = (x - start) / len(kinds)
                    for index, kind in enumerate(kinds):
                        left = start + index * span
                        right = left + span
                        # The left partition is shared with the preceding room.
                        lo, hi = left + 0.12, right
                        door = lo + 1.02

                        number += 1
                        # Sill, glazing, lintel and end post face the corridor.
                        end = hi - 0.20
                        jamb = door + 0.70
                        for material, a, b, c, d, bottom, top in (
                            ("partition", left, lo, corridor, y, z, ceiling),
                            (
                                "partition",
                                lo,
                                door - 0.70,
                                corridor,
                                corridor + 0.12,
                                z,
                                ceiling,
                            ),
                            (
                                "trim",
                                door - 0.70,
                                end,
                                corridor,
                                corridor + 0.12,
                                z + 2.15,
                                ceiling,
                            ),
                            (
                                "partition",
                                jamb,
                                end,
                                corridor,
                                corridor + 0.12,
                                z,
                                z + 0.92,
                            ),
                            (
                                "glass",
                                jamb,
                                end,
                                corridor + 0.04,
                                corridor + 0.08,
                                z + 0.92,
                                z + 2.15,
                            ),
                            (
                                "partition",
                                end,
                                hi,
                                corridor,
                                corridor + 0.12,
                                z,
                                ceiling,
                            ),
                        ):
                            if side < 0:
                                a, b, c, d = -b, -a, -d, -c
                            box(material, floor, a, b, c, d, bottom, top)
                        bounds = sorted((side * lo, side * hi))
                        depth = sorted((side * (corridor + 0.12), side * y))
                        rooms.append(
                            OfficeRoom(
                                floor,
                                number,
                                kind,
                                (bounds[0], depth[0], z),
                                (bounds[1], depth[1], ceiling),
                                (side * door, side * (corridor + 0.06), z),
                                _room_furniture(kind, floor, (lo + hi) / 2, y, z, side),
                            )
                        )
        spawn_y = corridor - 0.82 if self.rooms else y / 2
        anchors = self.spawn_locations or tuple(
            (a, b, z)
            for z in (0.0, h)
            for a in (front / 2, 0.0, -front / 2)
            for b in (-spawn_y, 0.0, spawn_y)
        )
        obstacles = parts[shell_count:] + [p for room in rooms for p in room.furniture]
        for a, b, z in anchors:
            if (
                z not in (0.0, h)
                or not (
                    (abs(a) < x and abs(b) < y)
                    or (
                        self.balconies
                        and edge + 0.5 <= a <= outer - 0.62
                        and abs(b) <= half - 0.62
                    )
                )
                or any(s * a <= front + t and s * b >= inner - t for s in (1, -1))
            ):
                raise ValueError(
                    "Office spawns must be on open floor outside the stairwells"
                )
            for part in obstacles:
                if (
                    part.low[2] < z + 1.4
                    and part.high[2] > z
                    and part.low[0] - 0.5 < a < part.high[0] + 0.5
                    and part.low[1] - 0.5 < b < part.high[1] + 0.5
                ):
                    raise ValueError(
                        "Office spawns must clear room partitions and fixtures"
                    )
        stations = []
        if self.workstations:
            pitch = self.workstation_spacing
            if not isfinite(pitch) or pitch < 3.5:
                raise ValueError("Workstation spacing must be at least 3.5 m")
            if h - slab < 1.4:
                raise ValueError("Workstations need at least 1.4 m of headroom")
            # Center aisles on both axes. Each 1.70 x 1.50 m station has at
            # least 1.8 m of aisle to its neighbour and 1 m to exterior walls.
            cols = int((x - 1.85) / pitch + 0.5)
            rows = int((y - 1.75) / pitch + 0.5)
            variants = ("wide", "dual", "laptop")
            for floor, z in enumerate((0.0, h)):
                for row in range(-rows, rows):
                    b = (row + 0.5) * pitch
                    if self.rooms and abs(b) + 0.75 + 1.35 > corridor:
                        continue
                    for col in range(-cols, cols):
                        a = (col + 0.5) * pitch
                        # Reserve two metres in front of both stair mouths and
                        # a metre beside the well, including the parapet.
                        if any(
                            s * a - 0.85 < front + t + 2
                            and s * b + 0.75 > inner - t - 1
                            for s in (1, -1)
                        ):
                            continue
                        if any(
                            cz == z and abs(a - cx) < 2.35 and abs(b - cy) < 1.50
                            for cx, cy, cz in anchors
                        ):
                            continue
                        variant = variants[(col + 2 * row + floor) % len(variants)]
                        facing = 1 if (row + floor) % 2 else -1
                        stations.append(_workstation(floor, (a, b, z), facing, variant))
            for room in rooms:
                if room.kind != "Office":
                    continue
                side = 1 if room.doorway[1] > 0 else -1
                a = (room.low[0] + room.high[0]) / 2 + side * 0.40
                b = side * (y - 1.40)
                z = room.low[2]
                if any(
                    cz == z and abs(a - cx) < 2.35 and abs(b - cy) < 1.50
                    for cx, cy, cz in anchors
                ):
                    continue
                stations.append(
                    _workstation(room.floor, (a, b, z), side, variants[room.number % 3])
                )
        if not self.spawn_locations:
            anchors += tuple(
                (a + (0.75 if a < 0 else -0.75), b, z)
                for well in wells
                for a, b, z in (well.entrance, well.exit)
            )
        plants = []
        if self.plants and h - slab >= 1.25:
            for floor, z in enumerate((0.0, h)):
                sites = [(-x + 0.5, 0)]
                for sign in (-1, 1):
                    sites.append((x - 0.5, sign * 1.85))
                    if self.balconies:
                        sites.append((outer - 0.65, sign * (half - 0.65)))
                    # Break up alternate gaps in the desk rows, keeping the
                    # centre aisle and the stair approaches unobstructed.
                    pitch = self.workstation_spacing
                    if (
                        self.workstations
                        and pitch < -front - t - 0.5
                        and (not self.rooms or pitch / 2 + 2.1 <= corridor)
                    ):
                        sites.append((sign * pitch, sign * (1 - 2 * floor) * pitch / 2))
                for i, (a, b) in enumerate(sites):
                    if abs(b) + 0.4 >= inner - t and a < edge:
                        continue
                    if any(
                        cz == z and abs(a - cx) < 1 and abs(b - cy) < 1
                        for cx, cy, cz in anchors
                    ):
                        continue
                    tall = (i + floor) % 2 == 0 and h - slab >= 1.55
                    plants.append(_plant(floor, (a, b, z), tall))
        return OfficeLayout(
            (0.0, h),
            tuple(wells),
            tuple(parts),
            anchors,
            tuple(stations),
            tuple(rooms),
            tuple(plants),
        )

    @override
    def build(self, builder: newton.ModelBuilder) -> Terrain:
        layout = self.layout()
        mesh = layout.mesh()
        builder.add_shape_mesh(body=-1, mesh=mesh, label="ground_mesh")
        return Terrain(layout.spawn_locations, meta={"office": layout}, mesh=mesh)
