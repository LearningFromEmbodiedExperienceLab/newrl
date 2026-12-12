"""A two-storey office with switchback stairs in diagonally opposite corners."""

from dataclasses import dataclass
from math import isfinite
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
class OfficeLayout:
    """Floor elevations, stair route points and solid parts in world coordinates."""

    floors: tuple[float, ...]
    stairwells: tuple[Stairwell, ...]
    parts: tuple[OfficePart, ...]
    spawn_locations: SpawnLocations
    workstations: tuple[Workstation, ...]

    def mesh(self) -> newton.Mesh:
        # Keep the coordinate grid local to each disjoint furniture assembly.
        # A global grid would multiply every desk edge by every stair elevation.
        return merge_meshes(
            _surface(self.parts),
            *(_surface(station.parts) for station in self.workstations),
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

        for floor, z in enumerate((0.0, h)):
            box("wall", floor, -x - t, x + t, y, y + t, z, z + h)
            box("wall", floor, -x - t, x + t, -y - t, -y, z, z + h)
            box("wall", floor, -x - t, -x, -y, y, z, z + h)
            box("wall", floor, x, x + t, -y, y, z, z + h)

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

        anchors = self.spawn_locations or tuple(
            (a, b, z)
            for z in (0.0, h)
            for a in (front / 2, 0.0, -front / 2)
            for b in (-y / 2, 0.0, y / 2)
        )
        for a, b, z in anchors:
            if (
                z not in (0.0, h)
                or abs(a) >= x
                or abs(b) >= y
                or any(s * a <= front + t and s * b >= inner - t for s in (1, -1))
            ):
                raise ValueError(
                    "Office spawns must be on open floor outside the stairwells"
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
                            cz == z and abs(a - cx) < 2.35 and abs(b - cy) < 1.85
                            for cx, cy, cz in anchors
                        ):
                            continue
                        variant = variants[(col + 2 * row + floor) % len(variants)]
                        facing = 1 if (row + floor) % 2 else -1
                        stations.append(_workstation(floor, (a, b, z), facing, variant))
        return OfficeLayout(
            (0.0, h), tuple(wells), tuple(parts), anchors, tuple(stations)
        )

    @override
    def build(self, builder: newton.ModelBuilder) -> Terrain:
        layout = self.layout()
        mesh = layout.mesh()
        builder.add_shape_mesh(body=-1, mesh=mesh, label="ground_mesh")
        return Terrain(layout.spawn_locations, meta={"office": layout}, mesh=mesh)
