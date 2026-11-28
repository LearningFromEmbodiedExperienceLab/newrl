"""Seeded hiking routes, irregular treads, and static trail obstacles."""

from dataclasses import dataclass
from math import ceil, isfinite

import newton
import numpy as np
import warp as wp

from .core import Terrain, TerrainConfig


@dataclass(frozen=True)
class HikingTrack:
    """World-space route samples ordered by increasing X.

    Spawn headings and branch IDs follow Terrain.spawn_locations order.
    A branch ID of -1 marks a spawn on the shared trail.
    """

    x: tuple[float, ...]
    center_y: tuple[float, ...]
    half_width: tuple[float, ...]
    half_gap: tuple[float, ...]
    route_y: tuple[tuple[float, ...], ...]
    route_distance: tuple[tuple[float, ...], ...]
    riser_x: tuple[float, ...]
    spawn_headings: tuple[float, ...]
    spawn_branches: tuple[int, ...]
    finish_x: float
    corner_x: float | None
    ledge_range: tuple[float, float] | None


_FORK_APPROACH = 2.0
_LATERAL = np.linspace(0.0, 1.0, 3)


@dataclass(frozen=True, kw_only=True)
class HikingTrackTerrainConfig(TerrainConfig):
    """A winding trail with a left cliff wall, right-hand drop, and optional fork.

    Width is measured across constant-X stations. The fork widens before
    splitting around a raised island, then rejoins on a common surface.
    Distances are in meters.
    """

    length: float = 40.0
    width: tuple[float, float] = (1.1, 1.6)
    bend_amplitude: float = 1.5
    bends: int = 2
    spacing: float = 0.25
    landing_length: float = 1.8
    grade_amplitude: float = 0.22
    roughness: float = 0.045
    stair_flights: int = 2
    steps_per_flight: int = 5
    stair_rise: tuple[float, float] = (0.07, 0.15)
    stair_tread: tuple[float, float] = (0.38, 0.60)
    tread_roughness: float = 0.025
    tread_erosion: float = 0.06
    riser_skew: float = 0.06
    first_flight_uphill: bool = True
    featured_flight: int | None = None
    sharp_turn_degrees: float = 55.0
    ledge_narrowing: float = 0.23
    ledge_crossfall: float = 0.20
    wall_height: float = 0.65
    drop_depth: float = 0.95
    fork_length: float = 7.0
    fork_gap: float = 1.30
    rock_count: int = 2
    root_count: int = 2
    spawn_spacing: float = 2.0
    seed: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        positive = (
            self.length, self.spacing, self.landing_length, self.wall_height,
            self.drop_depth, self.fork_gap, self.spawn_spacing,
        )
        variations = (
            self.bend_amplitude, self.grade_amplitude, self.roughness,
            self.tread_roughness, self.tread_erosion, self.riser_skew, self.fork_length,
            self.ledge_crossfall,
        )
        if any(not isfinite(value) or value <= 0 for value in positive):
            raise ValueError("Hiking track dimensions must be finite and positive")
        if any(not isfinite(value) or value < 0 for value in variations):
            raise ValueError("Hiking track variations must be finite and nonnegative")
        if not -90 <= self.sharp_turn_degrees <= 90 or not 0 <= self.ledge_narrowing < 1:
            raise ValueError("The hiking turn must be within ±90 degrees and ledge narrowing in [0, 1)")
        for lo, hi in (self.width, self.stair_rise, self.stair_tread):
            if not 0 < lo <= hi or not isfinite(hi):
                raise ValueError("Hiking track ranges must be positive, ordered, and finite")
        if min(self.seed, self.bends, self.stair_flights, self.rock_count, self.root_count) < 0 or self.steps_per_flight < 1:
            raise ValueError("Invalid hiking track seed or feature count")
        if self.featured_flight is not None and not 0 <= self.featured_flight < self.stair_flights:
            raise ValueError("featured_flight must index one of the stair flights")
        run = self.length - 2 * self.landing_length
        stair_run = run - (self.fork_length + 2 * _FORK_APPROACH if self.fork_length else 0.0)
        max_flight = self.steps_per_flight * self.stair_tread[1] + self.spacing
        if stair_run <= 0 or self.stair_flights * max_flight > stair_run:
            raise ValueError("The hiking track is too short for its landings, stairs, and fork")
        if self.bend_amplitude * self.bends * np.pi > run:
            raise ValueError("Reduce bend amplitude or count to keep the trail turning gradually")
        if self.stair_flights and self.wall_height <= self.stair_rise[1]:
            raise ValueError("The wall must be higher than the tallest riser")

    def build(self, builder: newton.ModelBuilder) -> Terrain:
        rng = np.random.default_rng(self.seed)
        start, end = (float(np.float32(v)) for v in (self.landing_length, self.length - self.landing_length))
        merge = float(np.float32(end - _FORK_APPROACH))
        split = float(np.float32(merge - self.fork_length))
        stair_end = float(np.float32(split - _FORK_APPROACH)) if self.fork_length else end

        risers = []
        heights = [0.0]
        flights = []
        for flight in range(self.stair_flights):
            section = (stair_end - start) / self.stair_flights
            center = start + (flight + 0.5) * section
            treads = rng.uniform(*self.stair_tread, self.steps_per_flight)
            rises = rng.uniform(*self.stair_rise, self.steps_per_flight)
            sign = 1 if (flight % 2 == 0) == self.first_flight_uphill else -1
            begin = center - treads.sum() / 2
            xs = begin + np.concatenate(([0.0], np.cumsum(treads[:-1])))
            risers.extend(xs.tolist())
            heights.extend((heights[-1] + sign * np.cumsum(rises)).tolist())
            flights.append((begin, begin + treads.sum()))

        corner = ledge = None
        featured_risers = np.empty(0)
        if flights:
            # Feature the first descent, or the climb on a single uphill flight.
            featured = self.featured_flight
            if featured is None:
                featured = int(self.first_flight_uphill and len(flights) > 1)
            begin, exit_x = flights[featured]
            previous_exit = flights[featured - 1][1] if featured else start
            next_entry = flights[featured + 1][0] if featured + 1 < len(flights) else stair_end
            if self.sharp_turn_degrees:
                corner = float(np.float32(begin - min(1.1, 0.45 * (begin - previous_exit))))
            if self.ledge_narrowing or self.ledge_crossfall:
                ledge = (exit_x, exit_x + min(2.5, 0.75 * (next_entry - exit_x)))
            first = featured * self.steps_per_flight
            featured_risers = np.array((*risers[first:first + self.steps_per_flight], exit_x), dtype=np.float32)

        # Subdivide between landmarks so risers and junction boundaries land on mesh stations.
        landmarks = {0.0, start, end, self.length, *risers}
        if self.fork_length:
            landmarks.update((stair_end, split, (split + merge) / 2, merge))
        if flights:
            landmarks.update(right for _, right in flights)
        if corner is not None:
            landmarks.add(corner)
        if ledge is not None:
            landmarks.update((ledge[1], sum(ledge) / 2))
        landmarks = np.unique(np.array(sorted(landmarks), dtype=np.float32)).astype(float)
        risers = np.array(risers, dtype=np.float32).astype(float)
        x = np.concatenate((
            *(
                np.linspace(left, right, ceil((right - left) / self.spacing) + 1)[:-1]
                for left, right in zip(landmarks[:-1], landmarks[1:], strict=True)
            ),
            landmarks[-1:],
        ))
        phase = np.clip((x - start) / (end - start), 0.0, 1.0)
        y = rng.choice((-1.0, 1.0)) * self.bend_amplitude * (
            0.5 - 0.5 * np.cos(2 * np.pi * self.bends * phase)
        )
        if corner is not None:
            entry = max(previous_exit, corner - 2.0)
            departure = ledge[1] if ledge is not None else exit_x
            entry_ramp = min(0.7, (corner - entry) / 2)
            exit_ramp = min(0.8, (end - departure) / 2)
            slope = np.tan(np.radians(self.sharp_turn_degrees) / 2)
            # Ease into both legs of the corner while keeping the heading change at a single station.
            y += slope * (
                2 * np.maximum(x - corner, 0)
                - _ramp_distance(x - entry, entry_ramp)
                - _ramp_distance(x - departure, exit_ramp)
            )
        lo, hi = self.width
        width = lo + (hi - lo) * (0.5 + 0.5 * np.cos(2 * np.pi * phase + rng.uniform(0.0, 2 * np.pi)))
        ledge_profile = np.zeros_like(x)
        if ledge is not None:
            on_ledge = (x > ledge[0]) & (x < ledge[1])
            ledge_profile[on_ledge] = np.sin(np.pi * (x[on_ledge] - ledge[0]) / (ledge[1] - ledge[0]))**2
            width *= 1 - self.ledge_narrowing * ledge_profile
        taper = np.where((phase > 0) & (phase < 1), np.sin(np.pi * phase)**2, 0.0)
        grade = self.grade_amplitude * taper * np.sin(2 * np.pi * phase)
        if self.fork_length:
            approach = np.minimum((x - stair_end) / _FORK_APPROACH, (end - x) / _FORK_APPROACH)
            wide = 0.5 - 0.5 * np.cos(np.pi * np.clip(approach, 0.0, 1.0))
            in_fork = np.clip((x - split) / (merge - split), 0.0, 1.0)
            gap = np.where((x > split) & (x < merge), self.fork_gap * np.sin(np.pi * in_fork)**2, 0.0)
        else:
            wide = gap = np.zeros_like(x)
        lane_width = width * (0.5 + 0.5 * wide)
        outer_half_width = lane_width + gap / 2
        # Route goals diverge smoothly in the wide approach while the whole approach is walkable.
        route_offset = gap / 2 + wide * lane_width / 2
        route_y = (y + route_offset, y - route_offset) if self.fork_length else (y,)
        route_distance = tuple(
            np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(route)))))
            for route in route_y
        )

        riser_indices = np.searchsorted(x, risers)
        skew = np.zeros_like(x)
        for index in riser_indices:
            room = min(x[index] - x[index - 1], x[index + 1] - x[index])
            skew[index] = rng.uniform(-1.0, 1.0) * min(self.riser_skew, 0.4 * room)

        vertices = []
        faces = []
        tread_faces = []
        phases = rng.uniform(0.0, 2 * np.pi, 3)
        eroded_side = rng.uniform(0.42, 0.72, self.steps_per_flight) * rng.choice((-1.0, 1.0), self.steps_per_flight)
        floor = (
            min(heights) - self.grade_amplitude - 2 * max(self.roughness, self.tread_roughness)
            - self.tread_erosion - self.ledge_crossfall * self.width[1] / 2 - self.drop_depth
        )
        last_left = 2 + len(_LATERAL) - 1
        first_right = last_left + 2
        last_right = first_right + len(_LATERAL) - 1

        def add_section(i: int, step_height: float) -> int:
            at = x[i]
            width = lane_width[i]
            half_gap = gap[i] / 2
            half = outer_half_width[i]
            offsets = np.concatenate((half - width * _LATERAL, [0.0], -half_gap - width * _LATERAL))
            if half_gap == 0:
                offsets[[len(_LATERAL) - 1, len(_LATERAL) + 1]] = 0
            lateral = offsets / half
            amplitude = self.roughness
            if any(left <= at <= right for left, right in flights):
                amplitude = self.tread_roughness
            relief = (
                (0.45 * np.sin(2.1 * at + phases[0])) * lateral
                + 0.55 * np.sin(3.3 * at + 2.6 * lateral + phases[1])
                + 0.35 * np.cos(1.6 * at - 4.1 * lateral + phases[2])
            )
            landing = 1.0 if corner is None else np.clip((abs(at - corner) - 0.3) / 0.5, 0.0, 1.0)
            z = step_height + grade[i] + amplitude * min(1.0, 8 * phase[i], 8 * (1 - phase[i])) * landing * relief
            z += self.ledge_crossfall * ledge_profile[i] * offsets
            tread = np.searchsorted(featured_risers, at, side="right") - 1
            if 0 <= tread < len(featured_risers) - 1:
                fraction = (at - featured_risers[tread]) / (featured_risers[tread + 1] - featured_risers[tread])
                hollow = np.exp(-((lateral - eroded_side[tread]) / 0.38)**2)
                z -= self.tread_erosion * np.sin(np.pi * fraction)**2 * hollow
            # A raised strip splits the two branches and tapers to the shared treads at each junction.
            # At height discontinuities, duplicate the ring with identical XY, including the skew.
            z[len(_LATERAL)] = (z[len(_LATERAL) - 1] + z[len(_LATERAL) + 1]) / 2 + 0.6 * gap[i] / self.fork_gap
            rings = list(zip(
                (at + skew[i] * lateral).astype(np.float32),
                (y[i] + offsets).astype(np.float32), z.astype(np.float32), strict=True,
            ))
            left_x, left_y, left_z = rings[0]
            right_x, right_y, _ = rings[-1]
            first = len(vertices)
            vertices.extend((
                (left_x, left_y + 0.6, left_z + self.wall_height),
                (left_x, left_y, left_z + self.wall_height),
                *rings,
                (right_x, right_y, floor),
                (right_x, right_y - 0.8, floor),
            ))
            return first

        def join(a: int, b: int, band: int, *, tread: bool = False) -> None:
            a += band
            b += band
            for face in ((a, a + 1, b), (a + 1, b + 1, b)):
                first, second, third = (vertices[index] for index in face)
                if first != second and first != third and second != third:
                    faces.append(face)
                    if tread:
                        tread_faces.append(face)

        previous = add_section(0, heights[0])
        step = 0
        for i in range(1, len(x)):
            section = add_section(i, heights[step])
            for band in range(last_right + 2):
                is_tread = 2 <= band < last_left or first_right <= band < last_right
                join(previous, section, band, tread=is_tread)
            if step < len(riser_indices) and i == riser_indices[step]:
                step += 1
                next_section = add_section(i, heights[step])
                join(section, next_section, 0)
                for band in (*range(2, last_left), *range(first_right, last_right)):
                    join(section, next_section, band)
                section = next_section
            previous = section

        positions = np.asarray(vertices, dtype=np.float32)
        mesh = newton.Mesh(positions, np.asarray(faces, dtype=np.int32).ravel(), compute_inertia=False)
        builder.add_shape_mesh(body=-1, mesh=mesh, label="hiking_track", color=(0.48, 0.37, 0.25))

        steps = positions[np.asarray(tread_faces)]
        spawn_x = self.landing_length / 2
        finish_x = self.length - spawn_x
        anchors = list(self.spawn_locations or ((spawn_x, 0.0, 0.0),))

        def spawn_frame(ax: float, ay: float) -> tuple[float, int]:
            section = int(np.searchsorted(x, ax, side="right"))
            branch = int(ay < np.interp(ax, x, y)) if np.interp(ax, x, gap) > 0 else -1
            heading_y = y if branch == -1 else route_y[branch]
            return float(np.arctan2(
                heading_y[section] - heading_y[section - 1], x[section] - x[section - 1],
            )), branch

        for ax, ay, az in anchors:
            ground = _tread_height(steps, ax, ay)
            if not (0 < ax < finish_x and ground is not None and abs(az - ground) <= 1e-5):
                raise ValueError("Hiking spawn anchors must lie on a walkable tread before the finish")

        occupied = ()
        if self.rock_count or self.root_count:
            obstacle_sections = [(start + 0.65, stair_end - 0.45)]
            if self.fork_length:
                obstacle_sections.append((merge + 0.75, end - 0.35))
            exclusions = flights.copy()
            if corner is not None:
                exclusions.append((corner - 0.4, corner + 0.4))
            if ledge is not None:
                exclusions.append(ledge)
            occupied = self._add_obstacles(
                builder, rng, x, y, outer_half_width, steps, exclusions, obstacle_sections, anchors,
            )

        if not self.spawn_locations:
            stations = set(np.arange(spawn_x + self.spawn_spacing, finish_x - 1.2, self.spawn_spacing))
            for entry, departure in flights:
                stations.update((entry - 0.75, departure + 0.75))
            if corner is not None:
                stations.add(corner - 0.75)
            if ledge is not None:
                stations.add(ledge[1] + 0.65)
            if self.fork_length:
                stations.add((split + merge) / 2)
            offsets = ((0.0, 0.0), (-0.38, -0.25), (-0.38, 0.25), (0.38, -0.25), (0.38, 0.25))
            for ax in sorted(stations):
                if not spawn_x + 0.6 < ax < finish_x - 1.2:
                    continue
                if any(abs(ax - at) < 0.65 for at in (*risers, *occupied)):
                    continue
                if corner is not None and abs(ax - corner) < 0.55:
                    continue
                paths = route_y if np.interp(ax, x, gap) > 0 else (y,)
                for path in paths:
                    ay = float(np.interp(ax, x, path))
                    heading, _ = spawn_frame(ax, ay)
                    c, s = np.cos(heading), np.sin(heading)
                    support = [
                        _tread_height(steps, ax + c * forward - s * lateral, ay + s * forward + c * lateral)
                        for forward, lateral in offsets
                    ]
                    if any(z is None for z in support) or max(support) - min(support) > 0.13:
                        continue
                    if any(abs(ax - px) < 0.5 and abs(ay - py) < 0.5 for px, py, _ in anchors):
                        continue
                    anchors.append((float(ax), ay, support[0]))

        headings, branches = zip(*(spawn_frame(ax, ay) for ax, ay, _ in anchors), strict=True)
        track = HikingTrack(
            tuple(x), tuple(y), tuple(outer_half_width), tuple(gap / 2),
            tuple(tuple(route) for route in route_y), tuple(tuple(route) for route in route_distance),
            tuple(risers), headings, branches, finish_x, corner, ledge,
        )
        return Terrain(spawn_locations=tuple(anchors), meta={"hiking_track": track})

    def _add_obstacles(
        self, builder: newton.ModelBuilder, rng: np.random.Generator,
        x: np.ndarray, y: np.ndarray, half_width: np.ndarray, treads: np.ndarray,
        exclusions: list[tuple[float, float]], sections: list[tuple[float, float]],
        anchors: list[tuple[float, float, float]],
    ) -> tuple[float, ...]:
        """Place sparse obstacles against one edge, clear of landings, stairs, and junctions."""
        slots = [
            at
            for start, end in sections
            for at in np.arange(start, end, 0.65)
            if not any(left - 0.35 < at < right + 0.35 for left, right in exclusions)
            and not any(abs(at - ax) < 0.8 for ax, _, _ in anchors)
        ]
        count = self.rock_count + self.root_count
        if len(slots) < count:
            raise ValueError("Reduce obstacle counts or lengthen the trail to leave clear footholds")
        occupied = tuple(rng.choice(slots, size=count, replace=False).tolist())
        for i, at in enumerate(occupied):
            center = np.interp(at, x, y)
            half = np.interp(at, x, half_width)
            size = min(1.0, half / 0.55)
            side = rng.choice((-1.0, 1.0))
            if i < self.rock_count:
                lateral = center + side * half * rng.uniform(0.52, 0.64)
                ground = _tread_height(treads, at, lateral)
                angles = np.arange(7) * (2 * np.pi / 7) + rng.uniform(0.0, 2 * np.pi)
                radius = size * rng.uniform(0.10, 0.17, 7)
                points = [(r * np.cos(a), r * np.sin(a), rng.uniform(-0.06, -0.025)) for r, a in zip(radius, angles, strict=True)]
                points.extend(((0.02, 0.01, rng.uniform(0.09, 0.14)), (0.0, 0.0, -0.10)))
                faces = [(j, (j + 1) % 7, 7) for j in range(7)]
                faces.extend(((j + 1) % 7, j, 8) for j in range(7))
                rock = newton.Mesh(
                    np.asarray(points, dtype=np.float32), np.asarray(faces, dtype=np.int32).ravel(),
                    compute_inertia=False,
                )
                builder.add_shape_convex_hull(
                    body=-1, mesh=rock, xform=wp.transform((at, lateral, ground), wp.quat_identity()),
                    color=(0.42, 0.43, 0.42), label=f"hiking_rock_{i}",
                )
            else:
                knots = []
                for px, offset in zip((at - 0.16, at - 0.02, at + 0.12), (0.90, 0.53, 0.20), strict=True):
                    py = np.interp(px, x, y) + side * np.interp(px, x, half_width) * offset
                    ground = _tread_height(treads, px, py)
                    knots.append(np.array((px, py, ground - 0.012)))
                for j, (a, b) in enumerate(zip(knots[:-1], knots[1:], strict=True)):
                    tangent = b - a
                    length = float(np.linalg.norm(tangent))
                    rotation = wp.quat_between_vectors(wp.vec3(0, 0, 1), wp.vec3(*(tangent / length)))
                    builder.add_shape_capsule(
                        body=-1, xform=wp.transform(tuple((a + b) / 2), rotation),
                        radius=size * (0.065 - 0.016 * j), half_height=length / 2,
                        color=(0.28, 0.17, 0.095), label=f"hiking_root_{i - self.rock_count}_{j}",
                    )
        return occupied


def _ramp_distance(distance: np.ndarray, length: float) -> np.ndarray:
    """Integral of a smoothstep ramp from zero to unit slope."""
    t = np.clip(distance / length, 0.0, 1.0)
    return length * t**3 * (1.0 - 0.5 * t) + np.maximum(distance - length, 0.0)


def _tread_height(treads: np.ndarray, x: float, y: float) -> float | None:
    """Interpolate the same triangles used by collision when placing static features."""
    a, b, c = treads.transpose(1, 0, 2)
    u, v = b - a, c - a
    denom = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    dx, dy = x - a[:, 0], y - a[:, 1]
    s = (dx * v[:, 1] - dy * v[:, 0]) / denom
    t = (u[:, 0] * dy - u[:, 1] * dx) / denom
    hit = (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6)
    if hit.any():
        return float(np.max(a[hit, 2] + s[hit] * u[hit, 2] + t[hit] * v[hit, 2]))
    return None
