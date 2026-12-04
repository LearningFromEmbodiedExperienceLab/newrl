"""Box sub-terrain tiles."""

from dataclasses import dataclass
from math import isfinite

import newton
import numpy as np

from .core import TerrainMesh, ScalarOrRange, _validate_param, add_terrain_box, lerp_param

_PIT_THICKNESS = 0.1


def _add_ground_box(
    builder: newton.ModelBuilder,
    mesh: TerrainMesh,
    x: float,
    y: float,
    hx: float,
    hy: float,
    top: float,
    label: str,
) -> None:
    add_terrain_box(builder, mesh, x, y, hx, hy, top, min(-0.25, top - 0.25), label)


def _add_stair_frame(
    builder: newton.ModelBuilder,
    mesh: TerrainMesh,
    x: float,
    y: float,
    outer: float,
    inner: float,
    top: float,
    label: str,
    *,
    holes: bool = False,
    pad_half: float = 0.0,
    bottom: float | None = None,
) -> None:
    tread_half = (outer - inner) / 2
    offset = (outer + inner) / 2
    long_half = pad_half if holes else outer
    short_half = pad_half if holes else inner
    for side, (dx, dy, hx, hy) in enumerate(
        (
            (-offset, 0.0, tread_half, long_half),
            (offset, 0.0, tread_half, long_half),
            (0.0, -offset, short_half, tread_half),
            (0.0, offset, short_half, tread_half),
        )
    ):
        if bottom is None:
            _add_ground_box(builder, mesh, x + dx, y + dy, hx, hy, top, f"{label}_{side}")
        else:
            add_terrain_box(
                builder, mesh, x + dx, y + dy, hx, hy, top, bottom, f"{label}_{side}"
            )


@dataclass(frozen=True)
class BoxFlat:
    """Finite box slab with its upper surface at ground level."""

    def build(
        self,
        builder: newton.ModelBuilder,
        *,
        center: tuple[float, float],
        size: float,
        spawn_pad_width: float,
        rng: np.random.Generator,
        difficulty: float,
        label: str,
    ) -> tuple[float, newton.Mesh]:
        del rng, difficulty, spawn_pad_width
        mesh = TerrainMesh()
        _add_ground_box(builder, mesh, *center, size / 2, size / 2, 0.0, label)
        return 0.0, mesh.to_mesh()


@dataclass(frozen=True)
class BoxStairs:
    """Pyramid stairs. Invert, punch holes, use thin treads, or sample risers."""

    step_height: ScalarOrRange = 0.10
    step_width: ScalarOrRange = 0.40
    inverted: bool = False
    holes: bool = False
    thickness: float | None = None
    random_risers: bool = False
    floor_depth: float = 1.0

    def __post_init__(self) -> None:
        _validate_param(self.step_height, "step_height")
        _validate_param(self.step_width, "step_width", positive=True)
        if self.thickness is not None and not 0.0 < self.thickness < float("inf"):
            raise ValueError("thickness must be positive and finite")
        if self.random_risers and not isinstance(self.step_height, tuple):
            raise ValueError("random_risers requires a (low, high) step_height range")
        if not 0.0 < self.floor_depth < float("inf"):
            raise ValueError("floor_depth must be finite and positive")

    def build(
        self,
        builder: newton.ModelBuilder,
        *,
        center: tuple[float, float],
        size: float,
        spawn_pad_width: float,
        rng: np.random.Generator,
        difficulty: float,
        label: str,
    ) -> tuple[float, newton.Mesh]:
        x, y = center
        half = size / 2
        mesh = TerrainMesh()
        open_treads = self.thickness is not None
        step_width = lerp_param(
            self.step_width, 1.0 - difficulty if open_treads else difficulty
        )
        levels = int((size - spawn_pad_width) / (2 * step_width))
        if not levels:
            raise ValueError("Tile needs room for a tread outside the spawn pad")
        sign = -1.0 if self.inverted else 1.0
        pad_half = spawn_pad_width / 2
        start = 0 if self.inverted or not open_treads else 1
        top = 0.0
        scale = 0.5 + 0.5 * difficulty
        for level in range(levels):
            outer = half - level * step_width
            inner = outer - step_width
            if self.random_risers:
                low, high = self.step_height
                top = sign * (abs(top) + float(rng.uniform(low, high)) * scale)
            else:
                step_height = lerp_param(self.step_height, difficulty)
                top = sign * (level + start) * step_height
            bottom = None if self.thickness is None else top - self.thickness
            _add_stair_frame(
                builder,
                mesh,
                x,
                y,
                outer,
                inner,
                top,
                f"{label}_{level}",
                holes=self.holes,
                pad_half=pad_half,
                bottom=bottom,
            )
        if not self.random_risers:
            top = sign * (levels + start) * lerp_param(self.step_height, difficulty)
        platform_half = half - levels * step_width
        if self.thickness is None:
            _add_ground_box(
                builder, mesh, x, y, platform_half, platform_half, top, f"{label}_pad"
            )
        else:
            add_terrain_box(
                builder, mesh, x, y, platform_half, platform_half, top,
                top - self.thickness, f"{label}_pad",
            )
        if self.holes or open_treads:
            floor_top = min(-self.floor_depth, top - _PIT_THICKNESS)
            add_terrain_box(
                builder, mesh, x, y, half, half, floor_top,
                floor_top - _PIT_THICKNESS, f"{label}_pit",
            )
        return top, mesh.to_mesh()


@dataclass(frozen=True)
class BoxSpread:
    """Yawed boxes scattered on a level floor, leaving a clear spawn pad."""

    num_boxes: int = 80
    width_range: tuple[float, float] = (0.1, 1.0)
    length_range: tuple[float, float] = (0.1, 2.0)
    height_range: tuple[float, float] = (0.05, 0.3)
    yaw_range: tuple[float, float] = (0.0, 2.0 * np.pi)

    def __post_init__(self) -> None:
        if self.num_boxes < 1:
            raise ValueError("num_boxes must be positive")
        for name, bounds in (
            ("width_range", self.width_range),
            ("length_range", self.length_range),
            ("height_range", self.height_range),
        ):
            if not 0 < bounds[0] <= bounds[1] < float("inf"):
                raise ValueError(f"{name} must be finite, positive, and ordered")
        if not isfinite(self.yaw_range[0]) or not isfinite(self.yaw_range[1]):
            raise ValueError("yaw_range must be finite")

    def build(
        self,
        builder: newton.ModelBuilder,
        *,
        center: tuple[float, float],
        size: float,
        spawn_pad_width: float,
        rng: np.random.Generator,
        difficulty: float,
        label: str,
    ) -> tuple[float, newton.Mesh]:
        half = size / 2
        pad = spawn_pad_width / 2
        mesh = TerrainMesh()
        _add_ground_box(builder, mesh, *center, half, half, 0.0, f"{label}_floor")
        count = max(1, int(self.num_boxes * (0.5 + 0.5 * difficulty)))
        for index in range(count):
            hx = 0.5 * float(rng.uniform(*self.width_range))
            hy = 0.5 * float(rng.uniform(*self.length_range))
            height = float(rng.uniform(*self.height_range)) * (0.2 + 0.8 * difficulty)
            x = center[0] + float(rng.uniform(-(half - hx), half - hx))
            y = center[1] + float(rng.uniform(-(half - hy), half - hy))
            reach = (hx**2 + hy**2) ** 0.5
            if max(abs(x - center[0]), abs(y - center[1])) < pad + reach:
                continue
            add_terrain_box(
                builder,
                mesh,
                x,
                y,
                hx,
                hy,
                height,
                0.0,
                f"{label}_{index}",
                yaw=float(rng.uniform(*self.yaw_range)),
            )
        return 0.0, mesh.to_mesh()


@dataclass(frozen=True)
class BoxGrid:
    """Square cells of random height. Optional tilt and a pit under the grid."""

    cell_width: float = 0.8
    height_range: tuple[float, float] = (0.0, 0.20)
    tilt_range: float = 0.0
    floor_depth: float = 0.0

    def __post_init__(self) -> None:
        if not 0 < self.cell_width < float("inf"):
            raise ValueError("cell_width must be finite and positive")
        if not 0 <= self.height_range[0] <= self.height_range[1] < float("inf"):
            raise ValueError("height_range must be a finite ordered pair")
        for name, value in (("tilt_range", self.tilt_range), ("floor_depth", self.floor_depth)):
            if not 0 <= value < float("inf"):
                raise ValueError(f"{name} must be finite and non-negative")

    def build(
        self,
        builder: newton.ModelBuilder,
        *,
        center: tuple[float, float],
        size: float,
        spawn_pad_width: float,
        rng: np.random.Generator,
        difficulty: float,
        label: str,
    ) -> tuple[float, newton.Mesh]:
        count = int(size // self.cell_width)
        if count < 2:
            raise ValueError("Tile must fit at least two grid cells per axis")
        pitch = size / count
        half = pitch / 2
        coords = (np.arange(count) - (count - 1) / 2) * pitch
        pad = spawn_pad_width / 2
        mesh = TerrainMesh()
        pit = self.floor_depth > 0
        if pit:
            add_terrain_box(
                builder, mesh, *center, size / 2, size / 2, -self.floor_depth,
                -self.floor_depth - _PIT_THICKNESS, f"{label}_pit",
            )
            add_terrain_box(
                builder, mesh, *center, pad, pad, 0.0, -self.floor_depth, f"{label}_pad"
            )
        else:
            _add_ground_box(builder, mesh, *center, pad, pad, 0.0, f"{label}_pad")
        max_tilt = self.tilt_range * difficulty
        low, high = (
            lerp_param((0.0, bound), difficulty) for bound in self.height_range
        )
        span = (self.height_range[1] - self.height_range[0]) * difficulty
        for ix, dx in enumerate(coords):
            for iy, dy in enumerate(coords):
                if max(abs(dx), abs(dy)) < pad + half:
                    continue
                if self.tilt_range:
                    top = float(rng.uniform(-span / 2, span / 2))
                else:
                    top = float(rng.uniform(low, high))
                bottom = -self.floor_depth if pit else min(-0.25, top - 0.25)
                add_terrain_box(
                    builder,
                    mesh,
                    center[0] + float(dx),
                    center[1] + float(dy),
                    half,
                    half,
                    top,
                    bottom,
                    f"{label}_{ix}_{iy}",
                    tilt_x=float(rng.uniform(-max_tilt, max_tilt)) if max_tilt else 0.0,
                    tilt_y=float(rng.uniform(-max_tilt, max_tilt)) if max_tilt else 0.0,
                )
        return 0.0, mesh.to_mesh()


@dataclass(frozen=True)
class BoxSteppingStones:
    """Separated platforms. ``floor_depth > 0`` places stones over a pit."""

    stone_size: float | tuple[float, float] = 0.55
    gap: float = 0.20
    height_range: tuple[float, float] = (0.0, 0.15)
    floor_depth: float = 0.0
    height_variation: float = 0.0
    size_variation: float = 0.0
    displacement: float = 0.0
    stone_height: float = 0.0

    def __post_init__(self) -> None:
        size = self.stone_size if isinstance(self.stone_size, tuple) else (self.stone_size, self.stone_size)
        if not 0 < size[0] <= size[1] < float("inf"):
            raise ValueError("stone_size must be positive and ordered")
        if not 0 <= self.gap < float("inf"):
            raise ValueError("gap must be finite and non-negative")
        if not 0 <= self.height_range[0] <= self.height_range[1] < float("inf"):
            raise ValueError("Stone heights must be finite, non-negative, and ordered")
        for name, value in (
            ("height_variation", self.height_variation),
            ("size_variation", self.size_variation),
            ("displacement", self.displacement),
            ("floor_depth", self.floor_depth),
        ):
            if not 0 <= value < float("inf"):
                raise ValueError(f"{name} must be finite and non-negative")
        if not isfinite(self.stone_height):
            raise ValueError("stone_height must be finite")

    def build(
        self,
        builder: newton.ModelBuilder,
        *,
        center: tuple[float, float],
        size: float,
        spawn_pad_width: float,
        rng: np.random.Generator,
        difficulty: float,
        label: str,
    ) -> tuple[float, newton.Mesh]:
        mesh = TerrainMesh()
        if isinstance(self.stone_size, tuple):
            small, large = self.stone_size
        else:
            small = large = self.stone_size
        avg = large - difficulty * (large - small)
        pitch = large + self.gap
        count = max(2, int(size // pitch))
        if count < 2:
            raise ValueError("Tile must fit at least two stepping stones per axis")
        coords = (np.arange(count) - (count - 1) / 2) * (size / count if self.floor_depth else pitch)
        pad = spawn_pad_width / 2
        pit = self.floor_depth > 0
        if pit:
            add_terrain_box(
                builder, mesh, *center, size / 2, size / 2, -self.floor_depth,
                -self.floor_depth - _PIT_THICKNESS, f"{label}_pit",
            )
            add_terrain_box(
                builder, mesh, *center, pad, pad, self.stone_height, -self.floor_depth,
                f"{label}_pad",
            )
        else:
            _add_ground_box(builder, mesh, *center, pad, pad, 0.0, f"{label}_pad")
        size_jitter = self.size_variation * difficulty
        shift = self.displacement * difficulty
        height_jitter = self.height_variation * difficulty
        low, high = (lerp_param((0.0, bound), difficulty) for bound in self.height_range)
        for ix, dx in enumerate(coords):
            for iy, dy in enumerate(coords):
                px = float(dx) + float(rng.uniform(-shift, shift))
                py = float(dy) + float(rng.uniform(-shift, shift))
                half = avg / 2
                if max(abs(px), abs(py)) < pad + half:
                    continue
                hx = 0.5 * max(0.05, avg + float(rng.uniform(-size_jitter, size_jitter)))
                hy = 0.5 * max(0.05, avg + float(rng.uniform(-size_jitter, size_jitter)))
                if pit and (abs(px) + hx > size / 2 or abs(py) + hy > size / 2):
                    continue
                if pit:
                    top = self.stone_height + float(rng.uniform(-height_jitter, height_jitter))
                    add_terrain_box(
                        builder, mesh, center[0] + px, center[1] + py, hx, hy, top,
                        -self.floor_depth, f"{label}_{ix}_{iy}",
                    )
                else:
                    top = float(rng.uniform(low, high))
                    _add_ground_box(
                        builder, mesh, center[0] + float(dx), center[1] + float(dy),
                        half, half, top, f"{label}_{ix}_{iy}",
                    )
        if not pit:
            add_terrain_box(
                builder, mesh, *center, size / 2, size / 2, -1.0,
                -1.0 - _PIT_THICKNESS, f"{label}_pit",
            )
        return (self.stone_height if pit else 0.0), mesh.to_mesh()
