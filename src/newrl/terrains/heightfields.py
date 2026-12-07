"""Heightfield sub-terrain tiles."""

from dataclasses import dataclass
from math import ceil, isfinite

import newton
import numpy as np
import warp as wp

from .core import TerrainMesh, ScalarOrRange, _validate_param, lerp_param


def _fade_pad_and_rim(
    heights: np.ndarray, axis: np.ndarray, size: float, spawn_pad_width: float, fade: float
) -> np.ndarray:
    radius = np.maximum.outer(np.abs(axis), np.abs(axis))
    pad_edge = spawn_pad_width / 2 + size / (len(axis) - 1)
    heights = heights * np.clip((radius - pad_edge) / fade, 0.0, 1.0)
    return heights * np.clip((size / 2 - radius) / fade, 0.0, 1.0)


def _place_heightfield(
    builder: newton.ModelBuilder,
    mesh: TerrainMesh,
    *,
    center: tuple[float, float],
    heights: np.ndarray,
    half: float,
    gap: float,
    label: str,
) -> None:
    count = heights.shape[0]
    shape_cfg = builder.default_shape_cfg.copy()
    shape_cfg.gap = gap
    builder.add_shape_heightfield(
        xform=wp.transform((*center, 0.0), wp.quat_identity()),
        heightfield=newton.Heightfield(heights, count, count, hx=half, hy=half),
        cfg=shape_cfg,
        label=label,
    )
    mesh.add_heightfield(center, heights, half)


@dataclass(frozen=True)
class HfRandomUniform:
    """Interpolated uniform noise with a flat spawn pad and level edges."""

    amplitude: ScalarOrRange = 0.06
    sample_spacing: float = 0.1
    noise_spacing: float = 0.45
    gap: float = 0.01

    def __post_init__(self) -> None:
        if not isfinite(self.gap) or self.gap < 0:
            raise ValueError("Heightfield gap must be finite and non-negative")
        _validate_param(self.amplitude, "Heightfield amplitude")
        if not 0.0 < self.sample_spacing <= self.noise_spacing < float("inf"):
            raise ValueError("Spacings must satisfy 0 < sample_spacing <= noise_spacing")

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
        amplitude = lerp_param(self.amplitude, difficulty)
        half = size / 2
        count = ceil(size / self.sample_spacing) + 1
        axis = np.linspace(-half, half, count)
        noise_count = ceil(size / self.noise_spacing) + 1
        noise_axis = np.linspace(-half, half, noise_count)
        noise = rng.uniform(-amplitude, amplitude, (noise_count, noise_count))
        along_x = np.stack([np.interp(axis, noise_axis, row) for row in noise])
        heights = np.stack(
            [np.interp(axis, noise_axis, col) for col in along_x.T], axis=1
        )
        heights = _fade_pad_and_rim(
            heights, axis, size, spawn_pad_width, self.noise_spacing
        )
        mesh = TerrainMesh()
        _place_heightfield(
            builder, mesh, center=center, heights=heights, half=half, gap=self.gap,
            label=label,
        )
        return 0.0, mesh.to_mesh()


@dataclass(frozen=True)
class HfPyramidSlope:
    """Heightfield pyramid with level edges and a flat central platform."""

    slope: ScalarOrRange = 0.25
    sample_spacing: float = 0.1
    inverted: bool = False
    gap: float = 0.01

    def __post_init__(self) -> None:
        if not isfinite(self.gap) or self.gap < 0:
            raise ValueError("Heightfield gap must be finite and non-negative")
        _validate_param(self.slope, "Slope")
        if not isfinite(self.sample_spacing) or self.sample_spacing <= 0:
            raise ValueError("Sample spacing must be finite and positive")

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
        del rng
        slope = lerp_param(self.slope, difficulty)
        half = size / 2
        count = ceil(size / self.sample_spacing) + 1
        axis = np.linspace(-half, half, count)
        radius = np.maximum.outer(np.abs(axis), np.abs(axis))
        pad_edge = min(half, spawn_pad_width / 2 + size / (count - 1))
        height = slope * (half - pad_edge)
        heights = slope * np.minimum(half - radius, half - pad_edge)
        if self.inverted:
            heights = -heights
            height = -height
        mesh = TerrainMesh()
        _place_heightfield(
            builder, mesh, center=center, heights=heights, half=half, gap=self.gap,
            label=label,
        )
        return height, mesh.to_mesh()


@dataclass(frozen=True)
class HfWave:
    """Sinusoidal heightfield with a flat spawn pad and level edges."""

    amplitude: ScalarOrRange = 0.12
    num_waves: int = 4
    sample_spacing: float = 0.1
    gap: float = 0.01

    def __post_init__(self) -> None:
        if not isfinite(self.gap) or self.gap < 0:
            raise ValueError("Heightfield gap must be finite and non-negative")
        _validate_param(self.amplitude, "Wave amplitude")
        if self.num_waves < 1:
            raise ValueError("num_waves must be a positive integer")
        if not isfinite(self.sample_spacing) or self.sample_spacing <= 0:
            raise ValueError("Sample spacing must be finite and positive")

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
        del rng
        amplitude = lerp_param(self.amplitude, difficulty)
        half = size / 2
        count = ceil(size / self.sample_spacing) + 1
        axis = np.linspace(-half, half, count)
        wave = 2.0 * np.pi * self.num_waves / size
        heights = amplitude * (
            np.sin(wave * axis)[:, None] + np.cos(wave * axis)[None, :]
        )
        heights = _fade_pad_and_rim(
            heights, axis, size, spawn_pad_width, self.sample_spacing * 4
        )
        mesh = TerrainMesh()
        _place_heightfield(
            builder, mesh, center=center, heights=heights, half=half, gap=self.gap,
            label=label,
        )
        return 0.0, mesh.to_mesh()
