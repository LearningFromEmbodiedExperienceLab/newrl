"""Terrain construction and spawn contracts."""

from dataclasses import dataclass, field
from math import isfinite
from typing import Protocol

import newton
import numpy as np

SpawnLocations = tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class Terrain:
    """Built terrain data available to MDPs in world coordinates."""

    spawn_locations: SpawnLocations = ()
    meta: dict[str, object] = field(default_factory=dict)
    # Global builder shape IDs, for filtering solved terrain contacts.
    shape_groups: dict[str, tuple[int, ...]] = field(default_factory=dict)
    tile_origins: SpawnLocations = ()
    mesh: newton.Mesh | None = field(default=None, compare=False, repr=False)


# Default contact stiffness and damping of terrain shapes, also used for builder-callback terrain.
TERRAIN_CONTACT_STIFFNESS = 1.0e3
TERRAIN_CONTACT_DAMPING = 1.0e2


@dataclass(frozen=True, kw_only=True)
class TerrainConfig:
    """Spawn locations are world-space ground anchors in meters.

    The MDP may sample an anchor and add it to the nominal root translation.
    Coordinates refer to the shared terrain seen by each Newton world.
    ``contact_stiffness`` and ``contact_damping`` are the terrain shapes'
    Newton ``ke`` / ``kd``. MuJoCo uses them for a pair only when that geom's
    priority wins mixing; legged robots set higher priority and raw ``solref``,
    so standing contacts follow the foot, not these fields. See
    ``newrl.core.robots`` and ``docs/simulation.md``.
    """

    spawn_locations: SpawnLocations = ()
    contact_stiffness: float = TERRAIN_CONTACT_STIFFNESS
    contact_damping: float = TERRAIN_CONTACT_DAMPING

    def __post_init__(self) -> None:
        if not all(isfinite(value) and value >= 0 for value in (self.contact_stiffness, self.contact_damping)):
            raise ValueError("Terrain contact stiffness and damping must be finite and nonnegative")
        for location in self.spawn_locations:
            if len(location) != 3 or not all(isfinite(value) for value in location):
                raise ValueError("Spawn locations must contain finite XYZ coordinates")

    def build(self, builder: newton.ModelBuilder) -> Terrain | SpawnLocations | None:
        """Add static shapes and optionally return terrain data or spawn anchors."""
        raise NotImplementedError


class TerrainTile(Protocol):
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
        """Add collision and return the center height and a world-space scan mesh."""
        ...
