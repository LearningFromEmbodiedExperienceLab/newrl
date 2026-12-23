"""Static interiors cooked by tools/interiors."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import override

import newton
import numpy as np

from newrl.core.terrain import Terrain, TerrainConfig
from .core import MeshTerrainConfig


@dataclass(frozen=True, kw_only=True)
class IndoorTerrainConfig(TerrainConfig):
    directory: str

    @property
    def surface(self) -> Path:
        return Path(self.directory) / "optix" / "surface.npz"

    @override
    def build(self, builder: newton.ModelBuilder) -> Terrain:
        root = Path(self.directory)
        navigation = root / "navigation.npz"
        anchors = self.spawn_locations
        if not anchors:
            with np.load(navigation) as graph:
                point = graph["xyz"][graph["clearance"].argmax()]
                anchors = (tuple(map(float, point)),)
        terrain = MeshTerrainConfig(source=root / "collision.ply", spawn_locations=anchors).build(builder)
        return replace(terrain, meta={"surface": self.surface, "navigation": navigation})
