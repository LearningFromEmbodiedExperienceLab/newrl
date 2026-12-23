"""Terrain configuration and geometry builders."""

from .core import (
    BorderConfig,
    FlatMeshTerrainConfig,
    GeneratedTerrainConfig,
    MeshTerrainConfig,
    PlaneTerrainConfig,
    ReconstructedTerrainConfig,
    ScalarOrRange,
    TerrainMesh,
    flat_ground_mesh,
    lerp_param,
    merge_meshes,
    static_terrain_warp_mesh,
    warp_mesh,
)
from .heightfields import HfPyramidSlope, HfRandomUniform, HfWave
from .hiking import HikingTrackTerrainConfig
from .indoor import IndoorTerrainConfig
from .office import OfficeTerrainConfig
from .primitives import BoxFlat, BoxGrid, BoxSpread, BoxStairs, BoxSteppingStones

__all__ = [
    "BorderConfig",
    "BoxFlat",
    "BoxGrid",
    "BoxSpread",
    "BoxStairs",
    "BoxSteppingStones",
    "FlatMeshTerrainConfig",
    "GeneratedTerrainConfig",
    "HfPyramidSlope",
    "HfRandomUniform",
    "HfWave",
    "HikingTrackTerrainConfig",
    "IndoorTerrainConfig",
    "MeshTerrainConfig",
    "OfficeTerrainConfig",
    "PlaneTerrainConfig",
    "ReconstructedTerrainConfig",
    "ScalarOrRange",
    "TerrainMesh",
    "flat_ground_mesh",
    "lerp_param",
    "merge_meshes",
    "static_terrain_warp_mesh",
    "warp_mesh",
]
