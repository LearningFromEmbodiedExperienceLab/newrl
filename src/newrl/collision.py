"""Contact-detection backends, selected with ``task.collision=<preset>``.

Each config owns the settings its backend needs for a scene and builds the
detector. ``build`` returns the object the environment calls every physics
substep, or ``None`` when the solver detects contacts itself.
"""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import newton
import warp as wp

from .box_bvh import BoxCollision
from .solver_adapters import SteelSimConfig
from .terrain_collision import CACHE_SKIN, MAX_CACHED_FACES, HybridTerrainCollision
from .terrain_grid import TerrainGridCollision
from .utils.config import cs

if TYPE_CHECKING:
    from newrl.core.scene import Scene


def _matching(scene: "Scene"):
    solver = scene.config.solver
    return "latest" if isinstance(solver, SteelSimConfig) and solver.contact_warmstart else "disabled"


@dataclass(frozen=True)
class NewtonCollisionConfig:
    """Newton's ``CollisionPipeline`` for every shape pair (the default)."""

    def build(self, scene: "Scene", *, deterministic: bool) -> newton.CollisionPipeline:
        return newton.CollisionPipeline(
            scene.model,
            deterministic=wp.DeterministicMode.RUN_TO_RUN if deterministic else wp.DeterministicMode.NOT_GUARANTEED,
            contact_matching=_matching(scene),
        )


@dataclass(frozen=True)
class MujocoCollisionConfig:
    """MuJoCo Warp's built-in detector; requires the MuJoCo solver."""

    # Rounded wheels become meshes with this many segments, since MuJoCo has no
    # rounded-cylinder primitive.
    wheel_mesh_segments: int = 32

    def __post_init__(self) -> None:
        if self.wheel_mesh_segments < 3:
            raise ValueError("wheel_mesh_segments must be at least 3")

    def build(self, scene: "Scene", *, deterministic: bool) -> None:
        return None


@dataclass(frozen=True)
class NewrlCollisionConfig:
    """Custom primitive–terrain mesh and rounded-wheel–plane colliders.

    Remaining shape pairs go to Newton's pipeline. The face cache settings are
    scene-specific: dense terrain meshes may need more cached faces, and a
    larger skin trades query cost for fewer cache refreshes.
    """

    # Candidate terrain faces cached per primitive query.
    max_cached_faces: int = MAX_CACHED_FACES
    # Extra padding, in meters, of each cached query box.
    cache_skin: float = CACHE_SKIN

    def __post_init__(self) -> None:
        if self.max_cached_faces < 1 or not isfinite(self.cache_skin) or self.cache_skin < 0:
            raise ValueError("max_cached_faces must be positive and cache_skin finite and nonnegative")

    def build(self, scene: "Scene", *, deterministic: bool) -> HybridTerrainCollision:
        return HybridTerrainCollision(
            scene.model, scene.terrain_shapes, deterministic=deterministic,
            max_cached_faces=self.max_cached_faces, cache_skin=self.cache_skin,
        )


@dataclass(frozen=True)
class BoxBVHCollisionConfig:
    """Newton narrowphase with a shared static BVH for parkour boxes."""

    pairs_per_world: int = 256

    def __post_init__(self):
        if type(self.pairs_per_world) is not int or self.pairs_per_world < 1:
            raise ValueError("pairs_per_world must be a positive integer")

    def build(self, scene: "Scene", *, deterministic: bool) -> BoxCollision:
        return BoxCollision(scene, deterministic, self.pairs_per_world, _matching(scene))


@dataclass(frozen=True)
class TerrainGridCollisionConfig:
    """Newton contacts with a grid lookup of the triangles in one static terrain mesh.

    The scene merges the tiles of a generated terrain into that mesh.
    """

    # Edge length, in meters, of the ground squares that index the triangles.
    cell_size: float = 0.25
    # Contact buffer, pooled over all worlds.
    contacts_per_world: int = 192

    def __post_init__(self):
        if not isfinite(self.cell_size) or self.cell_size <= 0:
            raise ValueError("cell_size must be finite and positive")
        if type(self.contacts_per_world) is not int or self.contacts_per_world < 1:
            raise ValueError("contacts_per_world must be a positive integer")

    def build(self, scene: "Scene", *, deterministic: bool) -> TerrainGridCollision:
        return TerrainGridCollision(
            scene, deterministic, self.cell_size, self.contacts_per_world, _matching(scene),
        )


CollisionConfig = (
    NewtonCollisionConfig | MujocoCollisionConfig | NewrlCollisionConfig | BoxBVHCollisionConfig
    | TerrainGridCollisionConfig
)

cs.store("terrain_grid", TerrainGridCollisionConfig, group="collision")

cs.store("box_bvh", BoxBVHCollisionConfig, group="collision")

cs.store("newton", NewtonCollisionConfig, group="collision")
cs.store("mujoco", MujocoCollisionConfig, group="collision")
cs.store("newrl", NewrlCollisionConfig, group="collision")
