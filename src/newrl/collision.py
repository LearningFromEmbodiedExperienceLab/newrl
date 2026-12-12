"""Contact-detection backends, selected with ``task.collision=<preset>``.

Each config owns the settings its backend needs for a scene and builds the
detector. ``build`` returns the object the environment calls every physics
substep, or ``None`` when the solver detects contacts itself.
"""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import newton

from .terrain_collision import CACHE_SKIN, MAX_CACHED_FACES, HybridTerrainCollision
from .utils.config import cs

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass(frozen=True)
class NewtonCollisionConfig:
    """Newton's ``CollisionPipeline`` for every shape pair (the default)."""

    def build(self, scene: "Scene", *, deterministic: bool) -> newton.CollisionPipeline:
        return newton.CollisionPipeline(scene.model, deterministic=deterministic)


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


CollisionConfig = NewtonCollisionConfig | MujocoCollisionConfig | NewrlCollisionConfig

cs.store("newton", NewtonCollisionConfig, group="collision")
cs.store("mujoco", MujocoCollisionConfig, group="collision")
cs.store("newrl", NewrlCollisionConfig, group="collision")
