"""Static terrain geometry and optional spawn anchors for each replicated world."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import override, Protocol

import newton
import numpy as np
import warp as wp
from newton._src.utils.mesh import load_meshes_from_file

SpawnLocations = tuple[tuple[float, float, float], ...]
ScalarOrRange = float | tuple[float, float]


def lerp_param(value: ScalarOrRange, difficulty: float) -> float:
    """Return a scalar, or interpolate ``(low, high)`` by difficulty."""
    if isinstance(value, tuple):
        low, high = value
        return float(low + difficulty * (high - low))
    return float(value)


def _validate_param(
    value: ScalarOrRange,
    name: str,
    *,
    min_value: float = 0.0,
    positive: bool = False,
) -> None:
    if isinstance(value, tuple):
        if len(value) != 2 or not (value[0] <= value[1]):
            raise ValueError(f"{name} range must be an ordered (low, high) pair")
        values = value
    else:
        values = (value,)
    for item in values:
        if not isfinite(item) or item < min_value:
            raise ValueError(f"{name} must be finite and at least {min_value}")
        if positive and item <= min_value:
            raise ValueError(f"{name} must be greater than {min_value}")


@dataclass(frozen=True)
class Terrain:
    """Built terrain data available to MDPs in world coordinates."""

    spawn_locations: SpawnLocations = ()
    meta: dict[str, object] = field(default_factory=dict)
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
    ``newrl.assets.robots.config`` and ``docs/simulation.md``.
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


def _box_quat(yaw: float, tilt_x: float, tilt_y: float) -> wp.quat:
    quat = wp.quat_identity()
    if tilt_x:
        quat = wp.mul(wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), tilt_x), quat)
    if tilt_y:
        quat = wp.mul(wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), tilt_y), quat)
    if yaw:
        quat = wp.mul(wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw), quat)
    return quat


# Shared-vertex box: -Z, +Z, -Y, +Y, -X, +X, winding outward.
_BOX_FACES = np.array(
    (
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
    ),
    dtype=np.int32,
)


class TerrainMesh:
    """World-space triangle soup assembled while placing terrain primitives."""

    def __init__(self) -> None:
        self._vertices: list[np.ndarray] = []
        self._faces: list[np.ndarray] = []

    def add_box(
        self,
        x: float,
        y: float,
        hx: float,
        hy: float,
        top: float,
        bottom: float,
        *,
        yaw: float = 0.0,
        tilt_x: float = 0.0,
        tilt_y: float = 0.0,
    ) -> None:
        if top <= bottom or hx <= 0.0 or hy <= 0.0:
            return
        hz = (top - bottom) / 2
        points = np.array(
            (
                (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
                (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
            ),
            dtype=np.float32,
        )
        rotation = np.asarray(
            wp.quat_to_matrix(_box_quat(yaw, tilt_x, tilt_y)), dtype=np.float32
        ).reshape(3, 3)
        origin = np.array((x, y, (top + bottom) / 2), dtype=np.float32)
        self._append(points @ rotation.T + origin, _BOX_FACES)

    def add_heightfield(
        self, center: tuple[float, float], heights: np.ndarray, half: float
    ) -> None:
        grid = np.asarray(heights, dtype=np.float32)
        if grid.ndim != 2 or grid.shape[0] != grid.shape[1] or grid.shape[0] < 2:
            raise ValueError("Heightfield scan mesh needs a square grid of at least 2x2 samples")
        count = grid.shape[0]
        axis = np.linspace(-half, half, count, dtype=np.float32)
        xx, yy = np.meshgrid(axis, axis, indexing="xy")
        points = np.column_stack(
            (xx.ravel() + center[0], yy.ravel() + center[1], grid.ravel())
        )
        faces = []
        for row in range(count - 1):
            for col in range(count - 1):
                a = row * count + col
                b = a + 1
                c = a + count + 1
                d = a + count
                faces.append((a, b, c))
                faces.append((a, c, d))
        self._append(points, np.asarray(faces, dtype=np.int32))

    def _append(self, points: np.ndarray, faces: np.ndarray) -> None:
        self._faces.append(faces + sum(len(block) for block in self._vertices))
        self._vertices.append(points)

    def to_mesh(self) -> newton.Mesh:
        if not self._vertices:
            raise ValueError("Terrain scan mesh is empty")
        return newton.Mesh(
            np.concatenate(self._vertices),
            np.concatenate(self._faces).ravel(),
            compute_inertia=False,
        )


def merge_meshes(*meshes: newton.Mesh) -> newton.Mesh:
    """Concatenate world-space triangle meshes into one Newton mesh."""
    if not meshes or any(not isinstance(mesh, newton.Mesh) or not len(mesh.indices) for mesh in meshes):
        raise ValueError("merge_meshes requires at least one nonempty triangle mesh")
    if len(meshes) == 1:
        return meshes[0]
    vertices, faces = [], []
    for mesh in meshes:
        points = np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3)
        triangles = np.asarray(mesh.indices, dtype=np.int32).reshape(-1, 3)
        vertices.append(points)
        faces.append(triangles + sum(len(block) for block in vertices[:-1]))
    return newton.Mesh(
        np.concatenate(vertices), np.concatenate(faces).ravel(), compute_inertia=False,
    )


def add_terrain_box(
    builder: newton.ModelBuilder,
    mesh: TerrainMesh,
    x: float,
    y: float,
    hx: float,
    hy: float,
    top: float,
    bottom: float,
    label: str,
    *,
    yaw: float = 0.0,
    tilt_x: float = 0.0,
    tilt_y: float = 0.0,
) -> None:
    """Add a static box to the builder and the scan mesh."""
    if top <= bottom or hx <= 0.0 or hy <= 0.0:
        return
    quat = _box_quat(yaw, tilt_x, tilt_y)
    builder.add_shape_box(
        body=-1,
        xform=wp.transform((x, y, (top + bottom) / 2), quat),
        hx=hx,
        hy=hy,
        hz=(top - bottom) / 2,
        label=label,
    )
    mesh.add_box(x, y, hx, hy, top, bottom, yaw=yaw, tilt_x=tilt_x, tilt_y=tilt_y)


def warp_mesh(mesh: newton.Mesh, device: str) -> wp.Mesh:
    """Upload a world-space Newton triangle mesh for Warp queries."""
    return wp.Mesh(
        wp.array(np.asarray(mesh.vertices, dtype=np.float32).reshape(-1, 3), dtype=wp.vec3, device=device),
        wp.array(np.asarray(mesh.indices, dtype=np.int32).ravel(), dtype=int, device=device),
    )


def static_terrain_warp_mesh(
    model: newton.Model, terrain_shapes: Sequence[int]
) -> wp.Mesh | None:
    """World-space Warp mesh of static terrain triangles, or None when absent."""
    kinds = model.shape_type.numpy()
    bodies = model.shape_body.numpy()
    vertices, faces = [], []
    for index in terrain_shapes:
        if bodies[index] >= 0 or kinds[index] != newton.GeoType.MESH:
            continue
        pose = wp.transform(*model.shape_transform.numpy()[index].tolist())
        source = model.shape_source[index]
        scale = np.asarray(model.shape_scale.numpy()[index], dtype=np.float32)
        points = np.asarray(source.vertices, dtype=np.float32).reshape(-1, 3) * scale
        rotation = np.asarray(wp.quat_to_matrix(wp.transform_get_rotation(pose))).reshape(3, 3)
        points = points @ rotation.T + np.asarray(
            wp.transform_get_translation(pose), dtype=np.float32
        )
        triangles = np.asarray(source.indices, dtype=np.int32).reshape(-1, 3)
        if np.prod(scale) < 0:
            triangles = triangles[:, [0, 2, 1]]
        vertices.append(points)
        faces.append(triangles + sum(len(block) for block in vertices[:-1]))
    if not vertices:
        return None
    return wp.Mesh(
        wp.array(np.concatenate(vertices), dtype=wp.vec3, device=model.device),
        wp.array(np.concatenate(faces).ravel(), dtype=int, device=model.device),
    )


@dataclass(frozen=True)
class PlaneTerrainConfig(TerrainConfig):
    @override
    def build(self, builder: newton.ModelBuilder) -> None:
        builder.add_ground_plane()


@dataclass(frozen=True)
class MeshTerrainConfig(TerrainConfig):
    """Static mesh, file path, or factory called once when the scene is built."""

    source: newton.Mesh | Path | str | Callable[[], newton.Mesh]

    @override
    def build(self, builder: newton.ModelBuilder) -> Terrain:
        if isinstance(self.source, (str, Path)):
            meshes = load_meshes_from_file(
                str(self.source), maxhullvert=64, compute_inertia=False
            )
        else:
            mesh = self.source() if callable(self.source) else self.source
            meshes = [mesh]
        if not meshes or any(
            not isinstance(mesh, newton.Mesh) or not len(mesh.indices)
            for mesh in meshes
        ):
            raise ValueError(
                "Mesh terrain requires at least one nonempty Newton triangle mesh"
            )
        mesh = merge_meshes(*meshes)
        builder.add_shape_mesh(body=-1, mesh=mesh, label="ground_mesh")
        return Terrain(spawn_locations=self.spawn_locations, mesh=mesh)


@wp.kernel(enable_backward=False)
def _project_spawn_support(
    mesh: wp.uint64,
    origins: wp.array[wp.vec3],
    offsets: wp.array[wp.vec2],
    min_normal_z: float,
    max_drop: float,
    heights: wp.array2d[float],
) -> None:
    index, sample = wp.tid()
    origin = origins[index] + wp.vec3(offsets[sample][0], offsets[sample][1], 0.0)
    hit = wp.mesh_query_ray(mesh, origin, wp.vec3(0.0, 0.0, -1.0), max_drop)
    if hit.result and hit.normal[2] >= min_normal_z:
        heights[index, sample] = origin[2] - hit.t


@dataclass(frozen=True)
class ReconstructedTerrainConfig(TerrainConfig):
    """Load terrain.ply and terrain.json from a directory in a shared Z-up frame.

    Metadata origins are XYZ trajectory samples above the terrain, in meters.
    Support is sampled at the center and corners of a square around each origin.
    """

    directory: str = ""
    support_half_width: float = 0.45
    min_normal_z: float = 0.7
    max_height_span: float = 0.22
    max_drop: float = 2.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not all(
            isfinite(value) and value > 0
            for value in (self.support_half_width, self.max_height_span, self.max_drop)
        ):
            raise ValueError("Support half-width, height span, and drop must be finite and positive")
        if not 0 < self.min_normal_z <= 1:
            raise ValueError("Minimum support normal Z must be in (0, 1]")

    @override
    def build(self, builder: newton.ModelBuilder) -> Terrain:
        if not self.directory:
            raise ValueError("Set the reconstructed terrain directory")
        directory = Path(self.directory).expanduser()
        source = directory / "terrain.ply"
        metadata = (directory / "terrain.json").read_bytes()
        meta = json.loads(metadata)
        if not isinstance(meta, dict) or meta.get("up", [0, 0, 1]) != [0, 0, 1]:
            raise ValueError("terrain.json must contain a metadata object in a Z-up frame")

        first_shape = builder.shape_count
        mesh = MeshTerrainConfig(source=source).build(builder).mesh
        if self.spawn_locations:
            return Terrain(self.spawn_locations, meta, mesh=mesh)
        origins = np.asarray(meta.get("origins"), dtype=np.float32)
        if (
            origins.ndim != 2
            or origins.shape[1] != 3
            or not len(origins)
            or not np.isfinite(origins).all()
        ):
            raise ValueError("terrain.json origins must be a nonempty array of finite XYZ points")

        key = sha256(source.read_bytes())
        key.update(metadata)
        # Increment the version when the support sampling or filtering changes.
        key.update(repr((
            1, self.support_half_width, self.min_normal_z, self.max_height_span, self.max_drop
        )).encode())
        cache = Path(".cache/newrl/terrain-spawns") / f"{key.hexdigest()}.json"
        if cache.is_file():
            return Terrain(tuple(map(tuple, json.loads(cache.read_text()))), meta, mesh=mesh)

        mesh = builder.shape_source[first_shape]
        with wp.ScopedDevice("cpu"):
            collision_mesh = wp.Mesh(
                points=wp.array(mesh.vertices, dtype=wp.vec3),
                indices=wp.array(mesh.indices, dtype=wp.int32),
            )
            w = self.support_half_width
            offsets = wp.array([(0, 0), (-w, -w), (-w, w), (w, -w), (w, w)], dtype=wp.vec2)
            heights = wp.full((len(origins), len(offsets)), np.nan, dtype=float)
            wp.launch(
                _project_spawn_support,
                dim=heights.shape,
                inputs=[
                    collision_mesh.id, wp.array(origins, dtype=wp.vec3), offsets,
                    self.min_normal_z, self.max_drop, heights,
                ],
            )
            support = heights.numpy()

        valid = np.isfinite(support).all(axis=1) & (
            np.ptp(support, axis=1) <= self.max_height_span
        )
        anchors = np.column_stack((origins[valid, :2], support[valid, 0]))
        if not len(anchors):
            raise ValueError(f"No suitable spawn supports found for {source}")
        locations = tuple(map(tuple, np.unique(anchors, axis=0).tolist()))
        cache.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=cache.parent, delete=False) as temp:
            json.dump(locations, temp)
        Path(temp.name).replace(cache)
        return Terrain(locations, meta, mesh=mesh)


@dataclass(frozen=True)
class FlatMeshTerrainConfig(TerrainConfig):
    """The flat slab from the mesh collision benchmark."""

    resolution: int = 1
    size: float = 20.0
    thickness: float = 1.0

    @override
    def build(self, builder: newton.ModelBuilder) -> Terrain:
        mesh = flat_ground_mesh(self.resolution, self.size, self.thickness)
        builder.add_shape_mesh(body=-1, mesh=mesh, label="ground_mesh")
        return Terrain(spawn_locations=self.spawn_locations, mesh=mesh)


@dataclass(frozen=True)
class BorderConfig:
    """Rectangular terrain border, with dimensions in meters."""

    width: float = 0.25
    height: float = 1.5
    thickness: float = 0.25
    kind: str = "wall"

    def __post_init__(self) -> None:
        if self.kind not in ("wall", "apron"):
            raise ValueError("Border kind must be wall or apron")
        if not isfinite(self.width) or self.width < 0:
            raise ValueError("Border width must be finite and non-negative")
        if not isfinite(self.height) or self.height <= 0:
            raise ValueError("Border height must be finite and positive")
        if not isfinite(self.thickness) or self.thickness <= 0:
            raise ValueError("Border thickness must be finite and positive")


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


@dataclass(frozen=True)
class GeneratedTerrainConfig(TerrainConfig):
    """Repeat a fixed set of tile families in rows on one shared static map."""

    tiles: dict[str, TerrainTile]
    rows: int = 3
    tile_size: float = 8.0
    spawn_pad_width: float = 2.0
    seed: int = 0
    curriculum: bool = True
    difficulty_range: tuple[float, float] = (0.0, 1.0)
    border: BorderConfig = field(default_factory=BorderConfig)
    # Retained for loading configurations saved before border presets.
    border_width: float | None = None
    border_height: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.rows < 1 or not self.tiles:
            raise ValueError("Generated terrain needs at least one row and tile family")
        if not 0.0 < self.spawn_pad_width < self.tile_size < float("inf"):
            raise ValueError("spawn_pad_width must be positive and smaller than tile_size")
        if self.seed < 0:
            raise ValueError("Terrain seed must be non-negative")
        low, high = self.difficulty_range
        if not (isfinite(low) and isfinite(high) and low <= high):
            raise ValueError("difficulty_range must be a finite ordered (low, high) pair")
        if self.border_width is not None and (
            not isfinite(self.border_width) or self.border_width < 0
        ):
            raise ValueError("Border width must be finite and non-negative")
        if self.border_height is not None and (
            not isfinite(self.border_height) or self.border_height <= 0
        ):
            raise ValueError("Border height must be finite and positive")

    @override
    def build(self, builder: newton.ModelBuilder) -> Terrain:
        rng = np.random.default_rng(self.seed)
        anchors = []
        meshes = []
        low, high = self.difficulty_range
        span = high - low
        denom = max(self.rows - 1, 1)
        for row in range(self.rows):
            x = (row + 0.5 - self.rows / 2) * self.tile_size
            difficulty = low + span * (row / denom)
            for column, (name, tile) in enumerate(self.tiles.items()):
                y = (column + 0.5 - len(self.tiles) / 2) * self.tile_size
                if not self.curriculum:
                    difficulty = float(rng.uniform(low, high))
                z, mesh = tile.build(
                    builder,
                    center=(x, y),
                    size=self.tile_size,
                    spawn_pad_width=self.spawn_pad_width,
                    rng=rng,
                    difficulty=difficulty,
                    label=f"terrain_{row}_{column}_{name}",
                )
                anchors.append((x, y, z))
                meshes.append(mesh)
        width = self.border.width if self.border_width is None else self.border_width
        height = self.border.height if self.border_height is None else self.border_height
        if width:
            border = TerrainMesh()
            half_x = self.rows * self.tile_size / 2
            half_y = len(self.tiles) * self.tile_size / 2
            for name, x, y, hx, hy in (
                ("west", -half_x - width / 2, 0.0, width / 2, half_y + width),
                ("east", half_x + width / 2, 0.0, width / 2, half_y + width),
                ("south", 0.0, -half_y - width / 2, half_x, width / 2),
                ("north", 0.0, half_y + width / 2, half_x, width / 2),
            ):
                top = height if self.border.kind == "wall" else 0.0
                add_terrain_box(
                    builder,
                    border,
                    x,
                    y,
                    hx,
                    hy,
                    top,
                    -self.border.thickness,
                    f"border_{name}",
                )
            meshes.append(border.to_mesh())
        origins = tuple(anchors)
        return Terrain(
            spawn_locations=self.spawn_locations or origins,
            tile_origins=origins,
            mesh=merge_meshes(*meshes),
        )


def flat_ground_mesh(resolution: int, size: float, thickness: float) -> newton.Mesh:
    """A flat slab whose top is z=0 and whose bottom is ``thickness`` below.

    The top is a ``resolution`` by ``resolution`` grid, ``2 * resolution**2``
    triangles. ``resolution=1`` is two triangles. The bottom and each of the
    four sides are two triangles, using only the slab corners, whatever the
    top resolution is. Winding is counter-clockwise from the outside.
    """
    if resolution < 1:
        raise ValueError(f"mesh resolution must be >= 1, got {resolution}")
    if size <= 0.0:
        raise ValueError(f"mesh size must be positive, got {size}")
    if thickness <= 0.0:
        raise ValueError(f"mesh thickness must be positive, got {thickness}")
    n = resolution + 1
    half = 0.5 * size
    axis = np.linspace(-half, half, n, dtype=np.float32)
    xs, ys = np.meshgrid(axis, axis, indexing="xy")
    top = np.column_stack([xs.ravel(), ys.ravel(), np.zeros(n * n, dtype=np.float32)])
    # Corner order: (-x,-y), (+x,-y), (-x,+y), (+x,+y).
    bottom = np.array(
        [
            [-half, -half, -thickness],
            [half, -half, -thickness],
            [-half, half, -thickness],
            [half, half, -thickness],
        ],
        dtype=np.float32,
    )
    vertices = np.vstack([top, bottom])
    base = n * n
    b00, b10, b01, b11 = base, base + 1, base + 2, base + 3
    t00, t10, t01, t11 = 0, resolution, resolution * n, n * n - 1
    faces = []
    for j in range(resolution):
        for i in range(resolution):
            a = j * n + i
            b = a + 1
            c = a + n + 1
            d = a + n
            faces.append((a, b, c))
            faces.append((a, c, d))
    faces.extend(
        [
            (b00, b01, b11),
            (b00, b11, b10),
            (t10, b10, b11),
            (t10, b11, t11),
            (t00, t01, b01),
            (t00, b01, b00),
            (t01, t11, b11),
            (t01, b11, b01),
            (t00, b00, b10),
            (t00, b10, t10),
        ]
    )
    indices = np.asarray(faces, dtype=np.int32).reshape(-1)
    return newton.Mesh(vertices, indices)
