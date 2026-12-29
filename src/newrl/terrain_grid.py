"""Uniform-grid triangle lookup for one static terrain mesh shared by every world.

Adapted from LocoLab's ``mdp2/envs/mesh_queries.py`` (https://github.com/syw-robotics/LocoLab).
Copyright (c) 2025-2026, The Loco Lab Project Developers. BSD-3-Clause; the
license text is in ``third_party/LocoLab-LICENSE``.

Newton finds the terrain triangles near each robot shape by walking a BVH. For
thousands of small shapes, reading a precomputed list per square of ground is
faster. Newton still generates the contacts. This hooks private narrow-phase
members of Newton 1.9, so run ``test_terrain_grid`` when upgrading Newton.
"""

import math
from typing import override

import newton
import numpy as np
import warp as wp
from newton import GeoType
from newton._src.geometry.collision_core import (
    _compute_mesh_vs_convex_query_aabb,
    get_triangle_shape_from_mesh,
)
from newton._src.geometry.contact_reduction_global import BETA_THRESHOLD
from newton._src.geometry.support_function import closest_point_on_triangle

_MAX_CELLS = 1024**2
# Slack [m] on the separation tests, so that rounding never drops a contact.
_SLACK = 1.0e-3
# Lanes sharing one shape's triangles.
_LANES = 8
# Threads sorted together when grouping triangle pairs.
_GROUP = 256


@wp.struct
class _Grid:
    origin: wp.vec2i
    cell: float
    heights: wp.array2d[wp.vec2]  # lowest and highest triangle point per cell
    offsets: wp.array[int]
    faces: wp.array[int]


@wp.func
def _cell(p: wp.vec3, grid: _Grid) -> wp.vec2i:
    return wp.vec2i(
        wp.clamp(int(wp.floor(p[0] / grid.cell)) - grid.origin[0], 0, grid.heights.shape[0] - 1),
        wp.clamp(int(wp.floor(p[1] / grid.cell)) - grid.origin[1], 0, grid.heights.shape[1] - 1),
    )


@wp.kernel(enable_backward=False)
def _index(mesh_id: wp.uint64, grid: _Grid):
    """Count the triangles over each cell, then store them once ``faces`` is allocated."""
    i, j = wp.tid()
    x, y = grid.cell * float(grid.origin[0] + i), grid.cell * float(grid.origin[1] + j)
    # Pad so that a triangle ending exactly on a cell edge is in both cells.
    query = wp.mesh_query_aabb(
        mesh_id, wp.vec3(x - 1.0e-4, y - 1.0e-4, -wp.inf),
        wp.vec3(x + grid.cell + 1.0e-4, y + grid.cell + 1.0e-4, wp.inf),
    )
    mesh = wp.mesh_get(mesh_id)
    tile = i * grid.heights.shape[1] + j
    low, high = float(wp.inf), float(-wp.inf)
    count, face = int(0), int(0)
    while wp.mesh_query_aabb_next(query, face):
        if grid.faces:
            grid.faces[grid.offsets[tile] + count] = face
        else:
            for k in range(wp.static(3)):
                z = mesh.points[mesh.indices[3 * face + k]][2]
                low, high = wp.min(low, z), wp.max(high, z)
        count += 1
    if not grid.faces:
        grid.heights[i, j] = wp.vec2(low, high)
        grid.offsets[tile] = count


@wp.func
def _separated(
    mesh_id: wp.uint64, face: int, mesh_pose: wp.transform, scale: wp.vec4,
    pose: wp.transform, kind: int, dims: wp.vec4, gap: float,
) -> bool:
    """Whether a separating axis proves the shape and triangle are farther apart than ``gap``."""
    # Newton stores the barrel radius of a rounded cylinder in dims[2].
    if kind == GeoType.CYLINDER and dims[2] != 0.0:
        return False
    triangle, vertex = get_triangle_shape_from_mesh(mesh_id, wp.vec3(scale[0], scale[1], scale[2]), mesh_pose, face)
    center = wp.transform_get_translation(pose)
    if kind == GeoType.SPHERE:
        closest = closest_point_on_triangle(center, vertex, vertex + triangle.scale, vertex + triangle.auxiliary)
        return wp.length(center - closest) - dims[0] > gap + _SLACK
    a = vertex - center
    b, c = a + triangle.scale, a + triangle.auxiliary
    rotation = wp.transform_get_rotation(pose)
    if kind == GeoType.BOX:
        p = wp.quat_rotate_inv(rotation, a)
        q = wp.quat_rotate_inv(rotation, b)
        r = wp.quat_rotate_inv(rotation, c)
        for i in range(wp.static(3)):
            limit = dims[i] + gap + _SLACK
            if wp.min(p[i], wp.min(q[i], r[i])) > limit or wp.max(p[i], wp.max(q[i], r[i])) < -limit:
                return True
        return False
    if kind != GeoType.CAPSULE and kind != GeoType.CYLINDER:
        return False
    point = wp.vec3(0.0)
    for _ in range(wp.static(2)):
        closest = closest_point_on_triangle(point, a, b, c)
        axis = wp.normalize(closest - point)
        local = wp.quat_rotate_inv(rotation, axis)
        extent = dims[1] * wp.abs(local[2])
        if kind == GeoType.CYLINDER:
            extent += dims[0] * wp.length(wp.vec2(local[0], local[1]))
        else:
            extent += dims[0]
        if wp.min(wp.dot(a, axis), wp.min(wp.dot(b, axis), wp.dot(c, axis))) > extent + gap + _SLACK:
            return True
        # The centre direction can miss a separating axis near a rim or capsule end.
        q = wp.quat_rotate_inv(rotation, closest)
        p = wp.vec3(0.0, 0.0, wp.clamp(q[2], -dims[1], dims[1]))
        if kind == GeoType.CYLINDER:
            radial = wp.vec3(q[0], q[1], 0.0)
            p += wp.normalize(radial) * wp.min(wp.length(radial), dims[0])
        point = wp.quat_rotate(rotation, p)
    return False


@wp.kernel(enable_backward=False)
def _query(
    grid: _Grid,
    types: wp.array[int],
    transforms: wp.array[wp.transform],
    sources: wp.array[wp.uint64],
    gaps: wp.array[float],
    data: wp.array[wp.vec4],
    interior: wp.array[wp.vec3],
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    pairs: wp.array[wp.vec2i],
    count: wp.array[int],
    newton_pairs: int,
    triangles: wp.array[wp.vec3i],
    num_triangles: wp.array[int],
):
    i, lane = wp.tid()
    # Newton's own launch has already handled this many pairs or fewer.
    if count[0] <= newton_pairs or i >= count[0]:
        return
    mesh, shape = pairs[i][0], pairs[i][1]
    if types[mesh] != GeoType.MESH:
        mesh, shape = shape, mesh
    mesh_id = sources[mesh]
    ground = wp.mesh_get(mesh_id)
    mesh_pose, pose = transforms[mesh], transforms[shape]
    scale, dims = data[mesh], data[shape]
    threshold = gaps[shape] + gaps[mesh] + dims[3] + scale[3]
    lo, hi, center = _compute_mesh_vs_convex_query_aabb(
        mesh, shape, mesh_pose, pose, types, data, sources, threshold, interior[shape]
    )
    if types[shape] != GeoType.SPHERE:
        # Newton picks spatial extremes before it checks the final contact gap.
        threshold = wp.max(threshold, wp.static(BETA_THRESHOLD) * wp.length(upper[mesh] - lower[mesh]))
    first, last = _cell(lo, grid), _cell(hi, grid)
    for x in range(first[0], last[0] + 1):
        for y in range(first[1], last[1] + 1):
            heights = grid.heights[x, y]
            if lo[2] > heights[1] or hi[2] < heights[0]:
                continue
            tile = x * grid.heights.shape[1] + y
            for k in range(grid.offsets[tile] + lane, grid.offsets[tile + 1], _LANES):
                face = grid.faces[k]
                a = ground.points[ground.indices[3 * face]]
                b = ground.points[ground.indices[3 * face + 1]]
                c = ground.points[ground.indices[3 * face + 2]]
                start = wp.max(lo, wp.min(a, wp.min(b, c)))
                end = wp.min(hi, wp.max(a, wp.max(b, c)))
                if start[0] > end[0] or start[1] > end[1] or start[2] > end[2]:
                    continue
                # A triangle over several cells counts only in the first cell of the overlap.
                owner = _cell(start, grid)
                if owner[0] != x or owner[1] != y or wp.dot(wp.cross(b - a, c - a), center - a) < 0.0:
                    continue
                if _separated(mesh_id, face, mesh_pose, scale, pose, types[shape], dims, threshold):
                    continue
                slot = wp.atomic_add(num_triangles, 0, 1)
                if slot < triangles.shape[0]:
                    triangles[slot] = wp.vec3i(mesh, shape, face)


@wp.kernel(enable_backward=False)
def _group_triangles(types: wp.array[int], pairs: wp.array[wp.vec3i], count: wp.array[int], blocks: int):
    """Put the round shapes of each tile first, so neighbouring threads run the same contact code."""
    block, lane = wp.tid()
    width = wp.block_dim()
    # A partial last tile stays as it is, because every lane must take part in the scan.
    for tile in range(block, wp.min(count[0], pairs.shape[0]) // width, blocks):
        start = tile * width
        pair = wp.vec3i(pairs[start + lane])
        kind = types[pair[1]]
        is_round = kind == GeoType.SPHERE or kind == GeoType.CYLINDER
        # The scan synchronizes all reads before the writes below.
        before = wp.untile(wp.tile_scan_exclusive(wp.tile(int(is_round))))
        pairs[start + (before if is_round else width - 1 - (lane - before))] = pair


@wp.kernel(enable_backward=False)
def _flag_overflow(
    triangles: wp.array[int], triangle_capacity: int,
    contacts: wp.array[int], contact_capacity: int, overflow: wp.array[int],
):
    if triangles[0] > triangle_capacity or contacts[0] > contact_capacity:
        overflow[0] = 1


def _build_grid(model: newton.Model, mesh: int, cell: float) -> _Grid:
    lower = np.floor(model.shape_collision_aabb_lower.numpy()[mesh, :2] / cell).astype(int)
    upper = np.floor(model.shape_collision_aabb_upper.numpy()[mesh, :2] / cell).astype(int)
    shape = tuple(map(int, upper - lower + 1))
    if math.prod(shape) > _MAX_CELLS:
        raise ValueError(f"terrain_grid needs {shape} cells; raise task.collision.cell_size")
    device = model.device
    grid = _Grid()
    grid.origin = wp.vec2i(*map(int, lower))
    grid.cell = cell
    grid.heights = wp.empty(shape, dtype=wp.vec2, device=device)
    grid.offsets = wp.zeros(math.prod(shape) + 1, dtype=int, device=device)
    inputs = [wp.uint64(int(model.shape_source_ptr.numpy()[mesh])), grid]
    wp.launch(_index, dim=shape, inputs=inputs, device=device)
    wp.utils.array_scan(grid.offsets, grid.offsets, inclusive=False)
    grid.faces = wp.empty(int(grid.offsets.numpy()[-1]), dtype=int, device=device)
    wp.launch(_index, dim=shape, inputs=inputs, device=device)
    return grid


class TerrainGridCollision(newton.CollisionPipeline):
    """Newton's pipeline with a grid lookup between its broad phase and its contact generation."""

    capacity_message = "Terrain contact buffer full. Raise task.collision.contacts_per_world"

    def __init__(self, scene, deterministic: bool, cell_size: float, contacts_per_world: int, contact_matching: str):
        model = scene.model
        if not model.device.is_cuda:
            raise ValueError("terrain_grid requires a CUDA device")
        kinds = model.shape_type.numpy()
        colliding = (model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
        terrain = np.asarray(scene.terrain_shapes, dtype=int)
        meshes = np.flatnonzero(colliding & (kinds == GeoType.MESH))
        if len(terrain) != 1 or not np.array_equal(meshes, terrain):
            raise ValueError(
                "terrain_grid needs a generated terrain or a single triangle mesh, and no other colliding mesh"
            )
        mesh = int(terrain[0])
        if (model.shape_body.numpy()[mesh] != -1 or model._has_body_variants
                or not np.all(model.shape_scale.numpy()[mesh] == 1.0)
                or not np.allclose(model.shape_transform.numpy()[mesh], (0, 0, 0, 0, 0, 0, 1))):
            raise ValueError("terrain_grid needs an unscaled static terrain mesh at the origin, without body variants")
        mode = wp.DeterministicMode.RUN_TO_RUN if deterministic else wp.DeterministicMode.NOT_GUARANTEED
        super().__init__(model, deterministic=mode, contact_matching=contact_matching,
                         rigid_contact_max=contacts_per_world * model.world_count)
        self.overflow = wp.zeros(1, dtype=int, device=model.device)
        narrow = self.narrow_phase
        reducer = narrow.global_contact_reducer
        if not narrow.reduce_contacts or narrow.speculative or reducer is None:
            raise ValueError("terrain_grid needs Newton's contact reduction without speculative contacts")
        self.grid = _build_grid(model, mesh, cell_size)
        # Newton's wide launch covers small batches and returns early on large ones,
        # which its narrow launch would take over. The grid replaces that second launch.
        narrow._midphase_narrow_kernel = None
        # Newton sizes this launch for few triangles. Give long queries of large batches their own lanes.
        round_shapes = max(np.count_nonzero(kinds == GeoType.SPHERE), np.count_nonzero(kinds == GeoType.CYLINDER))
        narrow.total_num_threads *= min(4, max(1, math.ceil(6 * round_shapes / narrow.total_num_threads)))
        blocks = max(1, narrow.total_num_threads // _GROUP)
        clear_active = reducer.clear_active

        def query_then_clear() -> None:
            # Newton calls this once per collision pass, between the triangle search and contact generation.
            clear_active()
            wp.launch(
                _query, dim=(model.shape_count, _LANES), block_dim=128, device=model.device, record_tape=False,
                inputs=[
                    self.grid, model.shape_type, self.geom_transform, model.shape_source_ptr, model.shape_gap,
                    self.geom_data, model._shape_interior_point, model.shape_collision_aabb_lower,
                    model.shape_collision_aabb_upper, narrow.shape_pairs_mesh, narrow.shape_pairs_mesh_count,
                    narrow.num_tile_blocks,
                ],
                outputs=[narrow.triangle_pairs, narrow.triangle_pairs_count],
            )
            wp.launch_tiled(
                _group_triangles, dim=blocks, block_dim=_GROUP, device=model.device, record_tape=False,
                inputs=[model.shape_type, narrow.triangle_pairs, narrow.triangle_pairs_count, blocks],
            )

        reducer.clear_active = query_then_clear

    @override
    def collide(self, state, contacts, **kwargs) -> None:
        super().collide(state, contacts, **kwargs)
        narrow = self.narrow_phase
        wp.launch(
            _flag_overflow, dim=1, device=contacts.rigid_contact_count.device, record_tape=False,
            inputs=[narrow.triangle_pairs_count, len(narrow.triangle_pairs), contacts.rigid_contact_count,
                    contacts.rigid_contact_max, self.overflow],
        )
