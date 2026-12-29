"""Shared static box index for replicated parkour lanes."""

from typing import override

import newton
import numpy as np
import warp as wp
from newton.geometry import BroadPhaseExplicit
from newton._src.sim.shape_contact_pairs import _shape_contact_pairs_for_mask


@wp.kernel(enable_backward=False)
def _query(
    tree: wp.uint64,
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    moving: wp.array[int],
    first: int,
    pairs: wp.array[wp.vec2i],
    count: wp.array[int],
):
    shape = moving[wp.tid()]
    query = wp.bvh_query_aabb(tree, lower[shape], upper[shape])
    box = int(0)
    while wp.bvh_query_next(query, box):
        slot = wp.atomic_add(count, 0, 1)
        if slot < pairs.shape[0]:
            pairs[slot] = wp.vec2i(shape, first + box)


@wp.kernel(enable_backward=False)
def _limit(count: wp.array[int], capacity: int, overflow: wp.array[int]):
    if count[0] > capacity:
        overflow[0] = 1
        count[0] = capacity


class BoxBroadPhase(BroadPhaseExplicit):
    """Use Newton's explicit filter for local pairs and one BVH for global terrain."""

    def __init__(self, model, terrain_shapes):
        if not terrain_shapes:
            raise ValueError("box_bvh requires static terrain boxes")
        self.first = terrain_shapes[0]
        terrain = slice(self.first, None)
        topology = model._shape_contact_pair_data
        if (topology is None or list(terrain_shapes) != list(range(self.first, model.shape_count))
                or np.any(model.shape_type.numpy()[terrain] != newton.GeoType.BOX)
                or np.any(topology.shape_body[terrain] != -1)
                or np.any(topology.shape_world[terrain] != -1)
                or np.unique(topology.shape_group[terrain]).size != 1
                or not topology._active()[terrain].all()
                or np.any((topology.filter_pairs & 0xffffffff) >= self.first)
                or model._has_body_variants):
            raise ValueError("box_bvh requires a uniform group of unfiltered global static terrain boxes")

        # One representative box suffices to resolve every robot's collision groups.
        # This avoids ever materializing the full robot x terrain pair list.
        mask = np.arange(model.shape_count) <= self.first
        pairs = _shape_contact_pairs_for_mask(model, mask)
        hit = pairs[:, 1] == self.first
        self.moving = wp.array(pairs[hit, 0], dtype=int, device=model.device)
        self.local = wp.array(pairs[~hit], dtype=wp.vec2i, device=model.device)
        self.overflow = wp.zeros(1, dtype=int, device=model.device)
        self.tree = None

    @override
    def launch(self, shape_lower, shape_upper, shape_gap, shape_pairs, shape_pair_count,
               candidate_pair, candidate_pair_count, **kwargs):
        if kwargs.get("shape_displacement") is not None or shape_gap is not None:
            raise ValueError("box_bvh expects pre-expanded, non-swept bounds")
        if self.tree is None:
            # The environment warms up eagerly before graph capture. Newton has
            # already transformed all boxes and expanded them by margin and gap.
            self.tree = wp.Bvh(shape_lower[self.first:], shape_upper[self.first:])
        super().launch(shape_lower, shape_upper, shape_gap, shape_pairs, shape_pair_count,
                       candidate_pair, candidate_pair_count, **kwargs)
        wp.launch(
            _query, dim=len(self.moving), device=shape_lower.device,
            inputs=[self.tree.id, shape_lower, shape_upper, self.moving, self.first],
            outputs=[candidate_pair, candidate_pair_count],
        )
        wp.launch(_limit, dim=1, device=shape_lower.device,
                  inputs=[candidate_pair_count, len(candidate_pair), self.overflow])


class BoxCollision(newton.CollisionPipeline):
    capacity_message = "Box BVH candidate buffer full. Raise task.collision.pairs_per_world"

    def __init__(self, scene, deterministic, pairs_per_world, contact_matching):
        model = scene.model
        broad = BoxBroadPhase(model, scene.terrain_shapes)
        # Newton sizes explicit narrowphase buffers from the length of the
        # explicit list. Use its bounded SAP allocation for the combined pairs.
        mode = wp.DeterministicMode.RUN_TO_RUN if deterministic else wp.DeterministicMode.NOT_GUARANTEED
        super().__init__(model, broad_phase="sap", deterministic=mode,
                         contact_matching=contact_matching, shape_pairs_max=pairs_per_world * model.world_count)
        self.broad_phase = broad
        self.shape_pairs_filtered = broad.local
        self.overflow = broad.overflow
