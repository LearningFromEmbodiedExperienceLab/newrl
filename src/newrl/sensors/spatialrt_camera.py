"""SpatialRT light-field camera for shared terrain and replicated mesh robots."""

from collections.abc import Callable
from dataclasses import dataclass
from math import atan, degrees, tan
from typing import TYPE_CHECKING, override

import newton
import numpy as np
import torch
import warp as wp

from .camera import Camera, CameraConfig, camera_refresh_mask

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass(frozen=True, kw_only=True)
class SpatialRTCameraConfig(CameraConfig):
    """Bake the terrain at world-space probe positions when the camera becomes active."""

    probe_positions: Callable[["Scene"], np.ndarray]
    face_resolution: int = 128
    max_scratch_cams: int = 128

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.face_resolution < 2 or self.max_scratch_cams < 1:
            raise ValueError("SpatialRT needs at least two pixels per face edge and one scratch camera")

    @override
    def build(self, scene: "Scene") -> "SpatialRTCamera":
        return SpatialRTCamera(self, scene.entities[self.entity], scene.model)


@wp.kernel(enable_backward=False)
def _bake(
    mesh: wp.uint64,
    positions: wp.array[wp.vec3],
    rays: wp.array[wp.vec3],
    radius: wp.array2d[float],
    rgb: wp.array2d[wp.vec3ub],
):
    probe, pixel = wp.tid()
    hit = wp.mesh_query_ray(mesh, positions[probe], rays[pixel], 100.0)
    if hit.result:
        # A matte directional light for untextured terrain. Keep the sky
        # beyond the sensor range on open decks and above the upper floor.
        n = hit.normal
        light = 0.55 + 0.45 * wp.dot(n, wp.vec3(0.36, -0.48, 0.8))
        rgb[probe, pixel] = wp.vec3ub(wp.uint8(215.0 * light), wp.uint8(210.0 * light), wp.uint8(201.0 * light))
        radius[probe, pixel] = hit.t * 100.0
    else:
        rgb[probe, pixel] = wp.vec3ub(wp.uint8(172), wp.uint8(204), wp.uint8(235))
        radius[probe, pixel] = 10000.0


def _cluster(vertices, faces, budget):
    """Merge nearby vertices and discard collapsed and duplicate triangles."""
    cell = 0.02
    while cell <= 2.0:
        _, remap = np.unique(np.rint(vertices / cell).astype(np.int32), axis=0, return_inverse=True)
        remap = remap.reshape(-1)
        triangles = remap[faces]
        a, b, c = triangles.T
        triangles = triangles[(a != b) & (b != c) & (c != a)]
        _, keep = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
        if not len(keep):
            break
        if len(keep) <= budget:
            counts = np.bincount(remap)
            centers = np.stack([np.bincount(remap, x) / counts for x in vertices.T], axis=1)
            return centers, triangles[keep]
        cell *= 1.25
    raise ValueError(f"Cannot simplify moving visual to {budget} triangles")


def _dynamic_meshes(scene: "Scene"):
    from scipy.spatial.transform import Rotation
    from spatialrt import DynamicMeshRegistry
    from spatialrt.ops.splitspace import MAX_TILE_TRIS

    model = scene.model
    registry = DynamicMeshRegistry()
    # Register each visible shape in its body frame once, then gather the
    # matching body in every replica. Several meshes can share a body.
    bodies = model.shape_body.numpy()
    visible = model.shape_flags.numpy() & int(newton.ShapeFlags.VISIBLE)
    shapes = np.flatnonzero((model.shape_world.numpy() == 0) & (bodies >= 0) & (visible != 0))
    transforms = model.shape_transform.numpy()
    scales = model.shape_scale.numpy()
    colors = model.shape_color.numpy()
    meshes = [model.shape_source[i] for i in shapes]
    if not all(isinstance(mesh, newton.Mesh) for mesh in meshes):
        raise ValueError("SpatialRT requires mesh visuals for moving bodies")
    # Even if the whole robot projects onto one tile, it must fit. SpatialRT
    # silently drops excess triangles in atomic insertion order.
    counts = np.array([mesh.indices.size // 3 for mesh in meshes])
    budgets = counts
    if counts.sum() > MAX_TILE_TRIS:
        weights = np.sqrt(counts)
        budgets = np.floor(MAX_TILE_TRIS * weights / weights.sum()).astype(int)
    for i, mesh, budget in zip(shapes, meshes, budgets, strict=True):
        vertices = mesh.vertices.reshape(-1, 3) * scales[i]
        faces = mesh.indices.reshape(-1, 3)
        if len(faces) > budget:
            vertices, faces = _cluster(vertices, faces, budget)
        pose = transforms[i]
        registry.add_link_mesh(
            Rotation.from_quat(pose[3:]).apply(vertices) + pose[:3], faces, color_rgb=colors[i],
        )
    ids = torch.as_tensor(bodies[shapes], device=wp.device_to_torch(model.device), dtype=torch.long)
    offsets = wp.to_torch(model.body_world_start)[:model.world_count, None].long()
    return registry, ids + offsets


class SpatialRTCamera(Camera):
    """Use the same cached frames, preview and checkpoint contract as Newton."""

    requires_bvh_refit = False
    supports_reset_graph = False  # Compact the due worlds before rendering.
    config: SpatialRTCameraConfig

    @override
    def initialize(self, scene: "Scene") -> None:
        from spatialrt import SplitSpaceCameraCfg, SplitSpaceSensor
        from spatialrt.baker.mesh_baker import _cubemap_ray_dirs_rh

        if scene.terrain_mesh is None:
            raise ValueError("SpatialRT requires a shared terrain mesh")
        cfg = self.config
        device = self.body_ids.device
        worlds = self.model.world_count
        size = cfg.face_resolution
        positions = torch.as_tensor(cfg.probe_positions(scene), dtype=torch.float32, device=device).contiguous()
        if positions.ndim != 2 or positions.shape[1] != 3 or not positions.shape[0]:
            raise ValueError("Expected nonempty SpatialRT probe positions of shape [P, 3]")
        rays = _cubemap_ray_dirs_rh(size, device).reshape(-1, 3)
        radius = torch.empty((len(positions), len(rays)), device=device, dtype=torch.float32)
        rgb = torch.empty((*radius.shape, 3), device=device, dtype=torch.uint8)
        wp.launch(
            _bake, dim=tuple(radius.shape), device=self.model.device,
            inputs=[scene.terrain_mesh.id, wp.from_torch(positions, dtype=wp.vec3),
                    wp.from_torch(rays, dtype=wp.vec3), wp.from_torch(radius),
                    wp.from_torch(rgb, dtype=wp.vec3ub)],
        )
        registry, self._link_ids = _dynamic_meshes(scene)
        x, y, z, w = wp.quat_rpy(*map(float, cfg.rpy))
        settings = SplitSpaceCameraCfg(
            capsule_path="", width=cfg.width, height=cfg.height,
            offset_pos=cfg.pos, offset_quat_wxyz=(w, x, y, z),
            fov_deg=degrees(2 * atan(tan(cfg.fov_y / 2) * cfg.width / cfg.height)),
            max_depth_m=cfg.max_depth, max_scratch_cams=cfg.max_scratch_cams,
        )
        self._renderer = SplitSpaceSensor(
            settings, worlds, device=device, dynamic_meshes=registry,
            shared_scene_tensors={
                "probes_pos": positions * positions.new_tensor([100, -100, 100]),
                "probes_rad": radius.view(-1, 6, size, size),
                "probes_rgb": rgb.view(-1, 6, size, size, 3),
            },
        )
        self._frame_index = torch.zeros(worlds, dtype=torch.long, device=device)
        self._steps_until_refresh = (
            torch.full_like(self._frame_index, cfg.update_every) if cfg.update_every > 1 else None
        )
        shape = (worlds, *self.shape)
        self._color_view = (
            torch.zeros((*shape, 3), dtype=torch.uint8, device=device) if "rgb" in cfg.outputs else None
        )
        self._depth_view = (
            torch.zeros(shape, dtype=torch.float16, device=device) if "depth" in cfg.outputs else None
        )

    @override
    def sample(
        self, state: newton.State, *, reset: bool = False, reset_mask: torch.Tensor | None = None,
    ) -> None:
        due = camera_refresh_mask(
            self._steps_until_refresh, self.config.update_every, reset=reset, reset_mask=reset_mask,
        )
        ids = slice(None) if due is None else due.nonzero(as_tuple=True)[0]
        if due is not None and ids.numel() == 0:
            return
        poses = wp.to_torch(state.body_q)
        base = poses[self.body_ids[ids]]
        links = poses[self._link_ids[ids]]
        with torch.cuda.device(poses.device):
            frame = self._renderer.render_from_isaac_states(
                base[:, :3], base[:, [6, 3, 4, 5]],
                dynamic_link_states_w=links[..., [0, 1, 2, 6, 3, 4, 5]],
            )
        if self._color_view is not None:
            self._color_view[ids] = (frame[..., :3].float() * 255).round().clamp(0, 255).byte()
        if self._depth_view is not None:
            depth = frame[..., 3]
            self._depth_view[ids] = torch.where(depth > self.config.max_depth, 0, depth)
        self._frame_index[ids] += 1
