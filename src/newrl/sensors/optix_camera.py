"""Batched OptiX camera for shared, static triangles with baked RGB."""

from dataclasses import dataclass
from math import tan
from typing import TYPE_CHECKING, override

import newton
import numpy as np
import torch
import warp as wp

from newrl.scenes import surface_path

from .camera import Camera, CameraConfig, camera_refresh_mask

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass(frozen=True, kw_only=True)
class OptixCameraConfig(CameraConfig):
    """Render the baked surface bundle, or the shared terrain with matte shading."""

    surface: str | None = None
    rgb_samples: int = 1  # Fixed subpixel pattern. Depth always samples the center.

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.rgb_samples) is not int or self.rgb_samples not in (1, 2, 4):
            raise ValueError("rgb_samples must be 1, 2 or 4")

    @override
    def build(self, scene: "Scene") -> "OptixCamera":
        return OptixCamera(self, scene.entities[self.entity], scene.model)


def _raygen(samples: int):
    import warp_optix as wo

    @wp.kernel(module="unique", enable_backward=False)
    def render(
        mesh: wp.uint64,
        poses: wp.array[wp.transform],
        bodies: wp.array[int],
        mount: wp.transform,
        due: wp.array[wp.bool],
        focal: float,
        limit: float,
        tiles: wp.array[wp.vec2i],
        texels: wp.array[wp.vec3ub],
        rgb: wp.array3d[wp.vec3ub],
        depth: wp.array3d[wp.float16],
        width: int,
        height: int,
    ):
        i, y, x = wp.tid()
        if due:
            if not due[i]:
                return
        pose = poses[bodies[i]] * mount
        ray = wp.vec3(
            1.0, (float(width - 1) * 0.5 - float(x)) / focal, (float(height - 1) * 0.5 - float(y)) / focal
        )
        origin = wp.transform_get_translation(pose)
        if depth or wp.static(samples == 1):
            direction = wp.transform_vector(pose, ray)
            hit = wo.accel_query_ray(mesh, origin, direction, 1.0e6)
            if depth:
                value = float(0.0)
                if hit.result and hit.t > 0.0 and hit.t <= limit:
                    value = wp.max(hit.t, 5.960464477539063e-8)
                depth[i, y, x] = wp.float16(value)
        if rgb:
            total = wp.vec3(0.0)
            for k in range(wp.static(samples)):
                if wp.static(samples > 1):
                    # Opposite quadrants for two samples, all four for four.
                    dx = float(k % 2) * 0.5 - 0.25
                    dy = dx
                    if wp.static(samples == 4):
                        dy = float(k // 2) * 0.5 - 0.25
                    subray = ray + wp.vec3(0.0, dx / focal, dy / focal)
                    direction = wp.transform_vector(pose, subray)
                    hit = wo.accel_query_ray(mesh, origin, direction, 1.0e6)
                acc = wp.vec3(172.0, 204.0, 235.0)
                if hit.result:
                    tile = tiles[int(hit.primitive_index)]
                    n = tile[1]
                    # The triangle occupies the lower half of its square tile.
                    u = wp.clamp(hit.u, 0.0, 1.0) * float(n - 1)
                    v = wp.clamp(hit.v, 0.0, 1.0) * float(n - 1)
                    acc = wp.vec3(0.0)
                    for j in range(4):
                        a, b = j % 2, j // 2
                        col, row = wp.min(int(u) + a, n - 1), wp.min(int(v) + b, n - 1)
                        c = texels[tile[0] + row * n + col]
                        weight = (1.0 - wp.abs(u - float(int(u) + a))) * (1.0 - wp.abs(v - float(int(v) + b)))
                        acc += weight * wp.vec3(float(c[0]), float(c[1]), float(c[2]))
                total += acc
            mean = total / float(wp.static(samples))
            rgb[i, y, x] = wp.vec3ub(
                wp.uint8(mean[0] + 0.5), wp.uint8(mean[1] + 0.5), wp.uint8(mean[2] + 0.5)
            )

    return render


class StaticRenderer:
    """One immutable acceleration structure shared by all camera poses."""

    def __init__(self, config: OptixCameraConfig, device, terrain: wp.Mesh | None = None):
        import warp_optix as wo

        self.config = config
        if config.surface is not None:
            with np.load(surface_path(config.surface)) as bundle:
                vertices, faces = bundle["vertices"], bundle["faces"]
                tiles, texels = bundle["tiles"], bundle["texels"]
            if (
                tiles.shape != (len(faces), 2)
                or tiles.dtype != np.int32
                or texels.ndim != 2
                or texels.shape[1] != 3
                or texels.dtype != np.uint8
                or (tiles[:, 0] < 0).any()
                or (tiles[:, 1] < 1).any()
                or (tiles[:, 0] + tiles[:, 1].astype(np.int64) ** 2 > len(texels)).any()
            ):
                raise ValueError("Invalid OptiX surface tiles")
        else:
            if terrain is None:
                raise ValueError("OptiX requires a surface bundle or a mesh terrain")
            vertices, faces = terrain.points.numpy(), terrain.indices.numpy().reshape(-1, 3)
            a, b, c = vertices[faces].transpose(1, 0, 2)
            normals = np.cross(b - a, c - a)
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1.0e-12)
            light = 0.55 + 0.45 * (normals @ [0.36, -0.48, 0.8])
            texels = (light[:, None] * [215, 210, 201]).astype(np.uint8)
            tiles = np.stack((np.arange(len(faces)), np.ones(len(faces))), axis=1).astype(np.int32)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or not np.isfinite(vertices).all()
            or faces.ndim != 2
            or faces.shape[1] != 3
            or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0
            or faces.max() >= len(vertices)
        ):
            raise ValueError("Invalid OptiX triangle mesh")
        with wp.ScopedDevice(device):
            self.tiles = wp.array(tiles, dtype=wp.vec2i)
            self.texels = wp.array(texels, dtype=wp.vec3ub)
            points = wp.array(vertices, dtype=wp.vec3)
            indices = wp.array(faces.ravel(), dtype=int)
            self.mesh = wo.Accel([wo.triangles(points, indices, validate=False)], compact=True)
            self.pipeline = wo.Pipeline(_raygen(config.rgb_samples), device=device)
        self.mount = wp.transform(config.pos, wp.quat_rpy(*config.rpy))
        self.focal = 0.5 * config.height / tan(config.fov_y / 2)

    def render(self, poses, bodies, due, rgb, depth):
        import warp_optix as wo

        cfg = self.config
        wo.launch(
            self.pipeline,
            dim=(len(bodies), cfg.height, cfg.width),
            inputs=[
                self.mesh.id,
                poses,
                bodies,
                self.mount,
                due,
                self.focal,
                cfg.max_depth,
                self.tiles,
                self.texels,
                rgb,
                depth,
                cfg.width,
                cfg.height,
            ],
        )


class OptixCamera(Camera):
    requires_bvh_refit = False
    supports_reset_graph = False
    config: OptixCameraConfig

    @override
    def initialize(self, scene: "Scene") -> None:
        cfg = self.config
        self._renderer = StaticRenderer(cfg, self.model.device, scene.terrain_mesh)
        device = self.body_ids.device
        shape = (self.model.world_count, *self.shape)
        self._frame_index = torch.zeros(shape[0], device=device, dtype=torch.long)
        self._steps_until_refresh = (
            torch.full_like(self._frame_index, cfg.update_every) if cfg.update_every > 1 else None
        )
        self._color_view = (
            torch.zeros((*shape, 3), device=device, dtype=torch.uint8) if "rgb" in cfg.outputs else None
        )
        self._depth_view = (
            torch.zeros(shape, device=device, dtype=torch.float16) if "depth" in cfg.outputs else None
        )
        self._rgb = wp.from_torch(self._color_view, dtype=wp.vec3ub) if self._color_view is not None else None
        self._depth = wp.from_torch(self._depth_view) if self._depth_view is not None else None

    @override
    def sample(
        self, state: newton.State, *, reset: bool = False, reset_mask: torch.Tensor | None = None
    ) -> None:
        due = camera_refresh_mask(
            self._steps_until_refresh, self.config.update_every, reset=reset, reset_mask=reset_mask
        )
        self._renderer.render(
            state.body_q, self._bodies, None if due is None else wp.from_torch(due), self._rgb, self._depth
        )
        self._frame_index.add_(1 if due is None else due)
