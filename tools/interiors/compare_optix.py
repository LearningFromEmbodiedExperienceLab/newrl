"""Time the same OptiX camera rays with online probe blending and surface textures."""

import sys
from math import atan
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp
import warp_optix as wo
from visibility import probe_color

from newrl.sensors.optix_camera import OptixCameraConfig, StaticRenderer


@wp.kernel(module="unique", enable_backward=False)
def probes(
    mesh: wp.uint64,
    poses: wp.array[wp.transform],
    bodies: wp.array[int],
    mount: wp.transform,
    focal: float,
    sites: wp.array[wp.vec3],
    indices: wp.array2d[wp.int64],
    radius: wp.array3d[float],
    colors: wp.array3d[wp.vec3ub],
    rgb: wp.array3d[wp.vec3ub],
    depth: wp.array3d[wp.float16],
):
    i, y, x = wp.tid()
    j = bodies[i]
    pose = poses[j] * mount
    origin = wp.transform_get_translation(pose)
    ray = wp.vec3(
        1.0,
        (float(depth.shape[2] - 1) * 0.5 - float(x)) / focal,
        (float(depth.shape[1] - 1) * 0.5 - float(y)) / focal,
    )
    direction = wp.transform_vector(pose, ray)
    hit = wo.accel_query_ray(mesh, origin, direction, 1.0e6)
    depth[i, y, x] = wp.float16(0.0)
    rgb[i, y, x] = wp.vec3ub(wp.uint8(172), wp.uint8(204), wp.uint8(235))
    if hit.result:
        if hit.t > 0.0 and hit.t <= 8.0:
            depth[i, y, x] = wp.float16(wp.max(hit.t, 5.960464477539063e-8))
        c = probe_color(origin + direction * hit.t, origin, j, sites, indices, radius, colors)
        rgb[i, y, x] = wp.vec3ub(wp.uint8(c[0] + 0.5), wp.uint8(c[1] + 0.5), wp.uint8(c[2] + 0.5))


def compare(root):
    path = np.load(root / "path.npz")
    yaw = path["yaw"] / 2
    zero = np.zeros_like(yaw)
    poses = wp.array(np.column_stack([path["xyz"], zero, zero, np.sin(yaw), np.cos(yaw)]), dtype=wp.transform)
    cfg = OptixCameraConfig(
        surface=str(root / "optix/surface.npz"),
        pos=(0.0, 0.0, 0.0),
        width=160,
        height=120,
        fov_y=2 * atan(120 / 160),
        outputs=("rgb", "depth"),
    )
    renderer = StaticRenderer(cfg, "cuda:0")
    cap = np.load(root / "capsule.npz")
    sites = cap["probes_pos_m"]
    ids = np.argsort(np.linalg.norm(path["xyz"][:, None] - sites, axis=-1), axis=1)[:, :4].copy()
    radii = cap["probes_rad_cm"]
    size = radii.shape[-1]
    params = [
        wp.array(sites, dtype=wp.vec3),
        wp.array(ids, dtype=wp.int64),
        wp.array(radii.reshape(-1, size, size) / 100, dtype=float),
        wp.array(cap["probes_rgb_u8"].reshape(-1, size, size, 3), dtype=wp.vec3ub),
    ]
    pipeline = wo.Pipeline(probes, device="cuda:0")
    batch = 1024
    indices = wp.array(np.arange(batch + 24) % len(yaw), dtype=int)
    rgb = wp.empty((batch, 120, 160), dtype=wp.vec3ub)
    depth = wp.empty((batch, 120, 160), dtype=wp.float16)

    def render(method, i):
        bodies = indices[i : i + batch]
        if method == 0:
            wo.launch(
                pipeline,
                dim=depth.shape,
                inputs=[renderer.mesh.id, poses, bodies, renderer.mount, renderer.focal, *params, rgb, depth],
            )
        else:
            renderer.render(poses, bodies, None, rgb, depth)

    times = np.empty((2, 7))
    for method in (0, 1):
        for i in range(4):
            render(method, i)
        if method == 0:
            reference = depth.numpy().copy()
        else:
            np.testing.assert_array_equal(depth.numpy(), reference)
    for group in range(7):
        for method in (0, 1) if group % 2 == 0 else (1, 0):
            start = perf_counter()
            for i in range(24):
                render(method, i)
            wp.synchronize()
            times[method, group] = (perf_counter() - start) / 24
    print(root.name, *np.rint(batch / np.median(times, axis=1)).astype(int), flush=True)


if __name__ == "__main__":
    with wp.ScopedDevice("cuda:0"):
        for name in sys.argv[1:]:
            compare(Path(name))
