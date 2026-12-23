"""Project Cycles cubemaps onto per-triangle textures and benchmark NewRL OptiX."""

import argparse
import json
from math import atan
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp
from validate import compare, encode, read
from visibility import cubemap

from newrl.sensors.optix_camera import OptixCameraConfig, StaticRenderer


@wp.kernel(enable_backward=False)
def project(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    tiles: wp.array[wp.vec2i],
    owner: wp.array[int],
    sites: wp.array[wp.vec3],
    radius: wp.array3d[float],
    colors: wp.array3d[wp.vec3ub],
    texels: wp.array[wp.vec3ub],
):
    i = wp.tid()
    face = owner[i]
    tile = tiles[face]
    n, local = tile[1], i - tile[0]
    u, v = float(local % n), float(local // n)
    # Pad the diagonal for bilinear filtering and inset edge samples slightly.
    denom = wp.max(float(n - 1), u + v) + 0.3
    u, v = (u + 0.1) / denom, (v + 0.1) / denom
    tri = faces[face]
    p = (1.0 - u - v) * vertices[tri[0]] + u * vertices[tri[1]] + v * vertices[tri[2]]
    acc = wp.vec3(0.0)
    total = float(0.0)
    for site in range(sites.shape[0]):
        delta = p - sites[site]
        r = wp.length(delta)
        f, x, y = cubemap(delta, radius.shape[2])
        f += 6 * site
        for j in range(4):
            a, b = int(x) + j % 2, int(y) + j // 2
            err = (radius[f, b, a] - r) / (0.008 + 0.012 * r)
            # Radial consistency rejects foreground occluders.
            w = (1.0 - wp.abs(x - float(a))) * (1.0 - wp.abs(y - float(b)))
            w /= (0.1 + r * r) * (1.0 + err * err) * (1.0 + err * err)
            c = colors[f, b, a]
            acc += wp.vec3(float(c[0]), float(c[1]), float(c[2])) * w
            total += w
    col = acc / total
    texels[i] = wp.vec3ub(wp.uint8(col[0] + 0.5), wp.uint8(col[1] + 0.5), wp.uint8(col[2] + 0.5))


def bake(root, geometry, output, direct=False):
    geom = np.load(geometry)
    vertices, faces = geom["vertices"], geom["faces"]
    a, b, c = vertices[faces].transpose(1, 0, 2)
    # Bound memory on small tessellated details and large exterior faces.
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    sizes = np.clip(np.ceil(np.sqrt(area2) * 48), 1, 384).astype(np.int32)
    counts = sizes**2
    end = np.cumsum(counts)
    if end[-1] > np.iinfo(np.int32).max:
        raise ValueError("Surface exceeds 32-bit texel offsets")
    tiles = np.stack([end - counts, sizes], axis=1).astype(np.int32)
    owner = np.repeat(np.arange(len(faces), dtype=np.int32), counts)
    if direct:
        from scipy.ndimage import map_coordinates

        atlas = np.load(root / "atlas.npz")
        settings = json.loads((root / "render.json").read_text())
        texels = np.empty((len(owner), 3), np.uint8)
        image = atlas["radiance"]
        uv = atlas["uv"]
        if uv.shape != (len(faces), 3, 2) or not np.isfinite(uv).all():
            raise ValueError("Invalid atlas coordinates")
        for start in range(0, len(owner), 262144):
            rows = slice(start, start + 262144)
            ids = owner[rows]
            local = np.arange(start, start + len(ids)) - tiles[ids, 0]
            n = sizes[ids]
            u, v = local % n, local // n
            denom = np.maximum(n - 1, u + v) + 0.3
            u, v = (u + 0.1) / denom, (v + 0.1) / denom
            coords = np.einsum("ij,ijk->ki", np.stack([1 - u - v, u, v], axis=1), uv[ids])
            pixels = coords[::-1] * image.shape[0] - 0.5
            linear = np.stack(
                [
                    map_coordinates(channel, pixels, order=1, mode="nearest")
                    for channel in image.transpose(2, 0, 1)
                ],
                axis=1,
            )
            texels[rows] = encode(linear * 2 ** settings["exposure"])
        np.savez(output, vertices=vertices, faces=faces, tiles=tiles, texels=texels)
        return
    cap = np.load(root / "capsule.npz")
    radii = cap["probes_rad_cm"]
    size = radii.shape[-1]
    texels = wp.empty(len(owner), dtype=wp.vec3ub)
    wp.launch(
        project,
        dim=len(owner),
        inputs=[
            wp.array(vertices, dtype=wp.vec3),
            wp.array(faces, dtype=wp.vec3i),
            wp.array(tiles, dtype=wp.vec2i),
            wp.array(owner, dtype=int),
            wp.array(cap["probes_pos_m"], dtype=wp.vec3),
            wp.array(radii.reshape(-1, size, size) / 100, dtype=float),
            wp.array(cap["probes_rgb_u8"].reshape(-1, size, size, 3), dtype=wp.vec3ub),
            texels,
        ],
    )
    np.savez(output, vertices=vertices, faces=faces, tiles=tiles, texels=texels.numpy())


def benchmark(root, folder, direct=False, *, rgb_samples=1):
    path = np.load(root / "path.npz")
    if direct:
        settings = json.loads((root / "render.json").read_text())
        colors, depths = zip(*(read(root, f"ref-{i}", settings) for i in range(len(path["xyz"]))))
        reference = np.stack(colors).astype(np.float32) / 255
        z = np.stack(depths)
    else:
        ref = np.load(root / "frames.npz")
        reference, z = ref["reference"], ref["reference_z"]
    n, h, w = z.shape
    if json.loads((root / "render.json").read_text())["horizontal_fov"] != 90:
        raise ValueError("Expected a 90 degree horizontal field of view")
    cfg = OptixCameraConfig(
        rgb_samples=rgb_samples,
        surface=str(folder / "surface.npz"),
        pos=(0.0, 0.0, 0.0),
        width=w,
        height=h,
        fov_y=2 * atan(h / w),
        outputs=("rgb", "depth"),
    )
    renderer = StaticRenderer(cfg, "cuda:0")
    yaw = path["yaw"] / 2
    zero = np.zeros_like(yaw)
    poses = wp.array(np.column_stack([path["xyz"], zero, zero, np.sin(yaw), np.cos(yaw)]), dtype=wp.transform)
    batch = 1024
    indices = wp.array(np.arange(batch + 24) % n, dtype=int)
    rgb = wp.empty((batch, h, w), dtype=wp.vec3ub)
    depth = wp.empty((batch, h, w), dtype=wp.float16)

    def render(i):
        renderer.render(poses, indices[i : i + batch], None, rgb, depth)

    for i in range(4):
        render(i)
    wp.synchronize()
    samples = []
    for _ in range(7):
        start = perf_counter()
        for i in range(24):
            render(i)
        wp.synchronize()
        samples.append((perf_counter() - start) * 1000 / 24)
    render(0)
    d = depth[:n].numpy().astype(np.float32)
    metrics = compare(folder, rgb[:n].numpy().astype(np.float32) / 255, d, reference, z, renderer="OptiX")
    near = (z > 0) & (z < 1)
    metrics.update(
        rgb_samples=rgb_samples,
        batch=batch,
        samples_ms=samples,
        fps=round(batch * 1000 / np.median(samples)),
        near_miss=float(((d[near] == 0) | (d[near] > 1.5)).mean()),
    )
    print(root.name, metrics, flush=True)
    (folder / "result.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    folder = args.root / "optix"
    folder.mkdir(exist_ok=True)
    with wp.ScopedDevice("cuda:0"):
        bake(args.root, args.geometry or args.root / "geometry.npz", folder / "surface.npz", args.direct)
        benchmark(args.root, folder, args.direct)
