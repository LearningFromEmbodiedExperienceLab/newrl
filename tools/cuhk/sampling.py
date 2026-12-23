"""Measure CUHK RGB sampling and optional chart-local filtering on a baked site."""

import sys
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from scipy.ndimage import median_filter, gaussian_filter
import warp as wp

from newrl.sensors.optix_camera import OptixCameraConfig, StaticRenderer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "interiors"))
from validate import ssim


def clean(src, dest):
    # Never mix colors across charts. Leave tiny charts and sharp edges untouched.
    with np.load(src) as data:
        tiles = data["tiles"]
        texels = data["texels"]
        for n in np.unique(tiles[:-8, 1]):
            if n < 5:
                continue
            offsets = tiles[:-8, 0][tiles[:-8, 1] == n]
            for group in np.array_split(offsets, 1 + len(offsets) * n * n // 250000):
                idx = group[:, None, None] + np.arange(n * n).reshape(n, n)
                x = texels[idx].astype("f")
                y = gaussian_filter(x, (0, 0.8, 0.8, 0))
                weight = np.exp(-np.mean((x - y) ** 2, axis=-1, keepdims=True) / 400)
                texels[idx] = np.rint(x + weight * (y - x))
        np.savez(dest, vertices=data["vertices"], faces=data["faces"], tiles=tiles, texels=texels)


def evaluate(root):
    out = root / "optix"
    frames = np.load(out / "frames.npz")
    ref = frames["reference"]
    path = np.load(root.parent / "path.npz")
    yaw = path["yaw"][6:] / 2
    zero = np.zeros_like(yaw)
    poses = wp.array(
        np.column_stack([path["xyz"][6:], zero, zero, np.sin(yaw), np.cos(yaw)]), dtype=wp.transform
    )
    batch = 1024
    ids = wp.array(np.arange(batch + 24) % 96, dtype=int)
    rgb = wp.empty((batch, 120, 160), dtype=wp.vec3ub)
    depth = wp.empty(rgb.shape, dtype=wp.float16)
    results = []
    for filtered in (False, True):
        surface = out / "surface.npz"
        if filtered:
            surface = out / "filtered.npz"
            clean(out / "surface.npz", surface)
        for samples in (1, 2, 4):
            cfg = OptixCameraConfig(
                surface=str(surface),
                width=160,
                height=120,
                fov_y=2 * np.arctan(0.75),
                pos=(0.0, 0.0, 0.0),
                outputs=("rgb", "depth"),
                rgb_samples=samples,
            )
            renderer = StaticRenderer(cfg, "cuda:0")
            for _ in range(5):
                renderer.render(poses, ids[:batch], None, rgb, depth)
            wp.synchronize()
            np.testing.assert_array_equal(depth[:96].numpy(), frames["depth"])
            x = rgb[:96].numpy().astype("f") / 255
            if not filtered and samples == 1:
                np.testing.assert_array_equal(x, frames["rgb"])
            times = []
            for _ in range(7):
                start = perf_counter()
                for i in range(24):
                    renderer.render(poses, ids[i : i + batch], None, rgb, depth)
                wp.synchronize()
                times.append((perf_counter() - start) / 24)
            g = x.mean(-1)
            result = dict(
                filtered=filtered,
                samples=samples,
                ssim=float(ssim(x, ref)),
                dark_fraction=float((median_filter(g, (1, 3, 3)) - g > 0.2).mean()),
                fps=round(batch / np.median(times)),
            )
            print(root.parent.name, root.name, result, flush=True)
            results.append(result)
            del renderer
    (out / "sampling.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    wp.set_device("cuda:0")
    for folder in sys.argv[1:]:
        evaluate(Path(folder))
