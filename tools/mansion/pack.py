"""Pack the radiance atlas and test the same RGB sampling used by Spot."""

import sys
from pathlib import Path
import numpy as np
import warp as wp
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "interiors"))
from validate import encode
from surface import benchmark

root = Path(sys.argv[1])
out = root / "optix"
model = np.load(out / "geometry.npz")
atlas = np.load(out / "radiance.npy", mmap_mode="r")
xy, n = model["xy"], model["sizes"]
end = np.cumsum(n * n)
tiles = np.column_stack([end - n * n, n]).astype("i")
texels = np.empty((end[-1], 3), "uint8")
# Each lower-left half-tile is a chart. Reflect the unused half over its hypotenuse.
for size in np.unique(n):
    ids = np.flatnonzero(n == size)
    u, v = np.meshgrid(np.arange(size), np.arange(size))
    u, v = np.minimum(u, size - 1 - v).ravel(), np.minimum(v, size - 1 - u).ravel()
    for chunk in np.array_split(ids, min(len(ids), 1 + len(ids) * size**2 // 300000)):
        x, y = xy[chunk].T
        rgb = atlas[y[:, None] + v, x[:, None] + u]
        block = encode(rgb).reshape(len(chunk), size, size, 3).astype("f")
        if size >= 5:
            smooth = gaussian_filter(block, (0, 0.8, 0.8, 0))
            block += (smooth - block) * np.exp(-np.mean((smooth - block) ** 2, axis=-1, keepdims=True) / 400)
        texels[tiles[chunk, 0, None] + np.arange(size**2)] = np.rint(block.reshape(len(chunk), -1, 3))
np.savez(out / "surface.npz", vertices=model["vertices"], faces=model["faces"], tiles=tiles, texels=texels)
with wp.ScopedDevice("cuda:0"):
    benchmark(root, out, direct=True, rgb_samples=2)
