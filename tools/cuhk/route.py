"""Validate the source walking route and generate a repeating stone texture."""

import sys
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from PIL import Image, ImageDraw

root = Path(sys.argv[1])
nav = np.load(root / "navigation.npz")
xyz = nav["xyz"]
tree = cKDTree(xyz[:, :2])
data = json.loads((root / "scene.json").read_text())
chapel = data["site"] == "chapel"
x = np.linspace(30.22, 20.21, 96) if chapel else np.linspace(198, 15.85, 96)
route = np.column_stack([x, (0.55 if chapel else 2.4) * np.sin((x - 15.85) / 19)])
dist, idx = tree.query(route)
assert dist.max() < 0.19 and np.max(abs(xyz[idx, 2])) < 0.02
graph = csr_matrix((nav["costs"], nav["indices"], nav["indptr"]), shape=(len(xyz),) * 2)
cost = dijkstra(graph, indices=idx[0])
assert np.isfinite(cost[idx]).all()
print("Geodesic", cost[idx[-1]], "max offset", dist.max())
if chapel:
    dist, steps = tree.query(np.column_stack([np.linspace(30.5, 33.1, 27), np.zeros(27)]))
    assert dist.max() < 0.01 and np.isfinite(cost[steps]).all()
    levels = np.unique(np.round(-xyz[steps, 2] / 0.156))
    np.testing.assert_array_equal(levels, np.arange(8))
    np.testing.assert_allclose(xyz[steps, 2], np.round(xyz[steps, 2] / 0.156) * 0.156, atol=0.003)
    assert graph[steps[:-1], steps[1:]].min() > 0
shots = np.array(data["shots"])
a = np.r_[shots[:, 2], np.arctan(np.gradient(route[:, 1], x))]
xy = np.vstack([shots[:, :2], route])
np.savez(root / "path.npz", xyz=np.column_stack([xy, np.full(len(xy), 1.45)]), yaw=np.pi + a)
if chapel:
    sys.exit(0)
rng = np.random.default_rng(12)
u, v = np.meshgrid(np.arange(2048, dtype="f") / 2048 * 40, np.arange(4096, dtype="f") / 4096 * 50)
stone = rng.normal(151, 7, (50, 40))[v.astype(int), u.astype(int)] + rng.normal(0, 9, u.shape)
stone[np.minimum(abs(u % 1 - 0.5), abs(v % 1 - 0.5)) > 0.48] *= 0.9
stone[(u % 1 < 0.031) | (v % 1 < 0.022)] *= 0.7
border = (abs(v - 25) > 7) & (abs(v - 25) < 9)
motif = Image.new("L", (128, 128))
ImageDraw.Draw(motif).line(
    [(0, 12), (116, 12), (116, 116), (12, 116), (12, 39), (89, 39), (89, 89), (39, 89), (39, 65), (64, 65)],
    fill=1,
    width=11,
)
key = np.array(motif)
stone[border] *= (
    0.64 + 0.82 * key[(u[border] * 64).astype(int) % 128, (abs(v[border] - 25) * 128).astype(int) % 128]
)
# Single transverse band in front of the library.
band = (abs(u - 15) < 1) & (abs(v - 25) < 10)
stone[band] *= 0.64 + 0.82 * key[(u[band] * 64).astype(int) % 128, (v[band] * 100).astype(int) % 128]
Image.fromarray(np.clip(stone, 0, 255).astype("uint8")).save(root / "stone.png")
