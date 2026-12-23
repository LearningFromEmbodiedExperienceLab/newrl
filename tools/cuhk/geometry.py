"""Convert CUHK Roam's site groups to a static triangle mesh in local metres."""

import json
from pathlib import Path
import sys

import numpy as np
import trimesh

root = Path(sys.argv[1])
data = json.loads((root / "scene.json").read_text())
rng = np.random.default_rng(77)
parts = []
collision = []
chapel = data["site"] == "chapel"
az = data["az"]
c, s = np.cos(az), np.sin(az)
rotation = np.array([[c, s, 0], [0, 0, 1], [s, -c, 0]])


def local(p):
    return (p - data["origin"]) @ rotation


def add(tri, color, density, physical=True, material=0):
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    keep = (area > 1e-8) & (tri[:, :, 2].max(1) > (-2.5 if chapel else -0.01))
    if physical:
        collision.append(tri[keep])
    size = np.clip(np.ceil(np.sqrt(area) * density), 2, 512)
    parts.append(
        (
            tri[keep],
            np.broadcast_to(color, (len(tri), 3))[keep],
            size[keep],
            np.full(keep.sum(), material, dtype="i"),
        )
    )


for part in data["parts"]:
    if part["opacity"] == 0 or part["map"] or part["shader"] == "blPlaza":
        continue
    pos = np.array(part["pos"]).reshape(-1, 3)
    faces = np.array(part["idx"] if part["idx"] else np.arange(len(pos))).reshape(-1, 3)
    m = np.array(part["transforms"]).reshape(-1, 4, 4)
    points = local(pos @ m[:, :3, :3] + m[:, None, 3, :3])
    tri = points[:, faces].reshape(-1, 3, 3)
    colors = np.array(part["tints"]).reshape(-1, 1, 3)
    if part["colors"]:
        colors = colors * np.array(part["colors"]).reshape(-1, 3)[faces].mean(axis=1)
    colors = np.broadcast_to(colors, (len(m), len(faces), 3)).reshape(-1, 3)
    style = {"ccc0": 2, "ccc1": 3, "ccc2": 4, "blPane": 4, "ccc3": 5}.get(part["shader"], 0)
    if part["type"] == "SphereGeometry":
        style = 5
    if part["shader"] == "blPane":
        colors = [0.10, 0.29, 0.53]
    elif part["type"] == "PlaneGeometry":
        continue
    add(
        tri,
        colors,
        (55 if style in (2, 3, 4) else 19) if chapel else (22 if style == 4 else 12),
        part["type"] not in ("TubeGeometry", "SphereGeometry", "IcosahedronGeometry"),
        style,
    )

# Replace the browser's camera-aligned crowns by static, irregular clusters.
cards = np.asarray(data["leafCards"])
centers = local(cards[:, :3])
sphere = trimesh.creation.icosphere(subdivisions=1)
offset = sphere.vertices[None, :, :] * rng.uniform(0.82, 1.13, (len(cards), len(sphere.vertices), 1))
offset *= cards[:, None, [3, 3, 4]] * 0.59
canopy = (centers[:, None] + offset)[:, sphere.faces].reshape(-1, 3, 3)
tints = cards[:, 5:8].repeat(len(sphere.faces), axis=0) * rng.uniform(0.84, 1.55, (len(canopy), 1))
add(canopy, tints, 3, False, 6)
# Fixed leaf sprays break up the opaque cores without introducing alpha-tested geometry.
owners = np.repeat(np.arange(len(cards)), np.clip((cards[:, 3] * cards[:, 4] * 32).astype(int), 8, 170))
directions = rng.normal(size=(len(owners), 3))
directions /= np.linalg.norm(directions, axis=1)[:, None]
spread = cards[owners][:, [3, 3, 4]]
starts = centers[owners] + directions * spread * rng.uniform(0.45, 0.78, (len(owners), 1))
tangent = np.cross(directions, rng.normal(size=starts.shape))
tangent /= np.linalg.norm(tangent, axis=1)[:, None]
w = np.clip(spread[:, 0:1] * 0.072, 0.038, 0.155)
leaves = np.stack(
    [starts - directions * w, starts + directions * w + tangent * w, starts + directions * w - tangent * w],
    axis=1,
)
add(leaves, cards[owners, 5:8] * rng.uniform(0.85, 2.2, (len(owners), 1)), 2, False, 6)


# A continuous physics deck and tiled, higher-resolution paving for the visual mesh.
def floor(x, y):
    a, b = np.meshgrid(x, y)
    p = np.stack([a, b, np.zeros_like(a)], axis=2)
    return (
        np.stack([p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1]], axis=2)
        .reshape(-1, 4, 3)[:, [[0, 1, 2], [0, 2, 3]]]
        .reshape(-1, 3, 3)
    )


if not chapel:
    collision.append(floor([-17, 226], [-22, 22]))
    ground = floor(np.arange(-17, 227, 3), np.linspace(-22, 22, 17))
    add(ground, [0.32, 0.33, 0.34], np.where(abs(ground[:, :, 1].mean(1)) < 10, 40, 12), False, 1)
tri, colors, sizes, materials = [np.concatenate(v) for v in zip(*parts)]
sizes = sizes.astype(np.int32)
print("triangles", len(tri), "texels", np.sum(sizes**2), "collision", sum(map(len, collision)))
# Square lightmap charts sorted by size. Inset each tile to isolate the bake margin.
order = np.argsort(-sizes)
extent = 8192
x = y = row = 0
xy = np.empty((len(sizes), 2), np.int32)
for i in order:
    w = int(sizes[i]) + 2
    if x + w > extent:
        x, y, row = 0, y + row, 0
    xy[i] = x + 1, y + 1
    x += w
    row = max(row, w)
height = ((y + row + 63) // 64) * 64
print("atlas", extent, height)
uv = (xy[:, None, :] + np.array([[0, 0], [1, 0], [0, 1]]) * sizes[:, None, None]) / [extent, height]
np.savez(
    root / "model.npz",
    tri=tri.astype("f"),
    colors=colors.astype("f"),
    sizes=sizes,
    xy=xy,
    uv=uv.astype("f"),
    width=extent,
    height=height,
    materials=materials,
    site=data["site"],
    dusk=np.array(data["dusk"]) @ rotation,
    sun=np.array(data["sun"]) @ rotation,
)
v, f = np.unique(np.concatenate(collision).reshape(-1, 3).astype("f"), axis=0, return_inverse=True)
np.savez(root / "geometry.npz", vertices=v, faces=f.reshape(-1, 3).astype("i"))
