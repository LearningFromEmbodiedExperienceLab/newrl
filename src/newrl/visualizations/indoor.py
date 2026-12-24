"""Convert triangle-local lightmaps to one browser texture for a small interior."""

import math

import numpy as np

from newrl.scenes import surface_path


def indoor_mesh(surface):
    with np.load(surface_path(surface)) as data:
        points = data["vertices"][data["faces"]]
        tiles = data["tiles"].astype(np.int64)
        texels = data["texels"]
    offsets, sizes = tiles.T
    if (
        len(points) != len(tiles)
        or not len(points)
        or sizes.min() < 1
        or sizes.max() > 8192
        or offsets.min() < 0
        or np.any(offsets + sizes**2 > len(texels))
    ):
        raise ValueError("Invalid indoor lightmap tiles")
    width = max(int(sizes.max()), math.ceil(math.sqrt(int(sizes @ sizes))))
    if width > 8192:
        raise ValueError("Indoor surface exceeds the viewer's single atlas limit")
    xy = np.empty((len(points), 2), dtype=np.int32)
    x = y = row = 0
    for i in np.argsort(-sizes):
        n = int(sizes[i])
        if x + n > width:
            x, y, row = 0, y + row, 0
        xy[i] = x, y
        x += n
        row = max(row, n)
    height = y + row
    if height > 8192:
        raise ValueError("Indoor surface exceeds the viewer's single atlas limit")
    atlas = np.zeros((height, width, 4), dtype=np.uint8)
    atlas[:, :, 3] = 255
    for (x, y), (offset, n) in zip(xy, tiles):
        atlas[y : y + n, x : x + n, :3] = texels[offset : offset + n * n].reshape(n, n, 3)
    # As in OptiX, barycentrics (0,0), (1,0), (0,1) land on texel centers.
    corners = np.array([[0, 0], [1, 0], [0, 1]])
    uv = (xy[:, None] + 0.5 + corners * (sizes[:, None, None] - 1)) / [width, height]
    return points, uv, atlas


def navigation_lines(path):
    with np.load(path) as graph:
        xyz = graph["xyz"]
        src = np.repeat(np.arange(len(xyz)), np.diff(graph["indptr"]))
        dst = graph["indices"]
        edges = np.column_stack((src, dst))[src < dst]
        return xyz[edges]
