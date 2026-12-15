"""Generate static collision meshes, navigation graphs, probe sites and held-out camera paths."""
import argparse
from pathlib import Path

import numpy as np
import trimesh
import warp as wp
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


@wp.kernel
def _walk(mesh: wp.uint64, samples: wp.array[wp.vec3], result: wp.array2d[float],
          radius: float, height: float, step: float):
    i = wp.tid()
    # Each ray covers one vertical bin. A standing robot cannot fit two floors in one bin.
    p = samples[i]
    hit = wp.mesh_query_ray(mesh, p, wp.vec3(0., 0., -1.), 0.501)
    if not hit.result or wp.abs(hit.normal[2]) < 0.81915:
        return
    p[2] -= hit.t
    # Reject lower layers under rugs and overlapping floor trim, including across bin boundaries.
    above = wp.mesh_query_ray(mesh, p + wp.vec3(0., 0., 0.05), wp.vec3(0., 0., -1.), 0.0499)
    if above.result:
        return
    # Cover the body with overlapping spheres. Ignore the foot region on small steps.
    margin = float(2.0)
    for j in range(5):
        z = step + radius + (height - step - 2.0 * radius) * float(j) / 4.0
        center = p + wp.vec3(0., 0., z)
        near = wp.mesh_query_point_no_sign(mesh, center, 1.5)
        if near.result:
            q = wp.mesh_eval_position(mesh, near.face, near.u, near.v)
            margin = wp.min(margin, wp.length(center - q))
    if margin >= radius:
        result[i, 0] = p[2]
        result[i, 1] = margin


def prepare(root, bounds, cell, radius, height, step, eye, spacing, frames, no_probes=False):
    if frames < 8 or frames % 8 or frames > 256:
        raise ValueError("Choose a multiple of eight frames from 8 to 256 for the report and camera batch")
    if min(cell, radius, height, eye, spacing) <= 0 or not 0 < step < height or height < step + 2 * radius:
        raise ValueError("Check cell size, clearance dimensions, eye height and probe spacing")
    with np.load(root / "geometry.npz") as data:
        v, f = data["vertices"], data["faces"]
    surface = trimesh.Trimesh(v, f, process=False)
    surface.update_faces(surface.unique_faces())
    surface.remove_unreferenced_vertices()
    surface.export(root / "collision.ply")
    mesh = wp.Mesh(wp.array(surface.vertices, dtype=wp.vec3), wp.array(surface.faces.ravel(), dtype=int))
    low, high = np.array(bounds).reshape(2, 3) if bounds else surface.bounds
    xy = [np.arange(a, b, cell) for a, b in zip(low[:2], high[:2])]
    samples = np.stack(np.meshgrid(*xy, np.arange(low[2] + 0.5, high[2] + 0.5, 0.5),
                                   indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    out = wp.zeros((len(samples), 2), dtype=float)
    wp.launch(_walk, len(samples), inputs=[mesh.id, wp.array(samples, dtype=wp.vec3), out, radius, height, step])
    z, margin = out.numpy().T
    valid = (margin > 0) & (z >= low[2]) & (z <= high[2])
    xyz = np.column_stack((samples[valid, :2], z[valid]))
    grid = np.rint((xyz[:, :2] - low[:2]) / cell).astype(int)
    # Include diagonals only if the two side cells offer compatible footholds.
    a, b = cKDTree(xyz).query_pairs(np.hypot(1.42 * cell, step), output_type="ndarray").T
    delta = np.abs(grid[a] - grid[b])
    keep = (delta.max(1) == 1) & (abs(xyz[a, 2] - xyz[b, 2]) <= step)
    a, b = a[keep], b[keep]
    columns = {}
    for (x, y), h in zip(grid, xyz[:, 2]):
        columns.setdefault((x, y), []).append(h)
    def supported(i, j):
        return any(max(abs(h - xyz[i, 2]), abs(h - xyz[j, 2])) <= step
                   for h in columns.get((grid[i, 0], grid[j, 1]), []))
    keep = [supported(i, j) and supported(j, i) for i, j in zip(a, b)]
    a, b = a[keep], b[keep]
    costs = np.linalg.norm(xyz[a] - xyz[b], axis=1)
    graph = csr_matrix((costs, (a, b)), shape=(len(xyz), len(xyz)))
    graph += graph.T
    _, labels = connected_components(graph)
    main = labels == np.bincount(labels).argmax()
    graph = graph[main][:, main]
    xyz = xyz[main]
    if len(xyz) < 10:
        raise ValueError("No connected walking area. Inspect bounds and clearance.")
    # Geodesic farthest-point coverage keeps separate probes on opposite sides of walls.
    sites = [] if no_probes else [0]
    nearest = dijkstra(graph, indices=0)
    while sites and nearest.max() > spacing:
        sites.append(nearest.argmax())
        nearest = np.minimum(nearest, dijkstra(graph, indices=sites[-1]))
    probes = xyz[sites].copy()
    probes[:, 2] += eye
    np.savez(root / "navigation.npz", xyz=xyz, indptr=graph.indptr, indices=graph.indices,
             costs=graph.data, clearance=margin[valid][main], sites=sites, probes=probes)
    start = dijkstra(graph, indices=0).argmax()
    dist, prev = dijkstra(graph, indices=start, return_predecessors=True)
    path = [dist.argmax()]
    while path[-1] != start:
        path.append(prev[path[-1]])
    path.reverse()
    t = (np.arange(frames) + 0.5) * dist.max() / frames
    pos = np.stack([np.interp(t, dist[path], coord) for coord in xyz[path].T], -1)
    pos[:, 2] += eye + 0.045 * np.sin(t * 2.0)
    direction = np.gradient(gaussian_filter1d(pos, frames / 20, axis=0), axis=0)
    yaw = np.unwrap(np.arctan2(direction[:, 1], direction[:, 0]))
    np.savez(root / "path.npz", xyz=pos, yaw=yaw, path=path, length=dist.max())
    print(root.name, len(surface.faces), "faces", len(xyz), "nodes", len(sites), "probes",
          xyz.min(0), xyz.max(0), dist.max(), "m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--no-probes", action="store_true")
    parser.add_argument("--bounds", nargs=6, type=float)
    for name, default in dict(cell=0.10, radius=0.30, height=0.90, step=0.20,
                              eye=0.72, spacing=0.75, frames=96).items():
        parser.add_argument("--" + name, type=type(default), default=default)
    prepare(**vars(parser.parse_args()))
