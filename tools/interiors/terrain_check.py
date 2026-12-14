"""Load a cooked scene through NewRL and check support below every route node."""
import sys
from pathlib import Path

import newton
import numpy as np
import warp as wp

from newrl.terrains import MeshTerrainConfig
from newrl.terrains.core import warp_mesh


@wp.kernel
def support(mesh: wp.uint64, nodes: wp.array[wp.vec3], error: wp.array[float]):
    i = wp.tid()
    hit = wp.mesh_query_ray(mesh, nodes[i] + wp.vec3(0., 0., 0.05), wp.vec3(0., 0., -1.), 0.1)
    error[i] = wp.abs(hit.t - 0.05) if hit.result else 1.0


def check(root):
    nodes = np.load(root / "navigation.npz")["xyz"]
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    terrain = MeshTerrainConfig(source=root / "collision.ply").build(builder)
    model = builder.finalize(device="cuda:0")
    mesh = warp_mesh(terrain.mesh, model.device)
    err = wp.empty(len(nodes), dtype=float, device=model.device)
    wp.launch(support, len(nodes), inputs=[mesh.id, wp.array(nodes, dtype=wp.vec3, device=model.device), err],
              device=model.device)
    worst = err.numpy().max()
    print(root.name, model.shape_count, "shapes,", len(nodes), "nodes, max support error (m)", worst)
    if model.shape_count != 1 or not worst < 0.001:
        raise ValueError("Terrain mismatch")


if __name__ == "__main__":
    for path in sys.argv[1:]:
        check(Path(path))
