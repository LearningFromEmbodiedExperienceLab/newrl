"""Extend the existing farthest-point sites while keeping the held-out flight fixed."""
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def densify(root, spacing=0.4):
    with np.load(root / "navigation.npz") as data:
        nav = dict(data)
    xyz = nav["xyz"]
    graph = csr_matrix((nav["costs"], nav["indices"], nav["indptr"]), shape=(len(xyz),)*2)
    sites = nav["sites"].tolist()
    nearest = dijkstra(graph, indices=sites, min_only=True)
    while nearest.max() > spacing:
        sites.append(nearest.argmax())
        nearest = np.minimum(nearest, dijkstra(graph, indices=sites[-1]))
    offset = nav["probes"][0] - xyz[sites[0]]
    nav.update(sites=sites, probes=xyz[sites] + offset)
    print(root, len(sites), "probes", flush=True)
    np.savez(root / "navigation.npz", **nav)


if __name__ == "__main__":
    densify(Path(sys.argv[1]))
