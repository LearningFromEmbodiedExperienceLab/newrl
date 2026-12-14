"""Offline shortest paths and fixed-size batched lookups for the office."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from newrl.terrains.office import OfficeLayout

CELL = 0.15
CLEARANCE = 0.4


def _build(layout: OfficeLayout, lookahead: float) -> dict[str, np.ndarray]:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    from scipy.spatial import cKDTree

    # The switchbacks occupy both storeys. Store their walking surfaces in
    # layer zero and connect only the final riser to layer one.
    extent = np.max([p.high[:2] for p in layout.parts], axis=0)
    size = np.ceil(extent / CELL).astype(int)
    x, y = np.meshgrid(*(np.arange(-n, n + 1) * CELL for n in size), indexing="ij")
    z = np.broadcast_to(np.array(layout.floors)[:, None, None], (2, *x.shape)).copy()
    free = np.zeros_like(z, dtype=bool)
    stairs = np.zeros_like(x, dtype=bool)
    for part in layout.parts:
        if part.kind in ("slab", "balcony"):
            # The decks extend past the facade. Only supported cells can
            # become nodes, including the strip under the open doorway.
            a, b, _ = part.low
            c, d, _ = part.high
            free[part.floor] |= (x >= a) & (x <= c) & (y >= b) & (y <= d)
        elif part.kind in ("step", "landing"):
            a, b, _ = part.low
            c, d, h = part.high
            # At a tread boundary prefer the surface nearer the mouth.
            # Apply identical half-open intervals in both mirrored wells.
            sign = 1 if part.well == "A" else -1
            left, right = sorted((sign * a, sign * c))
            mask = (
                (sign * x >= left - 1e-8)
                & (sign * x < right - 1e-8)
                & (y >= b)
                & (y < d)
            )
            stairs |= mask
            z[0, mask] = h
    free[1, stairs] = False
    parts = [
        *layout.parts,
        *(plant.bounds for plant in layout.plants),
        *(p for r in layout.rooms for p in r.furniture),
        *(p for s in layout.workstations for p in s.parts),
    ]
    for part in parts:
        if part.kind in ("step", "landing", "slab", "balcony"):
            continue
        a, b, bottom = part.low
        c, d, top = part.high
        hit = (
            (x > a - CLEARANCE)
            & (x < c + CLEARANCE)
            & (y > b - CLEARANCE)
            & (y < d + CLEARANCE)
        )
        free[:, hit] &= (z[:, hit] >= top) | (z[:, hit] + 1.3 <= bottom)
    layer, i, j = np.nonzero(free)
    xyz = np.column_stack((x[i, j], y[i, j], z[free]))
    index = np.full(z.shape, -1)
    index[free] = np.arange(len(xyz))
    rise = min(p.high[2] for p in layout.parts if p.kind == "step")
    edges = []
    for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
        dst = index[layer, i + di, j + dj]
        if di and dj:
            dst[(index[layer, i + di, j] < 0) | (index[layer, i, j + dj] < 0)] = -1
        edges.append((np.arange(len(dst)), dst))
    si, sj = np.nonzero(stairs & free[0])
    for di in (-1, 1):
        edges.append((index[0, si, sj], index[1, si + di, sj]))
    a, b = np.hstack(edges)
    keep = (a >= 0) & (b >= 0) & (abs(xyz[a, 2] - xyz[b, 2]) <= rise + 1e-6)
    a, b = a[keep], b[keep]
    graph = csr_matrix(
        (np.linalg.norm(xyz[a] - xyz[b], axis=1), (a, b)), shape=(len(xyz),) * 2
    )
    graph = graph + graph.T
    _, labels = connected_components(graph)
    main = labels == np.bincount(labels).argmax()
    graph = graph[main][:, main]
    xyz = xyz[main]
    tree = cKDTree(xyz)
    mouths = [
        point for well in layout.stairwells for point in (well.entrance, well.exit)
    ]
    landings = [well.landing for well in layout.stairwells]
    floor = np.isin(xyz[:, 2], layout.floors)
    regular = (i[main] % 8 == 0) & (j[main] % 8 == 0) & floor
    goals = np.unique(np.r_[np.flatnonzero(regular), tree.query(landings + mouths)[1]])
    dist, prev = dijkstra(graph, indices=goals, return_predecessors=True)
    dist = dist.astype(np.float32)
    rows = np.arange(len(goals))[:, None]
    prev[rows[:, 0], goals] = goals
    waypoint = np.broadcast_to(np.arange(len(xyz), dtype=np.int32), dist.shape).copy()
    for _ in range(int(np.ceil(lookahead / CELL))):
        waypoint = np.where(
            dist - dist[rows, waypoint] < lookahead, prev[rows, waypoint], waypoint
        )

    # Pack eligible targets by start node, route type and distance band.
    node, g = np.nonzero((dist.T >= 1) & (dist.T <= 10))
    delta = xyz[goals[g], 2] - xyz[node, 2]
    route = np.where(delta == 0, 0, np.where(delta > 0, 1, 2))
    bucket = node * 9 + route * 3 + np.searchsorted([3, 6], dist[g, node])
    counts = np.bincount(bucket, minlength=len(xyz) * 9).reshape(-1, 3, 3)
    if not counts.sum(axis=(1, 2)).all():
        raise ValueError("Office contains nodes without a reachable goal within 1–10 m")
    # Project the base's estimated support point onto the nearest walkable
    # surface, including at the turn between flights.
    dims = (*x.shape, int(np.ceil(layout.floors[1] / CELL)) + 1)
    origin = np.array([x.min(), y.min(), 0], np.float32)
    grid = np.indices(dims).reshape(3, -1).T * CELL + origin
    nearest = tree.query(grid)[1].reshape(dims).astype(np.int32)
    # Use the same voxel rounding as project(), including half-cell ties.
    anchors = np.asarray(layout.spawn_locations, dtype=np.float32)
    cells = np.rint((anchors - origin) / CELL).astype(int)
    spawns = nearest[tuple(cells.T)].astype(np.int64)
    error = np.linalg.norm(xyz[spawns] - anchors, axis=-1)
    if (error > CELL * 2).any() or not floor[spawns].all():
        raise ValueError("Office spawns must be on the connected navigation graph")
    return {
        "xyz": xyz.astype(np.float32),
        "goals": goals,
        "spawns": spawns,
        "anchors": anchors,
        "dist": dist,
        "waypoint": waypoint,
        "counts": counts,
        "candidates": g[np.argsort(bucket)].astype(np.int32),
        "origin": origin,
        "nearest": nearest,
    }


def cache_office_graph(
    layout: OfficeLayout,
    lookahead: float = 1.5,
    directory: Path = Path(".cache/newrl/navigation"),
) -> Path:
    key = sha256(repr((3, layout, CELL, CLEARANCE, lookahead)).encode()).hexdigest()
    path = directory / f"{key}.npz"
    if not path.exists():
        arrays = _build(layout, lookahead)
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=directory, delete=False) as temp:
            np.savez(temp, **arrays)
        Path(temp.name).replace(path)
    return path


class OfficeGraph:
    def __init__(self, path: Path, device: torch.device):
        with np.load(path) as data:
            self.xyz = torch.as_tensor(data["xyz"], device=device)
            self.goals = torch.as_tensor(data["goals"], device=device)
            distances = data["dist"]
            self.max_distance = float(distances.max())
            self.dist = torch.as_tensor(distances, device=device)
            self.waypoint = torch.as_tensor(data["waypoint"], device=device)
            self.origin = torch.as_tensor(data["origin"], device=device)
            self.nearest = torch.as_tensor(data["nearest"], device=device)
            self.candidates = torch.as_tensor(data["candidates"], device=device)
            self.counts = torch.as_tensor(data["counts"], device=device)
            self.anchors = torch.as_tensor(data["anchors"], device=device)
            self.spawns = torch.as_tensor(data["spawns"], device=device)
            starts = data["spawns"]
            eligible = data["counts"][starts].sum(-1) > 0
        self.limit = torch.tensor(self.nearest.shape, device=device) - 1
        self.offset = self.counts.flatten().cumsum(0).view_as(self.counts) - self.counts
        self.starts = torch.as_tensor(
            np.stack([np.argsort(~mask) for mask in eligible.T]), device=device
        )
        self.start_count = torch.as_tensor(eligible.sum(0), device=device)
        weights = torch.tensor([0.40, 0.45, 0.15], device=device)
        self.initial_routes = self._cdf(weights * (self.start_count > 0))
        self.routes = self._cdf(weights * (self.counts.sum(-1) > 0))
        self.bands = self._cdf(
            torch.tensor([0.2, 0.4, 0.4], device=device) * (self.counts > 0)
        )

    @staticmethod
    def _cdf(weights):
        cumulative = weights.cumsum(-1)
        return cumulative[..., :-1] / cumulative[..., -1:].clamp_min(0.01)

    def project(self, ground):
        cell = (
            ((ground - self.origin) / CELL)
            .round()
            .long()
            .clamp_min(0)
            .minimum(self.limit)
        )
        return self.nearest[cell.unbind(-1)].long()

    def sample(self, draws, node=None):
        """Choose route before spawn on reset. Later use only feasible routes here."""
        route_draw, spawn_draw, band_draw, goal_draw = draws.unbind(-1)
        cdf = self.initial_routes if node is None else self.routes[node]
        route = (route_draw[..., None] >= cdf).sum(-1)
        if node is None:
            spawn = self.starts[route, (spawn_draw * self.start_count[route]).long()]
            node = self.spawns[spawn]
        else:
            spawn = None
        band = (band_draw[..., None] >= self.bands[node, route]).sum(-1)
        key = node, route, band
        goal = self.candidates[self.offset[key] + (goal_draw * self.counts[key]).long()]
        return node, goal.long(), route, spawn


def office_probes(scene) -> np.ndarray:
    """Cover the walkable surface at Spot head height, including the stair flights."""
    with np.load(cache_office_graph(scene.terrain.meta["office"])) as graph:
        points = graph["xyz"]
    # Choose a real walkable point near each metre cell's centre.
    cells = np.rint(points)
    order = np.argsort(np.linalg.norm(points - cells, axis=1))
    _, first = np.unique(cells[order], axis=0, return_index=True)
    probes = points[order[first]]
    probes[:, 2] += 0.72
    return probes
