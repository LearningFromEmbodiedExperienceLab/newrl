"""Guided point navigation on a cooked indoor floor."""

from dataclasses import dataclass, field
from typing import ClassVar, override

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch

from newrl.core.mdp import PlaybackChoice, RewardBounds
from newrl.core.markers import Marker
from newrl.utils.math import quat_from_yaw, quat_mul
from .mdp import LocomotionMDP


def routes(path, seed):
    """Sample short, medium and long trips, favoring clearance at corners."""
    with np.load(path) as data:
        xyz = data["xyz"]
        margin = data["clearance"]
        graph = csr_matrix((data["costs"], data["indices"], data["indptr"]), shape=(len(xyz),) * 2)
    safe = np.flatnonzero(margin >= 0.63)
    if len(safe) < 2:
        raise ValueError("Need safe indoor spawn nodes")
    graph.data *= 1 + 4 * np.maximum(0, 0.63 - margin[graph.indices])
    rng = np.random.default_rng(seed)
    banks = [[], [], []]
    for src in rng.choice(safe, 64, replace=len(safe) < 64):
        dist, prev = dijkstra(graph, indices=src, return_predecessors=True)
        for bank, (lo, hi) in zip(banks, ((2.5, 4.5), (5, 9), (10, 17))):
            choices = safe[(dist[safe] >= lo) & (dist[safe] < hi)]
            if not len(choices):
                continue
            for dst in rng.choice(choices, 8):
                chain = [dst]
                while chain[-1] != src:
                    chain.append(prev[chain[-1]])
                p = xyz[chain[::-1], :2]
                length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
                t = np.arange(88) * 0.2
                bank.append(np.stack([np.interp(t, length, c) for c in p.T], axis=1))
    count = min(map(len, banks))
    if not count:
        raise ValueError("Indoor graph has no routes for one or more distance bands")
    return np.array([bank[:count] for bank in banks], dtype="f")


@dataclass
class IndoorNavigation(LocomotionMDP):
    route_seed: int = 123
    fixed_level: int | None = None
    root_yaw_noise: float = 0.48
    root_xy_noise: float = 0.04
    _paths: torch.Tensor = field(init=False, repr=False, compare=False)
    _base: int = field(init=False, repr=False)

    @override
    def _initialize(self, scene):
        bound = super()._initialize(scene)
        if self.fixed_level not in (None, 0, 1, 2):
            raise ValueError("Expected level 0, 1 or 2")
        bound._paths = torch.as_tensor(
            routes(scene.terrain.meta["navigation"], self.route_seed), device=bound._nominal_pose.device
        )
        (bound._base,), _ = scene.entities[self.entity].find_bodies(self.root_body)
        bound._spawn_locations = None
        return bound

    @override
    def playback_settings(self):
        return {
            "route": PlaybackChoice(
                "Route length",
                ("Auto", "Short", "Medium", "Long"),
                "Auto" if self.fixed_level is None else ("Short", "Medium", "Long")[self.fixed_level],
            )
        }

    @override
    def apply_playback_settings(self, values):
        choice = values["route"]
        self.fixed_level = None if choice == "Auto" else ("Short", "Medium", "Long").index(choice)

    @override
    def visualizations(self):
        return (*super().visualizations(), RouteMarkers())

    @override
    def initial_state(self, num_envs, action_dim, device):
        state = super().initial_state(num_envs, action_dim, device)
        for key in ("route", "level", "index"):
            state[key] = torch.zeros_like(state["reset_rng"])
        for key, size in (
            ("goal", 2),
            ("waypoint", 2),
            ("speed", 1),
            ("velocity_command", 3),
            ("distance", 1),
        ):
            state[key] = torch.zeros((num_envs, size), device=device)
        state["arrived"] = torch.zeros_like(state["level"], dtype=torch.bool)
        return state

    @property
    @override
    def replay_fields(self):
        return (
            *super().replay_fields,
            "route",
            "level",
            "index",
            "goal",
            "waypoint",
            "speed",
            "velocity_command",
            "distance",
            "arrived",
        )

    def _guide(self, pose, state, ids):
        xy = pose[..., :2]
        route = state["route"][ids]
        index = state["index"][ids]
        candidates = (index + torch.arange(7, device=pose.device)).clamp_max(self._paths.shape[2] - 1)
        paths = self._paths.flatten(0, 1)
        d = (paths[route, candidates] - xy.unsqueeze(-2)).square().sum(-1)
        index = index + d.argmin(-1, keepdim=True)
        target = paths[route.squeeze(-1), (index.squeeze(-1) + 5).clamp_max(paths.shape[1] - 1)]
        dx, dy = (target - xy).unbind(-1)
        x, y, z, w = pose[..., 3:7].unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
        angle = torch.atan2(dy, dx) - yaw
        speed = state["speed"][ids]
        state["index"][ids] = index
        state["waypoint"][ids] = target
        state["velocity_command"][ids] = (
            torch.stack((angle.cos(), angle.sin(), torch.zeros_like(angle)), -1) * speed
        )
        state["distance"][ids] = (state["goal"][ids] - xy).norm(dim=-1, keepdim=True)
        state["arrived"][ids] = state["distance"][ids] < 0.5

    @override
    def prepare_reset(self, mdp_state, ids):
        state, poses = super().prepare_reset(mdp_state, ids)
        draw, rng = self._uniform(state["reset_rng"][ids], 3, torch.float32)
        state["reset_rng"][ids] = rng
        level = mdp_state["level"][ids]
        won = mdp_state["arrived"][ids]
        change = torch.where(won, 1, -(mdp_state["episode_step"][ids] > 0).long())
        level = (level + change).clamp(0, 2)
        level = torch.where(won & (draw[:, 2:] < 0.15), 0, level)
        if self.fixed_level is not None:
            level = torch.full_like(level, self.fixed_level)
        count = self._paths.shape[1]
        route = level * count + (draw[:, :1] * count).long()
        paths = self._paths.flatten(0, 1)[route[:, 0]]
        state["route"][ids] = route
        state["level"][ids] = level
        state["index"][ids] = 0
        state["goal"][ids] = paths[:, -1]
        state["speed"][ids] = 0.7 + 0.35 * draw[:, 1:2]
        pose = poses[self.entity]["root_pose"]
        pose[:, :2] += paths[:, 0]
        direction = paths[:, 5] - paths[:, 0]
        pose[:, 3:] = quat_mul(quat_from_yaw(torch.atan2(direction[:, 1], direction[:, 0])), pose[:, 3:])
        self._guide(pose, state, ids)
        return state, poses

    @override
    def _advance_task_state(self, physical_state, state):
        self._guide(physical_state[self.entity, "body_pose_w"][..., self._base, :], state, slice(None))
        return {}


@dataclass(frozen=True)
class Arrival:
    physical_fields: ClassVar = frozenset()

    def __call__(self, physical, state):
        return state["arrived"]


@dataclass(frozen=True)
class Travel:
    physical_fields: ClassVar = frozenset({("robot", "body_pose_w"), ("robot", "body_twist_w")})
    bounds: ClassVar = RewardBounds(-1.8, 2.8)
    base: int = 0

    def _initialize(self, scene):
        (base,), _ = scene.entities["robot"].find_bodies("base_link")
        return Travel(base)

    def __call__(self, physical, state):
        pose = physical["robot", "body_pose_w"][..., self.base, :]
        velocity = physical["robot", "body_twist_w"][..., self.base, :2]
        direction = torch.nn.functional.normalize(state["waypoint"] - pose[..., :2], dim=-1)
        speed = state["speed"]
        advance = ((velocity * direction).sum(-1, keepdim=True) / speed).clamp(-1, 1)
        tracking = torch.exp(-3 * (velocity - speed * direction).square().sum(-1, keepdim=True))
        facing = state["velocity_command"][..., :1] / speed
        return 1.4 * advance + tracking + 0.4 * facing


@dataclass(frozen=True)
class RouteMarkers:
    physical_fields: ClassVar = frozenset()
    input_fields: ClassVar = ()
    mdp_fields: ClassVar = ("goal", "waypoint")
    markers: ClassVar = (
        Marker("indoor/goal", "points", size=0.22, color=0x47EF87, group="Navigation goal"),
        Marker("indoor/waypoint", "points", size=0.12, color=0x30BAFF, group="Route waypoint"),
    )

    def _initialize(self, scene):
        return self

    def sample(self, physical_state, mdp_state, inputs=None):
        goal, waypoint = mdp_state["goal"], mdp_state["waypoint"]
        z = torch.full_like(goal[:, :1], 0.22)
        return {
            "indoor/goal": (torch.cat((goal, z), -1)[:, None], torch.ones_like(z, dtype=torch.bool)),
            "indoor/waypoint": (
                torch.cat((waypoint, z), -1)[:, None],
                (goal != waypoint).any(-1, keepdim=True),
            ),
        }
