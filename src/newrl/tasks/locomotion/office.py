"""Continuous goal navigation in the two-storey office."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import ClassVar, Self, override

import torch
from tensordict import TensorDict

from newrl.core.markers import Marker
from newrl.core.mdp import RewardBounds, RewardGroup
from newrl.utils.config import runtime_field
from newrl.utils.math import quat_rotate_inverse, yaw_quat
from newrl.utils.symmetry import SymmetryTransform

from .mdp import LocomotionMDP
from .office_graph import OfficeGraph, cache_office_graph


@dataclass(frozen=True)
class NavigationTargets:
    """Ground targets in the robot's yaw frame, followed by a guidance flag."""

    shape: ClassVar = torch.Size((7,))
    physical_fields: ClassVar = frozenset({("robot", "body_pose_w")})
    _index: int = runtime_field()

    def _initialize(self, scene):
        (index,), _ = scene.entities["robot"].find_bodies("base_link")
        return replace(self, _index=index)

    def symmetry_transform(self, scene):
        return SymmetryTransform(range(7), (1, -1, 1, 1, -1, 1, 1))

    def __call__(self, physical_state, state):
        pose = physical_state["robot", "body_pose_w"][..., self._index, :]
        yaw = yaw_quat(pose[..., 3:])
        goal = quat_rotate_inverse(yaw, state["goal"] - pose[..., :3])
        waypoint = quat_rotate_inverse(yaw, state["waypoint"] - pose[..., :3])
        return torch.cat((goal, waypoint * state["guided"], state["guided"]), -1)


@dataclass(frozen=True)
class GoalDistance:
    shape: ClassVar = torch.Size((1,))
    physical_fields: ClassVar = frozenset()

    def symmetry_transform(self, scene):
        return SymmetryTransform([0], [1])

    def __call__(self, physical_state, state):
        return state["goal_distance"]


@dataclass(frozen=True)
class _Navigation:
    graph: OfficeGraph
    base: int
    height: float
    failures: tuple

    def locate(self, physical, state):
        pos = physical["robot", "body_pose_w"][..., self.base, :3]
        ground = torch.cat((pos[..., :2], pos[..., 2:] - self.height), -1)
        node = self.graph.project(ground)
        distance = self.graph.dist[state["goal_id"][..., 0], node].unsqueeze(-1)
        return ground, node, distance

    def reached(self, physical, state, ground, distance):
        delta = ground - state["goal"]
        success = (
            (distance <= 0.5)
            & (delta[..., 2:].abs() <= 0.4)
            & (delta[..., :2].norm(dim=-1, keepdim=True) <= 0.5)
        )
        for failure in self.failures:
            success = success & ~failure(physical, state)
        return success


@dataclass(frozen=True)
class Progress:
    weight: float = 50.0
    physical_fields: ClassVar = NavigationTargets.physical_fields
    _nav: _Navigation | None = runtime_field()  # noqa: RUF009

    @property
    def bounds(self) -> RewardBounds:
        bound = self._nav.graph.max_distance if self._nav else 0.0
        return RewardBounds(-bound * self.weight, bound * self.weight)

    def __call__(self, physical, state):
        _, _, remaining = self._nav.locate(physical, state)
        return self.weight * (state["goal_distance"] - remaining)


@dataclass(frozen=True)
class ScanHeading:
    """Penalize travel outside the forward scan and turning away from a visible waypoint."""

    travel_weight: float = 0.5
    waypoint_weight: float = 0.2
    physical_fields: ClassVar = NavigationTargets.physical_fields | {
        ("robot", "body_twist_w")
    }
    _index: int = runtime_field()

    @property
    def bounds(self) -> RewardBounds:
        return RewardBounds(-float("inf"), 0.0)

    def _initialize(self, scene):
        (index,), _ = scene.entities["robot"].find_bodies("base_link")
        return replace(self, _index=index)

    def __call__(self, physical, state):
        pose = physical["robot", "body_pose_w"][..., self._index, :]
        yaw = yaw_quat(pose[..., 3:])
        velocity = physical["robot", "body_twist_w"][..., self._index, :3]
        local = quat_rotate_inverse(yaw, velocity)[..., :2]
        # Zero cost for forward motion or turning in place. Backpedaling
        # costs twice as much as sidestepping at the same speed.
        travel = local.norm(dim=-1, keepdim=True) - local[..., :1]
        offset = quat_rotate_inverse(yaw, state["waypoint"] - pose[..., :3])[..., :2]
        length = offset.norm(dim=-1, keepdim=True)
        heading = (length - offset[..., :1]) / length.clamp_min(0.5)
        return (
            -self.travel_weight * travel
            - self.waypoint_weight * heading * state["guided"]
        )


@dataclass(frozen=True)
class Arrival:
    weight: float = 5.0
    # Payments per episode; None when a new goal follows each arrival.
    max_payments: int | None = None
    physical_fields: ClassVar = NavigationTargets.physical_fields
    _nav: _Navigation | None = runtime_field()  # noqa: RUF009

    @property
    def bounds(self) -> RewardBounds:
        return RewardBounds(0.0, self.weight, max_payments=self.max_payments)

    def __call__(self, physical, state):
        ground, _, remaining = self._nav.locate(physical, state)
        return (
            self._nav.reached(physical, state, ground, remaining).float() * self.weight
        )


@dataclass(frozen=True)
class GoalReached:
    physical_fields: ClassVar = frozenset()

    def __call__(self, physical, state):
        return state["goal_reached"]


@dataclass(frozen=True)
class NavigationMarkers:
    physical_fields: ClassVar = frozenset()
    input_fields: ClassVar = ()
    mdp_fields: ClassVar = ("goal", "waypoint", "guided")
    markers: ClassVar = (
        Marker(
            "office/goal", "points", size=0.20, color=0x40FF80, group="Navigation goal"
        ),
        Marker(
            "office/waypoint",
            "points",
            size=0.13,
            color=0x38BFFF,
            group="Navigation waypoint",
        ),
    )

    def _initialize(self, scene):
        return self

    def sample(self, physical_state, mdp_state, inputs=None):
        goal, waypoint = mdp_state["goal"], mdp_state["waypoint"]
        above = goal.new_tensor((0, 0, 0.22))
        show = mdp_state["guided"] & (goal != waypoint).any(-1, keepdim=True)
        return {
            "office/goal": ((goal + above)[:, None, :], torch.ones_like(show)),
            "office/waypoint": ((waypoint + above)[:, None, :], show),
        }


@dataclass
class OfficeNavigationMDP(LocomotionMDP):
    height: float = 0.52
    root_xy_noise: float = 0.0
    guidance_probability: float = 0.5
    waypoint_lookahead: float = 1.5
    terminate_on_success: bool = False
    _nav: _Navigation | None = runtime_field()  # noqa: RUF009

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.guidance_probability <= 1:
            raise ValueError("guidance_probability must be between zero and one")
        if not isfinite(self.waypoint_lookahead) or self.waypoint_lookahead <= 0:
            raise ValueError("waypoint_lookahead must be finite and positive")

    @override
    def _initialize(self, scene) -> Self:
        bound = super()._initialize(scene)
        bound._spawn_locations = None
        (base,), _ = scene.entities[self.entity].find_bodies(self.root_body)
        path = cache_office_graph(scene.terrain.meta["office"], self.waypoint_lookahead)
        graph = OfficeGraph(path, bound._nominal_pose.device)
        nav = _Navigation(graph, base, self.height, tuple(bound.terminations.values()))
        bound._nav = nav
        arrival = {"_nav": nav, "max_payments": 1 if self.terminate_on_success else None}
        bound.rewards["navigation"] = RewardGroup(
            {
                name: replace(term, _nav=nav) if isinstance(term, Progress)
                else replace(term, **arrival) if isinstance(term, Arrival)
                else term
                for name, term in bound.rewards["navigation"].terms
            }
        )
        bound.metrics["goals_reached"] = Arrival(1.0, _nav=nav)
        if self.terminate_on_success:
            bound.terminations["success"] = GoalReached()
        return bound

    @override
    def visualizations(self):
        return (*super().visualizations(), NavigationMarkers())

    @property
    @override
    def replay_fields(self):
        return (
            *super().replay_fields,
            "goal_id",
            "goal",
            "goal_distance",
            "waypoint",
            "guided",
            "route",
            "goal_reached",
            "goals_completed",
        )

    @override
    def initial_state(self, num_envs, action_dim, device):
        state = super().initial_state(num_envs, action_dim, device)
        for key in ("goal_id", "goals_completed", "route"):
            state[key] = torch.zeros_like(state["episode_step"], dtype=torch.long)
        for key in ("guided", "goal_reached"):
            state[key] = torch.zeros_like(state["episode_step"], dtype=torch.bool)
        state["goal_distance"] = torch.zeros_like(state["spawn_height"])
        for key in ("goal", "waypoint"):
            state[key] = state["action_history"].new_zeros((num_envs, 3))
        return state

    @override
    def prepare_reset(self, mdp_state: TensorDict, ids):
        state, poses = super().prepare_reset(mdp_state, ids)
        graph = self._nav.graph
        draws, rng = self._uniform(state["command_rng"][ids], 5, graph.xyz.dtype)
        node, goal, route, spawn = graph.sample(draws[..., :4])
        anchor = graph.anchors[spawn]
        poses[self.entity]["root_pose"][:, :3] += anchor
        state["spawn_height"][ids] = anchor[:, 2:]
        state["command_rng"][ids] = rng
        state["goals_completed"][ids] = 0
        state["goal_reached"][ids] = False
        state["goal_id"][ids] = goal[:, None]
        state["route"][ids] = route[:, None]
        state["guided"][ids] = draws[:, 4:] < self.guidance_probability
        state["goal"][ids] = graph.xyz[graph.goals[goal]]
        state["goal_distance"][ids] = graph.dist[goal, node, None]
        state["waypoint"][ids] = graph.xyz[graph.waypoint[goal, node]]
        return state, poses

    @override
    def _advance_task_state(self, physical_state, state):
        graph = self._nav.graph
        ground, node, distance = self._nav.locate(physical_state, state)
        reached = self._nav.reached(physical_state, state, ground, distance)
        state["goal_reached"] = reached
        state["goals_completed"] += reached.long()
        if not self.terminate_on_success:
            # Fixed-shape draws permit replay and CUDA capture. Commit only
            # completed worlds' streams, leaving all other commands intact.
            draws, rng = self._uniform(state["command_rng"], 5, graph.xyz.dtype)
            _, goal, route, _ = graph.sample(draws[..., :4], node)
            state["command_rng"] = torch.where(reached, rng, state["command_rng"])
            state["goal_id"] = torch.where(reached, goal[..., None], state["goal_id"])
            state["route"] = torch.where(reached, route[..., None], state["route"])
            state["guided"] = torch.where(
                reached, draws[..., 4:] < self.guidance_probability, state["guided"]
            )
        goal = state["goal_id"][..., 0]
        state["goal"] = graph.xyz[graph.goals[goal]]
        state["goal_distance"] = graph.dist[goal, node].unsqueeze(-1)
        state["waypoint"] = graph.xyz[graph.waypoint[goal, node]]
        return super()._advance_task_state(physical_state, state)
