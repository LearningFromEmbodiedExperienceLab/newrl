"""Restorable task memory for trajectory-optimized maneuvers.

The objective describes task outcomes. It does not depend on a reference
trajectory, so demonstrations and online rollouts share the same MDP.
"""
from dataclasses import dataclass, replace
from math import isfinite, sqrt
from typing import Self, TYPE_CHECKING, override

import torch
from tensordict import TensorDict

from newrl.core.mdp import TermOutput
from newrl.tasks.locomotion.mdp import LocomotionMDP
from newrl.utils.math import quat_conjugate, quat_mul

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass(frozen=True)
class ManeuverGoal:
    """Goal displacement is in world XY; rotation is signed about a body-local axis."""

    displacement: tuple[float, float] = (0.0, 0.0)
    rotation_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    rotation: float = 0.0
    horizon: int = 100
    min_air_steps: int = 6
    min_height: float = 0.065
    landing_radius: float = 0.15
    rotation_tolerance: float = 0.35
    stable_steps: int = 10
    upright_cosine: float = 0.84
    success_reward: float = 10.0

    def __post_init__(self):
        if len(self.displacement) != 2 or len(self.rotation_axis) != 3:
            raise ValueError('Displacement must be XY and rotation axis must be XYZ')
        values = (*self.displacement, *self.rotation_axis, self.rotation, self.min_height,
                  self.landing_radius, self.rotation_tolerance, self.upright_cosine, self.success_reward)
        if not all(isfinite(x) for x in values):
            raise ValueError('Maneuver goal values must be finite')
        if sum(x*x for x in self.rotation_axis) < 1e-12:
            raise ValueError('Rotation axis must be nonzero')
        if self.horizon < 1 or self.min_air_steps < 1 or self.stable_steps < 1:
            raise ValueError('Horizon, flight and stability durations must be positive')
        if self.min_height < 0 or self.landing_radius <= 0 or self.rotation_tolerance <= 0:
            raise ValueError('Invalid maneuver tolerances')
        if not -1 <= self.upright_cosine <= 1 or self.success_reward < 0:
            raise ValueError('Invalid upright threshold or success reward')


def _advance(physical: TensorDict, state: TensorDict, entity: str, body_index: int,
             sensor: str, goal: ManeuverGoal) -> dict[str, torch.Tensor]:
    pose = physical[entity, 'body_pose_w'][..., body_index, :]
    contact = physical[sensor, 'loaded'].any(-1, keepdim=True)
    # A spawn may begin above the ground. It is not a takeoff until the
    # robot has first made contact with the ground.
    grounded = state['maneuver_grounded'] | contact
    air = ~contact & grounded
    air_steps = torch.where(air, state['maneuver_air_steps'] + 1, 0)
    max_air = torch.maximum(state['maneuver_max_air'], air_steps)
    takeoff = state['maneuver_takeoff'] | (max_air >= goal.min_air_steps)
    landed_now = takeoff & contact & ~state['maneuver_landed']
    landed = state['maneuver_landed'] | landed_now
    displacement = pose[..., :2] - state['maneuver_origin'][..., :2]
    touchdown = torch.where(landed_now, displacement, state['maneuver_touchdown'])
    height = torch.maximum(state['maneuver_height'], pose[..., 2:3] - state['maneuver_origin'][..., 2:3])
    q = pose[..., 3:7]
    delta = quat_mul(quat_conjugate(state['maneuver_previous_quat']), q)
    delta = torch.where(delta[..., 3:4] < 0, -delta, delta)
    axis_norm = sqrt(sum(value * value for value in goal.rotation_axis))
    component = sum(delta[..., i:i+1] * (value / axis_norm) for i, value in enumerate(goal.rotation_axis))
    increment = 2 * torch.atan2(component, delta[..., 3:4])
    rotation = state['maneuver_rotation'] + increment
    upright = 1 - 2 * (q[..., 0:1].square() + q[..., 1:2].square())
    target = torch.cat([torch.full_like(displacement[..., :1], value) for value in goal.displacement], -1)
    stable = landed & contact & (upright >= goal.upright_cosine) & ((displacement-target).norm(dim=-1, keepdim=True) <= goal.landing_radius)
    stable_steps = torch.where(stable, state['maneuver_stable_steps'] + 1, 0)
    extra = {}
    if 'maneuver_support_z' in state.keys():
        # Track the last supported pose through flight, including a prior reset mid-flight.
        z = pose[..., 2:3]
        support = torch.where(contact, z, state['maneuver_support_z'])
        rise = torch.where(air & ~state['maneuver_landed'], z - support, 0.)
        extra = {'maneuver_support_z': support,
                 'maneuver_rise': torch.maximum(state['maneuver_rise'], rise)}
    return {**extra, 'maneuver_air_steps': air_steps, 'maneuver_max_air': max_air,
            'maneuver_grounded': grounded, 'maneuver_takeoff': takeoff, 'maneuver_landed': landed,
            'maneuver_touchdown': touchdown, 'maneuver_height': height,
            'maneuver_previous_quat': q.clone(), 'maneuver_rotation': rotation,
            'maneuver_stable_steps': stable_steps}


def _success(values: dict[str, torch.Tensor], goal: ManeuverGoal) -> torch.Tensor:
    target = torch.cat([torch.full_like(values['maneuver_touchdown'][..., :1], value) for value in goal.displacement], -1)
    return (values['maneuver_landed'] & (values['maneuver_height'] >= goal.min_height)
            & ((values['maneuver_touchdown']-target).norm(dim=-1, keepdim=True) <= goal.landing_radius)
            & ((values['maneuver_rotation']-goal.rotation).abs() <= goal.rotation_tolerance)
            & (values['maneuver_stable_steps'] >= goal.stable_steps))


@dataclass(frozen=True)
class ManeuverObservation:
    """Expose task goal and sufficient accumulated task memory."""
    goal: ManeuverGoal
    entity: str = 'robot'
    body: str = 'base_link'
    _index: int = -1

    track_rise: bool = False

    @property
    def physical_fields(self):
        return frozenset({(self.entity, 'body_pose_w')})

    def _initialize(self, scene: 'Scene') -> Self:
        indices, _ = scene.entities[self.entity].find_bodies(self.body)
        if len(indices) != 1:
            raise ValueError('Maneuver root must identify exactly one body')
        return replace(self, _index=indices[0])

    @property
    def shape(self) -> torch.Size:
        return torch.Size((33 if self.track_rise else 31,))

    def __call__(self, physical_state: TensorDict, state: TensorDict) -> torch.Tensor:
        base = state['maneuver_rotation']
        constant = torch.cat([torch.full_like(base, value) for value in (*self.goal.displacement, *self.goal.rotation_axis, self.goal.rotation)], -1)
        extra = (state['maneuver_support_z'], state['maneuver_rise']) if self.track_rise else ()
        return torch.cat((constant, physical_state[self.entity, 'body_pose_w'][..., self._index, :], state['maneuver_origin'], state['maneuver_previous_quat'],
                          state['maneuver_touchdown'], state['maneuver_rotation'], state['maneuver_height'],
                          state['maneuver_air_steps'].float(), state['maneuver_max_air'].float(),
                          state['maneuver_stable_steps'].float(), state['maneuver_takeoff'].float(),
                          state['maneuver_landed'].float(), state['maneuver_grounded'].float(),
                          state['episode_step'].float() / self.goal.horizon, *extra), -1)


@dataclass(frozen=True)
class ManeuverReward:
    goal: ManeuverGoal
    entity: str = 'robot'
    body: str = 'base_link'
    sensor: str = 'feet_ground'
    _index: int = -1

    @property
    def physical_fields(self):
        return frozenset({(self.entity, 'body_pose_w'), (self.sensor, 'loaded')})

    @property
    def range(self):
        return (0.0, self.goal.success_reward)

    def _initialize(self, scene: 'Scene') -> Self:
        indices, _ = scene.entities[self.entity].find_bodies(self.body)
        if len(indices) != 1:
            raise ValueError('Maneuver root must identify exactly one body')
        return replace(self, _index=indices[0])

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> TermOutput:
        values = _advance(physical_state, mdp_state, self.entity, self._index, self.sensor, self.goal)
        final = mdp_state['episode_step'] + 1 >= self.goal.horizon
        return (final & _success(values, self.goal)).float() * self.goal.success_reward, final


@dataclass(frozen=True)
class ManeuverComponent(ManeuverReward):
    """Binary terminal milestone or a discounted difference of bounded potentials."""

    component: str = 'flight'
    weight: float = 1.
    discount: float | None = None

    def __post_init__(self):
        if self.discount is not None and not 0 <= self.discount <= 1:
            raise ValueError('Shaping discount must be in [0, 1]')
        if not isfinite(self.weight) or self.weight < 0:
            raise ValueError('Invalid maneuver component weight')

    @property
    @override
    def range(self):
        return (0. if self.discount is None else -self.weight, self.weight)

    def _score(self, state):
        goal = self.goal
        sparse = self.discount is None
        flight = state['maneuver_takeoff']
        if self.component == 'flight':
            return flight if sparse else (state['maneuver_max_air'] / goal.min_air_steps).clamp(max=1)
        if self.component == 'height':
            if sparse:
                return flight & (state['maneuver_height'] >= goal.min_height)
            return (state['maneuver_rise'] / max(goal.min_height, 1e-6)).clamp(max=1)
        if self.component == 'rotation':
            error = (state['maneuver_rotation'] - goal.rotation).abs()
            if sparse:
                return flight & (error <= goal.rotation_tolerance)
            scale = max(abs(goal.rotation), goal.rotation_tolerance)
            return flight * (1 - error / scale).clamp(min=0)
        if self.component == 'touchdown':
            xy = state['maneuver_touchdown']
            error = torch.hypot(xy[..., :1] - goal.displacement[0], xy[..., 1:] - goal.displacement[1])
            if sparse:
                return state['maneuver_landed'] & (error <= goal.landing_radius)
            return state['maneuver_landed'] / (1 + (error / goal.landing_radius).square())
        if self.component == 'recovery':
            steps = state['maneuver_stable_steps']
            return steps >= goal.stable_steps if sparse else (steps / goal.stable_steps).clamp(max=1)
        raise ValueError(f'Unknown maneuver component {self.component}')

    @override
    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> TermOutput:
        successor = _advance(physical_state, mdp_state, self.entity, self._index, self.sensor, self.goal)
        final = mdp_state['episode_step'] + 1 >= self.goal.horizon
        score = self._score(successor)
        if self.discount is None:
            return self.weight * (final & score).float(), final
        return self.weight * (self.discount * torch.where(final, 0., score) - self._score(mdp_state))


@dataclass
class ManeuverMDP(LocomotionMDP):
    goal: ManeuverGoal = ManeuverGoal()
    sensor: str = 'feet_ground'
    track_rise: bool = False
    _body_index: int = -1

    @override
    def _initialize(self, scene: 'Scene') -> Self:
        bound = super()._initialize(scene)
        indices, _ = scene.entities[self.entity].find_bodies(self.root_body)
        if len(indices) != 1:
            raise ValueError('Maneuver root must identify exactly one body')
        bound._body_index = indices[0]
        return bound

    @override
    def initial_state(self, num_envs: int, action_dim: int, device: torch.device) -> TensorDict:
        state = super().initial_state(num_envs, action_dim, device)
        zero = torch.zeros(num_envs, 1, device=device)
        if self.track_rise:
            state.update({'maneuver_support_z': zero.clone(), 'maneuver_rise': zero.clone()})
        state.update({'maneuver_origin': zero.expand(-1, 3).clone(),
                      'maneuver_previous_quat': zero.expand(-1, 4).clone(),
                      'maneuver_touchdown': zero.expand(-1, 2).clone(),
                      'maneuver_rotation': zero.clone(), 'maneuver_height': zero.clone(),
                      'maneuver_air_steps': zero.long(), 'maneuver_max_air': zero.long(),
                      'maneuver_stable_steps': zero.long(), 'maneuver_takeoff': zero.bool(),
                      'maneuver_landed': zero.bool(), 'maneuver_grounded': zero.bool()})
        return state

    @property
    @override
    def replay_fields(self) -> tuple[str, ...]:
        extra = ('maneuver_support_z', 'maneuver_rise') if self.track_rise else ()
        return (*super().replay_fields, *extra, 'maneuver_origin', 'maneuver_previous_quat',
                'maneuver_touchdown', 'maneuver_rotation', 'maneuver_height', 'maneuver_air_steps',
                'maneuver_max_air', 'maneuver_stable_steps', 'maneuver_takeoff', 'maneuver_landed',
                'maneuver_grounded')

    @override
    def finalize_reset(self, physical_state: TensorDict, mdp_state: TensorDict, ids: torch.Tensor | slice) -> TensorDict:
        state = super().finalize_reset(physical_state, mdp_state, ids)
        pose = physical_state[self.entity, 'body_pose_w'][..., self._body_index, :]
        for key in self.replay_fields:
            if key.startswith('maneuver_'):
                state[key][ids] = 0
        state['maneuver_origin'][ids] = pose[ids, :3]
        state['maneuver_previous_quat'][ids] = pose[ids, 3:7]
        return state

    @override
    def _advance_task_state(self, physical_state: TensorDict, state: TensorDict) -> dict[str, torch.Tensor]:
        state.update(_advance(physical_state, state, self.entity, self._body_index, self.sensor, self.goal))
        return {}
