"""Restorable task memory for trajectory-optimized maneuvers.

The objective describes task outcomes. It does not depend on a reference
trajectory, so demonstrations and online rollouts share the same MDP.
"""
from dataclasses import dataclass, replace
from math import isfinite, pi, sqrt
from typing import Self, TYPE_CHECKING, override

import torch
from tensordict import TensorDict

from newrl.core.hindsight import Hindsight
from newrl.core.mdp import PotentialBounds, RewardBounds, TermOutput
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
    touchdown_heading: bool = False
    # Largest world yaw during recovery, in radians. Flips turn about another axis,
    # so their accumulated rotation does not constrain the heading.
    heading_tolerance: float | None = None

    def __post_init__(self):
        if len(self.displacement) != 2 or len(self.rotation_axis) != 3:
            raise ValueError('Displacement must be XY and rotation axis must be XYZ')
        values = (*self.displacement, *self.rotation_axis, self.rotation, self.min_height,
                  self.landing_radius, self.rotation_tolerance, self.upright_cosine)
        if not all(isfinite(x) for x in values):
            raise ValueError('Maneuver goal values must be finite')
        if sum(x*x for x in self.rotation_axis) < 1e-12:
            raise ValueError('Rotation axis must be nonzero')
        if self.horizon < 1 or self.min_air_steps < 1 or self.stable_steps < 1:
            raise ValueError('Horizon, flight and stability durations must be positive')
        if self.min_height < 0 or self.landing_radius <= 0 or self.rotation_tolerance <= 0:
            raise ValueError('Invalid maneuver tolerances')
        if self.heading_tolerance is not None and not 0 < self.heading_tolerance <= pi:
            raise ValueError('Heading tolerance must be in (0, pi]')
        if not -1 <= self.upright_cosine <= 1:
            raise ValueError('Invalid upright threshold')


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
    extra = {}
    if 'maneuver_target_rotation' in state.keys():
        extra['maneuver_target_rotation'] = state['maneuver_target_rotation']
        extra['maneuver_touchdown_rotation'] = torch.where(
            landed_now, rotation, state['maneuver_touchdown_rotation'])
    upright = 1 - 2 * (q[..., 0:1].square() + q[..., 1:2].square())
    target = torch.cat([torch.full_like(displacement[..., :1], value) for value in goal.displacement], -1)
    stable = landed & contact & (upright >= goal.upright_cosine) & ((displacement-target).norm(dim=-1, keepdim=True) <= goal.landing_radius)
    if goal.heading_tolerance is not None:
        x, y, z, w = q.split(1, -1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
        stable = stable & (yaw.abs() <= goal.heading_tolerance)
    if goal.touchdown_heading:
        # Goal independent so relabeling never changes the recovery counter.
        stable = stable & ((rotation - extra['maneuver_touchdown_rotation']).abs() <= goal.rotation_tolerance)
    stable_steps = torch.where(stable, state['maneuver_stable_steps'] + 1, 0)
    if 'maneuver_support_z' in state.keys():
        # Track the last supported pose through flight, including a prior reset mid-flight.
        z = pose[..., 2:3]
        support = torch.where(contact, z, state['maneuver_support_z'])
        rise = torch.where(air & ~state['maneuver_landed'], z - support, 0.)
        extra.update({'maneuver_support_z': support,
                 'maneuver_rise': torch.maximum(state['maneuver_rise'], rise)})
    return {**extra, 'maneuver_air_steps': air_steps, 'maneuver_max_air': max_air,
            'maneuver_grounded': grounded, 'maneuver_takeoff': takeoff, 'maneuver_landed': landed,
            'maneuver_touchdown': touchdown, 'maneuver_height': height,
            'maneuver_previous_quat': q.clone(), 'maneuver_rotation': rotation,
            'maneuver_stable_steps': stable_steps}


def rotation_error(values, goal: ManeuverGoal) -> torch.Tensor:
    key = 'maneuver_touchdown_rotation' if goal.touchdown_heading else 'maneuver_rotation'
    return (values[key] - values.get('maneuver_target_rotation', goal.rotation)).abs()


def maneuver_success(values, goal: ManeuverGoal) -> torch.Tensor:
    target = torch.cat([torch.full_like(values['maneuver_touchdown'][..., :1], value) for value in goal.displacement], -1)
    aligned = rotation_error(values, goal) <= goal.rotation_tolerance
    if goal.touchdown_heading:
        aligned = aligned & ((values['maneuver_rotation'] - values['maneuver_target_rotation']).abs() <= goal.rotation_tolerance)
    return (values['maneuver_landed'] & (values['maneuver_height'] >= goal.min_height)
            & ((values['maneuver_touchdown']-target).norm(dim=-1, keepdim=True) <= goal.landing_radius)
            & aligned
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
        return torch.Size(((33 if self.track_rise else 31) + int(self.goal.touchdown_heading),))

    def __call__(self, physical_state: TensorDict, state: TensorDict) -> torch.Tensor:
        base = state['maneuver_rotation']
        constant = torch.cat([torch.full_like(base, value) for value in (*self.goal.displacement, *self.goal.rotation_axis)], -1)
        target = (state['maneuver_target_rotation'] if 'maneuver_target_rotation' in state.keys()
                  else torch.full_like(base, self.goal.rotation))
        extra = (state['maneuver_support_z'], state['maneuver_rise']) if self.track_rise else ()
        if self.goal.touchdown_heading:
            extra += (state['maneuver_touchdown_rotation'],)
        return torch.cat((constant, target, physical_state[self.entity, 'body_pose_w'][..., self._index, :], state['maneuver_origin'], state['maneuver_previous_quat'],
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
    weight: float = 10.0
    _index: int = -1

    def __post_init__(self):
        if not isfinite(self.weight) or self.weight < 0:
            raise ValueError('Invalid maneuver reward weight')

    @property
    def physical_fields(self):
        return frozenset({(self.entity, 'body_pose_w'), (self.sensor, 'loaded')})

    @property
    def bounds(self) -> RewardBounds:
        # Paid at the horizon, which ends the episode.
        return RewardBounds(0.0, self.weight, max_payments=1)

    def _initialize(self, scene: 'Scene') -> Self:
        indices, _ = scene.entities[self.entity].find_bodies(self.body)
        if len(indices) != 1:
            raise ValueError('Maneuver root must identify exactly one body')
        return replace(self, _index=indices[0])

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> TermOutput:
        values = _advance(physical_state, mdp_state, self.entity, self._index, self.sensor, self.goal)
        final = mdp_state['episode_step'] + 1 >= self.goal.horizon
        return (final & maneuver_success(values, self.goal)).float() * self.weight, final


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
    def bounds(self) -> RewardBounds | PotentialBounds:
        if self.discount is None:
            # At the horizon, or once at the first touchdown with touchdown_heading.
            return RewardBounds(0., self.weight, max_payments=1)
        return PotentialBounds(0., self.weight, self.discount)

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
            target = (state['maneuver_target_rotation'] if 'maneuver_target_rotation' in state.keys()
                      else torch.full_like(state['maneuver_rotation'], goal.rotation))
            error = rotation_error(state, goal)
            if goal.touchdown_heading:
                flight = state['maneuver_landed']
            if sparse:
                return flight & (error <= goal.rotation_tolerance)
            scale = target.abs().clamp_min(goal.rotation_tolerance)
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
        return self.evaluate(mdp_state, successor, final)

    def evaluate(self, current, successor, final):
        score = self._score(successor)
        if self.discount is None:
            active = final
            if self.goal.touchdown_heading and self.component != 'recovery':
                # Score the jump once, including in prefixes ending before recovery.
                active = successor['maneuver_landed'] & ~current['maneuver_landed']
            return self.weight * (active & score).float(), active
        return self.weight * (self.discount * torch.where(final, 0., score) - self._score(current))


@dataclass
class ManeuverMDP(LocomotionMDP):
    goal: ManeuverGoal = ManeuverGoal()
    sensor: str = 'feet_ground'
    track_rise: bool = False
    rotation_range: tuple[float, float] | None = None
    _body_index: int = -1

    @override
    def _initialize(self, scene: 'Scene') -> Self:
        if self.rotation_range is not None:
            low, high = self.rotation_range
            if not (isfinite(low) and isfinite(high) and low <= high):
                raise ValueError('Invalid rotation range in radians')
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
        if self.rotation_range is not None:
            state['maneuver_target_rotation'] = torch.full_like(zero, self.goal.rotation)
            state['maneuver_touchdown_rotation'] = zero.clone()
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
        if self.rotation_range is not None:
            extra += ('maneuver_target_rotation', 'maneuver_touchdown_rotation')
        return (*super().replay_fields, *extra, 'maneuver_origin', 'maneuver_previous_quat',
                'maneuver_touchdown', 'maneuver_rotation', 'maneuver_height', 'maneuver_air_steps',
                'maneuver_max_air', 'maneuver_stable_steps', 'maneuver_takeoff', 'maneuver_landed',
                'maneuver_grounded')

    @override
    def prepare_reset(self, mdp_state: TensorDict, ids: torch.Tensor | slice):
        state, poses = super().prepare_reset(mdp_state, ids)
        if self.rotation_range is not None:
            low, high = self.rotation_range
            draw, rng = self._uniform(state['command_rng'][ids], 1, torch.float32)
            state['command_rng'][ids] = rng
            state['maneuver_target_rotation'][ids] = low + (high - low) * draw
        return state, poses

    @override
    def finalize_reset(self, physical_state: TensorDict, mdp_state: TensorDict, ids: torch.Tensor | slice) -> TensorDict:
        state = super().finalize_reset(physical_state, mdp_state, ids)
        pose = physical_state[self.entity, 'body_pose_w'][..., self._body_index, :]
        for key in self.replay_fields:
            if key.startswith('maneuver_') and key != 'maneuver_target_rotation':
                state[key][ids] = 0
        state['maneuver_origin'][ids] = pose[ids, :3]
        state['maneuver_previous_quat'][ids] = pose[ids, 3:7]
        return state

    @override
    def _advance_task_state(self, physical_state: TensorDict, state: TensorDict) -> dict[str, torch.Tensor]:
        state.update(_advance(physical_state, state, self.entity, self._body_index, self.sensor, self.goal))
        return {}

    def make_hindsight(self) -> 'RotationHindsight':
        if self.rotation_range is None or self.rotation_range[0] >= self.rotation_range[1]:
            raise ValueError('Rotation hindsight requires a sampled rotation range')
        components = {key: group.terms[0][1] for key, group in self.rewards.items()
                      if isinstance(group.terms[0][1], ManeuverComponent)
                      and group.terms[0][1].component == 'rotation'}
        success = self.rewards['task'].terms[0][1]
        if not isinstance(success, ManeuverReward):
            raise ValueError('Rotation hindsight requires a ManeuverReward task term')
        return RotationHindsight(self.goal, self.rotation_range, components, success.weight)


@dataclass(frozen=True)
class RotationHindsight(Hindsight):
    """Replay-only rotation substitution. XY, flight and recovery memory are goal independent."""

    goal: ManeuverGoal
    bounds: tuple[float, float]
    components: dict[str, ManeuverComponent]
    success_weight: float = 10.0
    fields = ('maneuver_touchdown_rotation',)

    observation_key = 'command'
    episode_end = True

    @override
    def context_steps(self, window: int) -> int:
        return self.goal.horizon

    @staticmethod
    def _memory(command, target):
        # Inverse of ManeuverObservation for the terms affected by rotation.
        return {'maneuver_target_rotation': target,
                'maneuver_touchdown': command[..., 20:22],
                'maneuver_rotation': command[..., 22:23],
                'maneuver_touchdown_rotation': command[..., -1:],
                'maneuver_height': command[..., 23:24],
                'maneuver_stable_steps': command[..., 26:27],
                'maneuver_takeoff': command[..., 27:28].bool(),
                'maneuver_landed': command[..., 28:29].bool()}

    @override
    def relabel(self, batch: TensorDict, memory: TensorDict, observation: TensorDict,
                complete: torch.Tensor, attempt: torch.Tensor) -> dict[str, torch.Tensor]:
        """Project the first touchdown angle onto the command range for complete episodes.

        Update both endpoints and rescore rotation and terminal success on valid
        steps only. Recovery and post-touchdown drift still affect success.
        """
        achieved = memory['maneuver_touchdown_rotation']
        target = achieved.clamp(*self.bounds)
        terminal = observation['command']
        outcome = self._memory(terminal, target)
        eligible = (complete & terminal.isfinite().all(-1, keepdim=True)
                    & outcome['maneuver_landed'] & outcome['maneuver_takeoff']
                    & (outcome['maneuver_height'] >= self.goal.min_height)
                    & ((achieved - target).abs() <= self.goal.rotation_tolerance))
        selected = attempt & eligible & (target != terminal[..., 5:6])
        mask = selected[:, None] & batch['valid']
        current = batch['observation', 'command']
        successor = batch['next', 'observation', 'command']
        for command in (current, successor):
            command[..., 5:6] = torch.where(mask, target[:, None], command[..., 5:6])

        before = self._memory(current, current[..., 5:6])
        after = self._memory(successor, successor[..., 5:6])
        final = batch['mdp_state', 'episode_step'] + 1 >= self.goal.horizon
        rewards = batch['next', 'reward']
        task = (final & maneuver_success(after, self.goal)).float() * self.success_weight
        rewards['task'] = torch.where(mask, task, rewards['task'])
        for key, term in self.components.items():
            value = term.evaluate(before, after, final)
            if term.discount is None:
                value, _ = value
            rewards[key] = torch.where(mask, value, rewards[key])
        # Joint frequencies are fractions of the online batch. Summing across
        # origins and angle bins recovers the overall rates.
        prior = memory.get('prior_reset', torch.zeros_like(complete))
        origin = prior.long()
        angle = (target.nan_to_num().rad2deg() / 90).long().clamp(0, 3)
        bins = torch.arange(8, device=target.device)
        membership = (origin * 4 + angle == bins)
        flags = torch.cat((eligible, selected, selected & maneuver_success(outcome, self.goal)), -1)
        rates = (membership.unsqueeze(-1) & flags.unsqueeze(-2)).float().mean(0)
        metrics = {f'her/{source}_{90 * i}_{label}': rates[4 * j + i, k]
                   for j, source in enumerate(('fresh', 'prior'))
                   for i in range(4) for k, label in enumerate(('eligible', 'selected', 'success'))}
        return {**metrics, 'her/attempted': attempt.float().mean(),
                'her/eligible': eligible.float().mean(),
                'her/relabeled': selected.float().mean(),
                'her/success': (selected & maneuver_success(outcome, self.goal)).sum() / selected.sum().clamp_min(1)}
