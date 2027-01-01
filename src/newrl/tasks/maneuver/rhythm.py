"""Clocked commands with targets anchored to the preceding actual touchdown."""
from dataclasses import dataclass
from typing import override

import torch

from newrl.core.markers import Marker
from newrl.utils.math import quat_yaw
from .mdp import ManeuverMDP
from .stream import JumpStreamMDP, foot_positions, foot_target_positions


@dataclass(frozen=True)
class RhythmDeadline:
    slot_steps: int
    final_steps: int
    physical_fields = frozenset()

    def __call__(self, physical_state, mdp_state):
        limit = torch.where(mdp_state['jump_continue'], self.slot_steps, self.final_steps)
        return mdp_state['jump_step'] >= limit


@dataclass
class RhythmMDP(JumpStreamMDP):
    slot_steps: int = 100

    @override
    def _initialize(self, scene):
        if not self.goal.min_air_steps < self.slot_steps < self.goal.horizon:
            raise ValueError('Slot must allow flight and be shorter than the final recovery slot')
        if self.terminations['horizon'].slot_steps != self.slot_steps:
            raise ValueError('Configure slot_steps through the G1JumpRhythm factory')
        return super()._initialize(scene)

    @property
    @override
    def replay_fields(self):
        return (*super().replay_fields, 'jump_touchdown_yaw', 'jump_root_z')

    @override
    def initial_state(self, num_envs, action_dim, device):
        state = super().initial_state(num_envs, action_dim, device)
        state['jump_touchdown_yaw'] = torch.zeros_like(state['jump_yaw'])
        state['jump_root_z'] = torch.zeros_like(state['jump_yaw'])
        return state

    @override
    def finalize_reset(self, physical_state, mdp_state, ids):
        state = super().finalize_reset(physical_state, mdp_state, ids)
        state['jump_touchdown_yaw'][ids] = 0
        state['jump_root_z'][ids] = state['maneuver_origin'][ids, 2:3]
        return state

    @override
    def _advance_task_state(self, physical_state, state):
        landed = state['maneuver_landed']
        ManeuverMDP._advance_task_state(self, physical_state, state)
        contact = ~landed & state['maneuver_landed']
        yaw = quat_yaw(state['maneuver_previous_quat']).unsqueeze(-1)
        state['jump_touchdown_yaw'] = torch.where(contact, yaw, state['jump_touchdown_yaw'])
        state['jump_root_z'] = physical_state[self.entity, 'body_pose_w'][..., self._body_index, 2:3].clone()
        state['jump_step'] = state['jump_step'] + 1
        boundary = state['jump_continue'] & (state['jump_step'] == self.slot_steps)
        self._handoff(state, boundary & state['maneuver_landed'])
        return {}

    def _handoff(self, state, promote):
        position = state['maneuver_origin'][..., :2] + state['maneuver_touchdown']
        origin = torch.cat((position, state['jump_root_z']), -1)
        drift = state['maneuver_rotation'] - state['maneuver_touchdown_rotation']
        self._promote(state, promote, origin, state['jump_touchdown_yaw'])
        state['maneuver_rotation'] = torch.where(promote, drift, state['maneuver_rotation'])
        state['jump_touchdown_yaw'] = torch.where(promote, 0., state['jump_touchdown_yaw'])

    def prior_reset_rows(self, count, steps, worlds):
        rows = torch.randint(steps * worlds, (count,))
        if self.jumps == 1:
            return rows  # No handoff to practise.
        boundary = self.slot_steps * worlds + rows % worlds
        return torch.where(torch.rand(count) < .2, boundary, rows)

    @override
    def prepare_prior_reset(self, prior, fresh):
        state = prior.copy()
        boundary = (prior['jump_step'] == self.slot_steps) & prior['maneuver_landed'] & fresh['jump_continue']
        state['command_rng'] = fresh['command_rng']
        state['reset_rng'] = fresh['reset_rng']
        state['jump_index'] = torch.where(boundary, 0, prior['jump_index'])
        continuing = prior['jump_continue'] | boundary
        state['jump_next'] = torch.where(continuing, fresh['jump_next'], prior['jump_next'])
        self._handoff(state, boundary)
        return state


@dataclass
class TwoFootRhythmMDP(RhythmMDP):
    """Rhythm whose landing needs both feet, each scored against its own target."""

    @override
    def _initialize(self, scene):
        if self.goal.foot_gap_steps is None:
            raise ValueError('Two-foot rhythm needs goal.foot_gap_steps')
        bound = super()._initialize(scene)
        feet = bound.rewards['task'].terms[0][1].feet
        order, names = scene.sensors[self.sensor].find_bodies(feet, preserve_order=True)
        if order != [0, 1] or len(scene.sensors[self.sensor].body_names) != 2:
            raise ValueError(f'Contact sensor must hold exactly {feet} in order, found {names}')
        return bound

    @property
    @override
    def replay_fields(self):
        return (*super().replay_fields, 'jump_foot_touchdown', 'jump_foot_first_step')

    @override
    def initial_state(self, num_envs, action_dim, device):
        state = super().initial_state(num_envs, action_dim, device)
        state['jump_foot_touchdown'] = torch.zeros(num_envs, 2, 2, device=device)
        state['jump_foot_first_step'] = torch.full((num_envs, 2), -1, device=device)
        return state

    @override
    def finalize_reset(self, physical_state, mdp_state, ids):
        state = super().finalize_reset(physical_state, mdp_state, ids)
        state['jump_foot_touchdown'][ids] = 0
        state['jump_foot_first_step'][ids] = -1
        return state

    @override
    def _advance_task_state(self, physical_state, state):
        landed = state['maneuver_landed']
        super()._advance_task_state(physical_state, state)
        # A handoff in this same step has already cleared the landing.
        now = state['maneuver_landed'] & ~landed
        reward = self.rewards['task'].terms[0][1]
        feet = foot_positions(physical_state[self.entity, 'body_pose_w'], reward._feet)
        state['jump_foot_touchdown'] = torch.where(now[..., None], feet, state['jump_foot_touchdown'])
        return {}

    @override
    def _promote(self, state, promote, origin, yaw):
        super()._promote(state, promote, origin, yaw)
        state['jump_foot_touchdown'] = torch.where(promote[..., None], 0., state['jump_foot_touchdown'])
        state['jump_foot_first_step'] = torch.where(promote, -1, state['jump_foot_first_step'])

    @override
    def goal_points(self, mdp_state):
        # Small rings, so recorded clips show where each foot should land.
        points = super().goal_points(mdp_state)
        targets = foot_target_positions(mdp_state, self.rewards['task'].terms[0][1].foot_offsets)
        angle = torch.linspace(0, 2 * torch.pi, 9, device=points.device)[:-1]
        rings = targets[:, :, None] + .04 * torch.stack((angle.cos(), angle.sin()), -1)
        rings = torch.cat((rings, torch.full_like(rings[..., :1], .01)), -1)
        return torch.cat((points, rings.flatten(1, 2)), 1)

    @override
    def visualizations(self):
        return (*super().visualizations(), TwoFootGoalMarker(self.rewards['task'].terms[0][1].foot_offsets))


@dataclass
class JumpChainMDP(TwoFootRhythmMDP):
    """Graded payments, while evaluation still counts jumps passing the strict ``success`` metric.

    Rise is measured from standing height throughout, so crouching before a slot
    starts earns nothing. ``jump_stance`` is where each foot last landed,
    ``jump_support`` its latest ground contact, and ``jump_takeoff`` the contact
    that the current jump's qualified flight left from.
    """

    @property
    @override
    def replay_fields(self):
        return (*super().replay_fields, 'jump_hits', 'jump_stance', 'jump_support', 'jump_takeoff')

    @override
    def initial_state(self, num_envs, action_dim, device):
        state = super().initial_state(num_envs, action_dim, device)
        state['jump_hits'] = torch.zeros_like(state['jump_index'])
        for name in ('jump_stance', 'jump_support', 'jump_takeoff'):
            state[name] = torch.zeros_like(state['jump_foot_touchdown'])
        return state

    @override
    def finalize_reset(self, physical_state, mdp_state, ids):
        state = super().finalize_reset(physical_state, mdp_state, ids)
        state['jump_hits'][ids] = 0
        feet = self._foot_positions(physical_state)
        for name in ('jump_stance', 'jump_support', 'jump_takeoff'):
            state[name][ids] = feet[ids]
        return state

    def _foot_positions(self, physical_state):
        feet = self.rewards['task'].terms[0][1]._feet
        return foot_positions(physical_state[self.entity, 'body_pose_w'], feet)

    @override
    def _advance_task_state(self, physical_state, state):
        hit = self.metrics['success'](physical_state, state)[0] > 0
        loaded = physical_state[self.sensor, 'loaded'][..., None]
        state['jump_support'] = torch.where(loaded, self._foot_positions(physical_state), state['jump_support'])
        super()._advance_task_state(physical_state, state)
        # Both feet are still up, so their last support is where they took off.
        qualified = (state['maneuver_air_steps'] == self.goal.min_air_steps) & ~state['maneuver_landed']
        state['jump_takeoff'] = torch.where(qualified[..., None], state['jump_support'], state['jump_takeoff'])
        state['jump_hits'] = state['jump_hits'] + hit
        return {}

    @override
    def _handoff(self, state, promote):
        state['jump_root_z'] = state['maneuver_origin'][..., 2:3]
        super()._handoff(state, promote)

    @override
    def _promote(self, state, promote, origin, yaw):
        # A landing on the slot's last step is not recorded yet; both feet are on the ground then.
        landing = state['jump_foot_touchdown']
        landing = torch.where((landing == 0).all(-1, keepdim=True).all(-2, keepdim=True), state['jump_support'], landing)
        state['jump_stance'] = torch.where(promote[..., None], landing, state['jump_stance'])
        super()._promote(state, promote, origin, yaw)

    @override
    def episode_success(self, group, total, state):
        if group != 'task':
            return super().episode_success(group, total, state)
        return (~state['jump_continue'] & (state['jump_hits'] == state['jump_index'] + 1))[:, 0]


@dataclass(frozen=True)
class TwoFootGoalMarker:
    foot_offsets: tuple[tuple[float, float], tuple[float, float]]
    physical_fields = frozenset()
    input_fields = ()
    mdp_fields = ('maneuver_origin', 'maneuver_target_displacement', 'maneuver_target_rotation', 'jump_yaw')

    @property
    def markers(self):
        return (Marker('maneuver/foot_goals', 'points', size=.035, color=0x00E5FF, group='Foot goals'),)

    def _initialize(self, scene):
        return self

    def sample(self, physical_state, mdp_state, inputs=None):
        targets = foot_target_positions(mdp_state, self.foot_offsets)
        points = torch.cat((targets, torch.full_like(targets[..., :1], .01)), -1)
        return {'maneuver/foot_goals': (points, torch.ones_like(points[..., 0], dtype=torch.bool))}
