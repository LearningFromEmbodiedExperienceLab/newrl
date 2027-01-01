"""Consecutive jumps on a fixed rhythm, each anchored to the previous actual landing.

Every slot holds one jump and one lookahead. Both feet must leave from where they
last landed and touch down together, each near its own target. The number of jumps
is random and never observed.
"""
from dataclasses import dataclass, replace
from math import isfinite
from typing import override

import torch

from newrl.core.markers import Marker
from newrl.core.mdp import RewardBounds
from newrl.utils.config import runtime_field
from newrl.utils.math import quat_yaw
from .mdp import ManeuverMDP, ManeuverObservation, ManeuverReward, _advance, launched_in_place, maneuver_recovered

Offsets = tuple[tuple[float, float], tuple[float, float]]
_FEET = ('left_ankle_roll_link', 'right_ankle_roll_link')


def _rotate(angle, vector):
    forward, lateral = vector.split(1, -1)
    cosine, sine = angle.cos(), angle.sin()
    return torch.cat((cosine * forward - sine * lateral, sine * forward + cosine * lateral), -1)


def _foot_targets(state, offsets):
    """World XY targets ``[..., 2, 2]`` of the left and right foot at touchdown."""
    center = state['maneuver_origin'][..., :2] + state['maneuver_target_displacement']
    yaw = state['jump_yaw'] + state['maneuver_target_rotation']
    # Reset graph capture forbids copying a CPU tensor of offsets here.
    return torch.stack([center + _rotate(yaw, torch.cat([torch.full_like(yaw, value) for value in offset], -1))
                        for offset in offsets], -2)


def _foot_positions(pose, feet):
    """World XY ``[..., 2, 2]`` of the bodies at the two indices."""
    return torch.stack([pose[..., index, :2] for index in feet], -2)


@dataclass(frozen=True)
class ChainObservation(ManeuverObservation):
    """The current jump, the next one and whether it exists. No jump count or episode clock.

    Positions are in the frame of the previous landing; ``docs/jump-chain.md`` lists the columns.
    """

    slot_steps: int = 100
    foot_offsets: Offsets = ((0., .1), (0., -.1))

    @property
    @override
    def shape(self):
        return torch.Size((37,))

    @override
    def __call__(self, physical_state, state):
        pose = physical_state[self.entity, 'body_pose_w'][..., self._index, :]
        origin = state['maneuver_origin']
        yaw = state['jump_yaw']
        relative = quat_yaw(pose[..., 3:7]).unsqueeze(-1) - yaw
        target = state['maneuver_target_displacement']
        remaining = target - (pose[..., :2] - origin[..., :2])
        miss = (state['maneuver_touchdown'] - target) * state['maneuver_landed']
        clock = torch.where(state['jump_continue'], state['jump_step'] / self.slot_steps,
                            state['jump_step'] / self.goal.horizon)
        foot_miss = state['jump_foot_touchdown'] - _foot_targets(state, self.foot_offsets)
        foot_miss = _rotate(-yaw[..., None, :], foot_miss) * state['maneuver_landed'][..., None]
        stance = state['jump_stance']
        moved = _rotate(-yaw[..., None, :], state['jump_support'] - stance)
        takeoff = _rotate(-yaw[..., None, :], state['jump_takeoff'] - stance) * state['maneuver_takeoff'][..., None]
        return torch.cat((
            _rotate(-yaw, target), state['maneuver_target_rotation'],
            _rotate(-yaw, remaining), relative.sin(), relative.cos(), pose[..., 2:3] - origin[..., 2:3],
            state['maneuver_rotation'], state['maneuver_height'], state['maneuver_air_steps'],
            state['maneuver_takeoff'], state['maneuver_grounded'], state['maneuver_landed'],
            _rotate(-yaw, miss), state['maneuver_touchdown_rotation'],
            state['maneuver_stable_steps'] / self.goal.stable_steps, clock,
            state['jump_next'], state['jump_continue'],
            foot_miss.flatten(-2), state['jump_foot_first_step'] >= 0,
            moved.flatten(-2), takeoff.flatten(-2),
        ), -1)


@dataclass(frozen=True)
class ChainReward(ManeuverReward):
    """Shared landing geometry of the jump payments and the strict success check."""

    payments: int | None = None
    slot_steps: int = 100
    foot_offsets: Offsets = ((0., .1), (0., -.1))
    foot_radius: float = .15
    _feet: tuple[int, ...] = ()

    @override
    def _initialize(self, scene):
        indices, _ = scene.entities[self.entity].find_bodies(_FEET, preserve_order=True)
        return replace(super()._initialize(scene), _feet=tuple(indices))

    def _values(self, physical_state, mdp_state):
        return _advance(physical_state, mdp_state, self.entity, self._index, self.sensor, self.goal)

    def _foot_miss(self, physical_state, mdp_state, values):
        now = values['maneuver_landed'] & ~mdp_state['maneuver_landed']
        feet = _foot_positions(physical_state[self.entity, 'body_pose_w'], self._feet)
        touchdown = torch.where(now[..., None], feet, mdp_state['jump_foot_touchdown'])
        return (touchdown - _foot_targets(mdp_state, self.foot_offsets)).norm(dim=-1)


@dataclass(frozen=True)
class JumpSuccess(ChainReward):
    """Strict metric: the jump is within every tolerance, and the last one also recovers.

    It does not check where the pelvis is at touchdown, since each foot has its own target.
    """

    @property
    @override
    def bounds(self):
        return RewardBounds(0., self.weight, max_payments=self.payments, min_interval=self.slot_steps)

    @override
    def __call__(self, physical_state, mdp_state):
        values = self._values(physical_state, mdp_state)
        continuing = mdp_state['jump_continue']
        deadline = mdp_state['jump_step'] + 1 >= self.goal.horizon
        slot_end = mdp_state['jump_step'] + 1 >= self.slot_steps
        active = torch.where(continuing, slot_end | deadline, deadline)
        turn = values['maneuver_touchdown_rotation'] - values['maneuver_target_rotation']
        miss = self._foot_miss(physical_state, mdp_state, values)
        accurate = ((values['maneuver_height'] >= self.goal.min_height)
                    & (turn.abs() <= self.goal.rotation_tolerance)
                    & (miss <= self.foot_radius).all(-1, keepdim=True)
                    & launched_in_place(mdp_state, self.goal))
        recovered = continuing | maneuver_recovered(values, self.goal)
        return self.weight * (active & values['maneuver_landed'] & accurate & recovered).float(), active


@dataclass(frozen=True)
class SlotBounds(RewardBounds):
    """One payment per slot, anywhere in it, for an unlimited number of slots."""

    slot_steps: int = 1

    @override
    def discounted(self, gamma):
        low, high = super().discounted(gamma)
        if self.max_payments is None and gamma < 1:
            # Pay at the end of one slot, early in the next, then once every slot.
            payments = 1 + gamma ** self.min_interval / (1 - gamma ** self.slot_steps)
            low, high = min(self.low, 0.) * payments, max(self.high, 0.) * payments
        return low, high


@dataclass(frozen=True)
class GradedTouchdownReward(ChainReward):
    """Pay every qualified touchdown once, by its foot and turn errors.

    A perfect touchdown pays ``weight``. An error of ``foot_radius`` in both feet,
    or of the rotation tolerance, leaves 37%. Height, flight and takeoff spot stay hard gates.
    """

    @property
    @override
    def bounds(self):
        return SlotBounds(0., self.weight, max_payments=self.payments,
                          min_interval=self.goal.min_air_steps + 1, slot_steps=self.slot_steps)

    @override
    def __call__(self, physical_state, mdp_state):
        values = self._values(physical_state, mdp_state)
        now = values['maneuver_landed'] & ~mdp_state['maneuver_landed']
        return self.weight * now * self._score(physical_state, mdp_state, values)

    def _score(self, physical_state, mdp_state, values):
        miss = self._foot_miss(physical_state, mdp_state, values) / self.foot_radius
        turn = values['maneuver_touchdown_rotation'] - values['maneuver_target_rotation']
        error = miss.square().mean(-1, keepdim=True) + (turn / self.goal.rotation_tolerance).square()
        return (torch.exp(-error) * (values['maneuver_height'] >= self.goal.min_height)
                * launched_in_place(mdp_state, self.goal))


@dataclass(frozen=True)
class GradedRecoveryReward(GradedTouchdownReward):
    """Pay the final jump's touchdown score again if it ends in a full recovery."""

    @property
    @override
    def bounds(self):
        return RewardBounds(0., self.weight, max_payments=1)

    @override
    def __call__(self, physical_state, mdp_state):
        values = self._values(physical_state, mdp_state)
        ending = ~mdp_state['jump_continue'] & (mdp_state['jump_step'] + 1 >= self.goal.horizon)
        held = values['maneuver_landed'] & (values['maneuver_stable_steps'] >= self.goal.stable_steps)
        return self.weight * (ending & held) * self._score(physical_state, mdp_state, values)


@dataclass(frozen=True)
class ChainDeadline:
    slot_steps: int
    final_steps: int
    physical_fields = frozenset()

    def __call__(self, physical_state, mdp_state):
        limit = torch.where(mdp_state['jump_continue'], self.slot_steps, self.final_steps)
        return mdp_state['jump_step'] >= limit


@dataclass
class JumpChainMDP(ManeuverMDP):
    """Graded payments, while evaluation counts jumps passing the strict ``success`` metric.

    A continuing slot hands off after ``slot_steps``, with no physical reset: the
    next target is relative to the actual touchdown position and heading. Rise is
    measured from standing height throughout. ``jump_stance`` is where each foot
    last landed, ``jump_support`` its latest ground contact, and ``jump_takeoff``
    the contact that the current jump's qualified flight left from.
    """

    slot_steps: int = 100
    continuation_probability: float = .5
    jumps: int | None = None
    sequence: tuple[tuple[float, float, float], ...] = ()
    _commands: torch.Tensor | None = runtime_field()

    @override
    def _initialize(self, scene):
        if not self.goal.min_air_steps < self.slot_steps < self.goal.horizon:
            raise ValueError('Slot must allow flight and be shorter than the final recovery slot')
        if self.terminations['horizon'].slot_steps != self.slot_steps:
            raise ValueError('Configure slot_steps through the G1JumpChain factory')
        if not 0 <= self.continuation_probability < 1:
            raise ValueError('continuation_probability must be in [0, 1)')
        if self.jumps is not None and (type(self.jumps) is not int or self.jumps < 1):
            raise ValueError('jumps must be a positive integer')
        if self.rotation_range is None or not self.samples_displacement:
            raise ValueError('Jump chains require displacement and rotation commands')
        if self.sequence and self.jumps is not None:
            raise ValueError('Specify either jumps or sequence, not both')
        if any(len(row) != 3 or not all(map(isfinite, row)) for row in self.sequence):
            raise ValueError('Each jump requires finite forward, lateral and yaw values')
        if self.goal.foot_gap_steps is None:
            raise ValueError('Jump chains need goal.foot_gap_steps')
        order, names = scene.sensors[self.sensor].find_bodies(_FEET, preserve_order=True)
        if order != [0, 1] or len(scene.sensors[self.sensor].body_names) != 2:
            raise ValueError(f'Contact sensor must hold exactly {_FEET} in order, found {names}')
        bound = super()._initialize(scene)
        if self.sequence:
            bound._commands = torch.tensor(self.sequence, device=bound._nominal_pose.device, dtype=torch.float32)
        payments = len(self.sequence) or self.jumps or (1 if self.continuation_probability == 0 else None)
        group = bound.rewards['task']
        bound.rewards['task'] = replace(group, terms=tuple(
            (name, replace(term, payments=payments)) for name, term in group.terms))
        return bound

    @property
    def _task_reward(self):
        return self.rewards['task'].terms[0][1]

    @override
    def episode_success(self, group, total, state):
        if group != 'task':
            return super().episode_success(group, total, state)
        return (~state['jump_continue'] & (state['jump_hits'] == state['jump_index'] + 1))[:, 0]

    @property
    @override
    def replay_fields(self):
        return (*super().replay_fields, 'jump_step', 'jump_yaw', 'jump_next', 'jump_continue', 'jump_index',
                'jump_touchdown_yaw', 'jump_foot_touchdown', 'jump_foot_first_step', 'jump_hits',
                'jump_stance', 'jump_support', 'jump_takeoff')

    @override
    def initial_state(self, num_envs, action_dim, device):
        state = super().initial_state(num_envs, action_dim, device)
        scalar = state['maneuver_rotation']
        state['jump_step'] = state['episode_step'].clone()
        state['jump_index'] = torch.zeros_like(state['episode_step'])
        state['jump_hits'] = torch.zeros_like(state['episode_step'])
        state['jump_yaw'] = torch.zeros_like(scalar)
        state['jump_touchdown_yaw'] = torch.zeros_like(scalar)
        state['jump_next'] = torch.zeros_like(state['maneuver_origin'])
        state['jump_continue'] = torch.zeros_like(state['maneuver_landed'])
        state['jump_foot_first_step'] = torch.full((num_envs, 2), -1, device=device)
        for name in ('jump_foot_touchdown', 'jump_stance', 'jump_support', 'jump_takeoff'):
            state[name] = torch.zeros(num_envs, 2, 2, device=device)
        return state

    def _lookahead(self, rng, index):
        if self._commands is not None:
            count = len(self.sequence)
            continuing = index + 1 < count
            command = self._commands[(index[..., 0] + 1).clamp(max=count - 1)]
            return {'jump_continue': continuing, 'jump_next': command * continuing}
        samples, successor = self._uniform(rng, 4, torch.float32)
        continuing = (samples[..., :1] < self.continuation_probability if self.jumps is None
                      else index + 1 < self.jumps)
        command = torch.cat([low + (high - low) * sample for (low, high), sample in zip(
            (*self.displacement_bounds, self.rotation_range), samples[..., 1:].split(1, -1), strict=True)], -1)
        return {'jump_continue': continuing, 'jump_next': command * continuing, 'command_rng': successor}

    @override
    def prepare_reset(self, mdp_state, ids):
        state, poses = super().prepare_reset(mdp_state, ids)
        state['jump_index'][ids] = 0
        state['jump_step'][ids] = 0
        if self._commands is not None:
            state['maneuver_target_displacement'][ids] = self._commands[0, :2]
            state['maneuver_target_rotation'][ids] = self._commands[0, 2:3]
        if not self.sequence and (self.jumps == 1 or (self.jumps is None and self.continuation_probability == 0)):
            state['jump_continue'][ids] = False
            state['jump_next'][ids] = 0
        else:
            for name, value in self._lookahead(state['command_rng'][ids], state['jump_index'][ids]).items():
                state[name][ids] = value
        return state, poses

    @override
    def finalize_reset(self, physical_state, mdp_state, ids):
        state = super().finalize_reset(physical_state, mdp_state, ids)
        yaw = quat_yaw(state['maneuver_previous_quat'][ids]).unsqueeze(-1)
        state['jump_yaw'][ids] = yaw
        state['maneuver_target_displacement'][ids] = _rotate(yaw, state['maneuver_target_displacement'][ids])
        state['jump_touchdown_yaw'][ids] = 0
        state['jump_hits'][ids] = 0
        state['jump_foot_touchdown'][ids] = 0
        state['jump_foot_first_step'][ids] = -1
        feet = _foot_positions(physical_state[self.entity, 'body_pose_w'], self._task_reward._feet)
        for name in ('jump_stance', 'jump_support', 'jump_takeoff'):
            state[name][ids] = feet[ids]
        return state

    def prior_reset_rows(self, count, steps, worlds):
        """Draw prior rows, a fifth of them at the handoff step of the first stored jump."""
        rows = torch.randint(steps * worlds, (count,))
        if self.jumps == 1:
            return rows  # No handoff to practise.
        boundary = self.slot_steps * worlds + rows % worlds
        return torch.where(torch.rand(count) < .2, boundary, rows)

    def prepare_prior_reset(self, prior, fresh):
        """Give a recorded state new randomness, and continue past a landed slot boundary."""
        state = prior.copy()
        boundary = (prior['jump_step'] == self.slot_steps) & prior['maneuver_landed'] & fresh['jump_continue']
        state['command_rng'] = fresh['command_rng']
        state['reset_rng'] = fresh['reset_rng']
        state['jump_index'] = torch.where(boundary, 0, prior['jump_index'])
        continuing = prior['jump_continue'] | boundary
        state['jump_next'] = torch.where(continuing, fresh['jump_next'], prior['jump_next'])
        self._handoff(state, boundary)
        return state

    @override
    def _advance_task_state(self, physical_state, state):
        # Everything that reads the decision state comes before the shared update.
        hit = self.metrics['success'](physical_state, state)[0] > 0
        feet = _foot_positions(physical_state[self.entity, 'body_pose_w'], self._task_reward._feet)
        loaded = physical_state[self.sensor, 'loaded'][..., None]
        state['jump_support'] = torch.where(loaded, feet, state['jump_support'])
        landed = state['maneuver_landed']
        super()._advance_task_state(physical_state, state)
        contact = ~landed & state['maneuver_landed']
        yaw = quat_yaw(state['maneuver_previous_quat']).unsqueeze(-1)
        state['jump_touchdown_yaw'] = torch.where(contact, yaw, state['jump_touchdown_yaw'])
        state['jump_step'] = state['jump_step'] + 1
        boundary = state['jump_continue'] & (state['jump_step'] == self.slot_steps)
        self._handoff(state, boundary & state['maneuver_landed'])
        # A handoff in this same step has already cleared the landing.
        now = state['maneuver_landed'] & ~landed
        state['jump_foot_touchdown'] = torch.where(now[..., None], feet, state['jump_foot_touchdown'])
        # Both feet are still up, so their last support is where they took off.
        qualified = (state['maneuver_air_steps'] == self.goal.min_air_steps) & ~state['maneuver_landed']
        state['jump_takeoff'] = torch.where(qualified[..., None], state['jump_support'], state['jump_takeoff'])
        state['jump_hits'] = state['jump_hits'] + hit
        return {}

    def _handoff(self, state, promote):
        """Start the next slot in the worlds of ``promote``, from the actual touchdown."""
        # A landing on the slot's last step is not recorded yet; both feet are on the ground then.
        landing = state['jump_foot_touchdown']
        landing = torch.where((landing == 0).all(-1, keepdim=True).all(-2, keepdim=True), state['jump_support'], landing)
        state['jump_stance'] = torch.where(promote[..., None], landing, state['jump_stance'])
        position = state['maneuver_origin'][..., :2] + state['maneuver_touchdown']
        # Drift and turn since the touchdown already count toward the next jump.
        drift = state['maneuver_rotation'] - state['maneuver_touchdown_rotation']
        command = state['jump_next']
        yaw = state['jump_touchdown_yaw']
        updates = self._lookahead(state['command_rng'], state['jump_index'] + promote.long())
        updates.update({'jump_yaw': yaw,
                        'maneuver_origin': torch.cat((position, state['maneuver_origin'][..., 2:3]), -1),
                        'maneuver_target_displacement': _rotate(yaw, command[..., :2]),
                        'maneuver_target_rotation': command[..., 2:3]})
        for name, value in updates.items():
            state[name] = torch.where(promote, value, state[name])
        state['jump_index'] = state['jump_index'] + promote.long()
        state['jump_step'] = torch.where(promote, 0, state['jump_step'])
        for name in ('touchdown', 'touchdown_rotation', 'height', 'air_steps', 'max_air', 'stable_steps',
                     'takeoff', 'landed'):
            key = 'maneuver_' + name
            state[key] = torch.where(promote, torch.zeros_like(state[key]), state[key])
        state['maneuver_rotation'] = torch.where(promote, drift, state['maneuver_rotation'])
        state['jump_touchdown_yaw'] = torch.where(promote, 0., state['jump_touchdown_yaw'])
        state['jump_foot_touchdown'] = torch.where(promote[..., None], 0., state['jump_foot_touchdown'])
        state['jump_foot_first_step'] = torch.where(promote, -1, state['jump_foot_first_step'])

    @override
    def goal_points(self, mdp_state):
        # Small rings, so recorded clips show where each foot should land.
        points = super().goal_points(mdp_state)
        targets = _foot_targets(mdp_state, self._task_reward.foot_offsets)
        angle = torch.linspace(0, 2 * torch.pi, 9, device=points.device)[:-1]
        rings = targets[:, :, None] + .04 * torch.stack((angle.cos(), angle.sin()), -1)
        rings = torch.cat((rings, torch.full_like(rings[..., :1], .01)), -1)
        return torch.cat((points, rings.flatten(1, 2)), 1)

    @override
    def visualizations(self):
        return (*super().visualizations(), FootGoalMarker(self._task_reward.foot_offsets))

    @override
    def make_hindsight(self):
        raise ValueError('Single-jump hindsight cannot relabel jump chains')


@dataclass(frozen=True)
class FootGoalMarker:
    foot_offsets: Offsets
    physical_fields = frozenset()
    input_fields = ()
    mdp_fields = ('maneuver_origin', 'maneuver_target_displacement', 'maneuver_target_rotation', 'jump_yaw')

    @property
    def markers(self):
        return (Marker('maneuver/foot_goals', 'points', size=.035, color=0x00E5FF, group='Foot goals'),)

    def _initialize(self, scene):
        return self

    def sample(self, physical_state, mdp_state, inputs=None):
        targets = _foot_targets(mdp_state, self.foot_offsets)
        points = torch.cat((targets, torch.full_like(targets[..., :1], .01)), -1)
        return {'maneuver/foot_goals': (points, torch.ones_like(points[..., 0], dtype=torch.bool))}
