"""Consecutive jumps with a single lookahead and touchdown-relative goals."""
from dataclasses import dataclass, replace
from math import isfinite
from typing import override

import torch
from tensordict import TensorDict

from newrl.core.mdp import RewardBounds
from newrl.utils.config import runtime_field
from newrl.utils.math import quat_yaw
from .mdp import ManeuverMDP, ManeuverObservation, ManeuverReward, _advance, launched_in_place, maneuver_recovered, maneuver_success


def _rotate(angle, vector):
    forward, lateral = vector.split(1, -1)
    cosine, sine = angle.cos(), angle.sin()
    return torch.cat((cosine * forward - sine * lateral, sine * forward + cosine * lateral), -1)


def foot_target_positions(state, offsets):
    """World XY targets ``[..., 2, 2]`` of the left and right foot at touchdown."""
    center = state['maneuver_origin'][..., :2] + state['maneuver_target_displacement']
    yaw = state['jump_yaw'] + state['maneuver_target_rotation']
    # Reset graph capture forbids copying a CPU tensor of offsets here.
    return torch.stack([center + _rotate(yaw, torch.cat([torch.full_like(yaw, value) for value in offset], -1))
                        for offset in offsets], -2)


def foot_positions(pose, feet):
    """World XY ``[..., 2, 2]`` of the bodies at the two indices."""
    return torch.stack([pose[..., index, :2] for index in feet], -2)


@dataclass(frozen=True)
class StreamObservation(ManeuverObservation):
    slot_steps: int | None = None

    @property
    @override
    def shape(self):
        return torch.Size((23,))

    @override
    def __call__(self, physical_state, state):
        pose = physical_state[self.entity, 'body_pose_w'][..., self._index, :]
        origin = state['maneuver_origin']
        yaw = state['jump_yaw']
        relative = quat_yaw(pose[..., 3:7]).unsqueeze(-1) - yaw
        target = state['maneuver_target_displacement']
        remaining = target - (pose[..., :2] - origin[..., :2])
        miss = (state['maneuver_touchdown'] - target) * state['maneuver_landed']
        clock = state['jump_step'] / self.goal.horizon
        if self.slot_steps is not None:
            clock = torch.where(state['jump_continue'], state['jump_step'] / self.slot_steps, clock)
        return torch.cat((
            _rotate(-yaw, target), state['maneuver_target_rotation'],
            _rotate(-yaw, remaining), relative.sin(), relative.cos(), pose[..., 2:3] - origin[..., 2:3],
            state['maneuver_rotation'], state['maneuver_height'], state['maneuver_air_steps'],
            state['maneuver_takeoff'], state['maneuver_grounded'], state['maneuver_landed'],
            _rotate(-yaw, miss), state['maneuver_touchdown_rotation'],
            state['maneuver_stable_steps'] / self.goal.stable_steps, clock,
            state['jump_next'], state['jump_continue'],
        ), -1)


@dataclass(frozen=True)
class TwoFootObservation(StreamObservation):
    """Add each foot's local touchdown error and whether it has touched since the last flight."""

    foot_offsets: tuple[tuple[float, float], tuple[float, float]] = ((0., .1), (0., -.1))

    @property
    @override
    def shape(self):
        return torch.Size((29,))

    @override
    def __call__(self, physical_state, state):
        touchdown = state['jump_foot_touchdown']
        miss = touchdown - foot_target_positions(state, self.foot_offsets)
        miss = _rotate(-state['jump_yaw'][..., None, :], miss) * state['maneuver_landed'][..., None]
        return torch.cat((super().__call__(physical_state, state), miss.flatten(-2),
                          state['jump_foot_first_step'] >= 0), -1)


@dataclass(frozen=True)
class ChainObservation(TwoFootObservation):
    """Add how far each foot's last support and its takeoff are from its previous landing."""

    @property
    @override
    def shape(self):
        return torch.Size((37,))

    @override
    def __call__(self, physical_state, state):
        yaw, stance = -state['jump_yaw'][..., None, :], state['jump_stance']
        moved = _rotate(yaw, state['jump_support'] - stance)
        takeoff = _rotate(yaw, state['jump_takeoff'] - stance) * state['maneuver_takeoff'][..., None]
        return torch.cat((super().__call__(physical_state, state), moved.flatten(-2), takeoff.flatten(-2)), -1)


@dataclass(frozen=True)
class StreamReward(ManeuverReward):
    payments: int | None = None
    slot_steps: int | None = None
    # Require the body itself, not only the feet, to touch down near the target.
    body_target: bool = True

    @property
    @override
    def bounds(self):
        interval = self.slot_steps or self.goal.min_air_steps + 1
        return RewardBounds(0., self.weight, max_payments=self.payments, min_interval=interval)

    @override
    def __call__(self, physical_state, mdp_state):
        values = _advance(physical_state, mdp_state, self.entity, self._index, self.sensor, self.goal)
        continuing = mdp_state['jump_continue']
        deadline = mdp_state['jump_step'] + 1 >= self.goal.horizon
        landed = values['maneuver_landed']
        accurate = self._accurate(physical_state, mdp_state, values)
        payment = landed if self.slot_steps is None else mdp_state['jump_step'] + 1 >= self.slot_steps
        active = torch.where(continuing, payment | deadline, deadline)
        recovered = (maneuver_success if self.body_target else maneuver_recovered)(values, self.goal)
        success = landed & accurate & (continuing | recovered)
        return self.weight * (active & success).float(), active

    def _accurate(self, physical_state, mdp_state, values):
        miss = values['maneuver_touchdown'] - values['maneuver_target_displacement']
        turn = values['maneuver_touchdown_rotation'] - values['maneuver_target_rotation']
        near = miss.norm(dim=-1, keepdim=True) <= self.goal.landing_radius
        return ((values['maneuver_height'] >= self.goal.min_height)
                & (near | (not self.body_target))
                & (turn.abs() <= self.goal.rotation_tolerance))


@dataclass(frozen=True)
class TwoFootStreamReward(StreamReward):
    """Also require each foot to touch down near its own target."""

    foot_offsets: tuple[tuple[float, float], tuple[float, float]] = ((0., .1), (0., -.1))
    foot_radius: float = .15
    feet: tuple[str, str] = ('left_ankle_roll_link', 'right_ankle_roll_link')
    _feet: tuple[int, ...] = ()

    @override
    def _initialize(self, scene):
        indices, _ = scene.entities[self.entity].find_bodies(self.feet, preserve_order=True)
        return replace(super()._initialize(scene), _feet=tuple(indices))

    def _foot_miss(self, physical_state, mdp_state, values):
        now = values['maneuver_landed'] & ~mdp_state['maneuver_landed']
        feet = foot_positions(physical_state[self.entity, 'body_pose_w'], self._feet)
        touchdown = torch.where(now[..., None], feet, mdp_state['jump_foot_touchdown'])
        return (touchdown - foot_target_positions(mdp_state, self.foot_offsets)).norm(dim=-1)

    @override
    def _accurate(self, physical_state, mdp_state, values):
        miss = self._foot_miss(physical_state, mdp_state, values)
        return (super()._accurate(physical_state, mdp_state, values)
                & (miss <= self.foot_radius).all(-1, keepdim=True)
                & launched_in_place(mdp_state, self.goal))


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
class GradedTouchdownReward(TwoFootStreamReward):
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
        values = _advance(physical_state, mdp_state, self.entity, self._index, self.sensor, self.goal)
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
        values = _advance(physical_state, mdp_state, self.entity, self._index, self.sensor, self.goal)
        ending = ~mdp_state['jump_continue'] & (mdp_state['jump_step'] + 1 >= self.goal.horizon)
        held = values['maneuver_landed'] & (values['maneuver_stable_steps'] >= self.goal.stable_steps)
        return self.weight * (ending & held) * self._score(physical_state, mdp_state, values)


@dataclass(frozen=True)
class JumpDeadline:
    steps: int
    physical_fields = frozenset()

    def __call__(self, physical_state, mdp_state):
        return mdp_state['jump_step'] >= self.steps


@dataclass
class JumpStreamMDP(ManeuverMDP):
    continuation_probability: float = .5
    jumps: int | None = None
    sequence: tuple[tuple[float, float, float], ...] = ()
    _commands: torch.Tensor | None = runtime_field()

    @override
    def _initialize(self, scene):
        if not 0 <= self.continuation_probability < 1:
            raise ValueError('continuation_probability must be in [0, 1)')
        if self.jumps is not None and (type(self.jumps) is not int or self.jumps < 1):
            raise ValueError('jumps must be a positive integer')
        if self.rotation_range is None or not self.samples_displacement:
            raise ValueError('Jump streams require displacement and rotation commands')
        if self.sequence and self.jumps is not None:
            raise ValueError('Specify either jumps or sequence, not both')
        if any(len(row) != 3 or not all(map(isfinite, row)) for row in self.sequence):
            raise ValueError('Each jump requires finite forward, lateral and yaw values')
        bound = super()._initialize(scene)
        if self.sequence:
            bound._commands = torch.tensor(self.sequence, device=bound._nominal_pose.device, dtype=torch.float32)
        payments = len(self.sequence) or self.jumps or (1 if self.continuation_probability == 0 else None)
        group = bound.rewards['task']
        bound.rewards['task'] = replace(group, terms=tuple(
            (name, replace(term, payments=payments)) for name, term in group.terms))
        return bound

    @override
    def episode_success(self, group, total, state):
        if group != 'task':
            return super().episode_success(group, total, state)
        weight = self.rewards['task'].terms[0][1].weight
        required = (state['jump_index'][:, 0] + 1) * weight
        return ~state['jump_continue'][:, 0] & (total >= required)

    @property
    @override
    def replay_fields(self):
        return (*super().replay_fields, 'jump_step', 'jump_yaw', 'jump_next', 'jump_continue', 'jump_index')

    @override
    def initial_state(self, num_envs, action_dim, device):
        state = super().initial_state(num_envs, action_dim, device)
        state.update(self.stop_fields(state))
        return state

    @staticmethod
    def stop_fields(state):
        return {'jump_step': state['episode_step'].clone(),
                'jump_yaw': torch.zeros_like(state['maneuver_rotation']),
                'jump_next': torch.zeros_like(state['maneuver_origin']),
                'jump_continue': torch.zeros_like(state['maneuver_landed']),
                'jump_index': torch.zeros_like(state['episode_step'])}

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

    def prepare_prior_reset(self, prior, fresh):
        """Reuse the fresh reset's lookahead only while the recorded jump is still in progress."""
        state = prior.copy()
        for name in ('jump_continue', 'jump_next'):
            state[name] = torch.where(prior['maneuver_landed'], prior[name], fresh[name])
        for name in ('command_rng', 'reset_rng'):
            state[name] = fresh[name]
        return state

    @override
    def finalize_reset(self, physical_state, mdp_state, ids):
        state = super().finalize_reset(physical_state, mdp_state, ids)
        yaw = quat_yaw(state['maneuver_previous_quat'][ids]).unsqueeze(-1)
        state['jump_yaw'][ids] = yaw
        state['maneuver_target_displacement'][ids] = _rotate(yaw, state['maneuver_target_displacement'][ids])
        return state

    @override
    def _advance_task_state(self, physical_state, state):
        super()._advance_task_state(physical_state, state)
        promote = state['jump_continue'] & state['maneuver_landed']
        pose = physical_state[self.entity, 'body_pose_w'][..., self._body_index, :]
        yaw = quat_yaw(pose[..., 3:7]).unsqueeze(-1)
        state['jump_step'] = state['jump_step'] + 1
        self._promote(state, promote, pose[..., :3], yaw)
        return {}

    def _promote(self, state, promote, origin, yaw):
        state['jump_step'] = torch.where(promote, 0, state['jump_step'])
        state['jump_index'] = state['jump_index'] + promote.long()
        command = state['jump_next']
        updates = self._lookahead(state['command_rng'], state['jump_index'])
        updates.update({'jump_yaw': yaw, 'maneuver_origin': origin,
                        'maneuver_target_displacement': _rotate(yaw, command[..., :2]),
                        'maneuver_target_rotation': command[..., 2:3]})
        for name, value in updates.items():
            state[name] = torch.where(promote, value, state[name])
        for name in ('touchdown', 'touchdown_rotation', 'rotation', 'height', 'air_steps', 'max_air',
                     'stable_steps', 'takeoff', 'landed'):
            key = 'maneuver_' + name
            state[key] = torch.where(promote, torch.zeros_like(state[key]), state[key])

    @override
    def make_hindsight(self):
        raise ValueError('Single-jump hindsight cannot relabel jump streams')
