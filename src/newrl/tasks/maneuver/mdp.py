"""Restorable task memory for trajectory-optimized maneuvers.

The objective describes task outcomes. It does not depend on a reference
trajectory, so demonstrations and online rollouts share the same MDP.
"""
from dataclasses import dataclass, field, replace
from math import isfinite, pi, sqrt
from typing import Self, TYPE_CHECKING, override

import torch
from tensordict import TensorDict

from newrl.core.hindsight import Hindsight
from newrl.core.markers import Marker
from newrl.core.mdp import PotentialBounds, RewardBounds, TermOutput
from newrl.utils.config import runtime_field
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
    # Hold the recovery at the touchdown spot instead of at the goal.
    touchdown_position: bool = False
    # Land only when both feet touch down within this many steps. None accepts any foot.
    foot_gap_steps: int | None = None
    # Count a jump only if both feet leave the ground this close to where they last landed.
    takeoff_radius: float | None = None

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


def target_position(values, goal: ManeuverGoal, like: torch.Tensor) -> torch.Tensor:
    """Commanded XY displacement ``[..., 2]``: the sampled one, else the goal's."""
    if 'maneuver_target_displacement' in values.keys():
        return values['maneuver_target_displacement']
    return torch.cat([torch.full_like(like[..., :1], value) for value in goal.displacement], -1)


def _advance(physical: TensorDict, state: TensorDict, entity: str, body_index: int,
             sensor: str, goal: ManeuverGoal) -> dict[str, torch.Tensor]:
    pose = physical[entity, 'body_pose_w'][..., body_index, :]
    loaded = physical[sensor, 'loaded']
    contact = loaded.any(-1, keepdim=True)
    # A spawn may begin above the ground. It is not a takeoff until the
    # robot has first made contact with the ground.
    grounded = state['maneuver_grounded'] | contact
    air = ~contact & grounded
    air_steps = torch.where(air, state['maneuver_air_steps'] + 1, 0)
    max_air = torch.maximum(state['maneuver_max_air'], air_steps)
    takeoff = state['maneuver_takeoff'] | (max_air >= goal.min_air_steps)
    extra = {}
    landing = contact
    if goal.foot_gap_steps is not None:
        # Keep each foot's first touch until the next qualified flight, so that
        # tapping both feet again cannot repair a one-foot landing.
        now = state['jump_step']
        first = torch.where(air_steps >= goal.min_air_steps, -1, state['jump_foot_first_step'])
        first = torch.where(loaded & takeoff & (first < 0), now, first)
        landing = (loaded.all(-1, keepdim=True) & (first >= 0).all(-1, keepdim=True)
                   & (now - first.amin(-1, keepdim=True) <= goal.foot_gap_steps))
        extra['jump_foot_first_step'] = first
    landed_now = takeoff & landing & ~state['maneuver_landed']
    landed = state['maneuver_landed'] | landed_now
    displacement = pose[..., :2] - state['maneuver_origin'][..., :2]
    touchdown = torch.where(landed_now, displacement, state['maneuver_touchdown'])
    height = torch.maximum(state['maneuver_height'], pose[..., 2:3] - state['maneuver_origin'][..., 2:3])
    if 'jump_touchdown_yaw' in state.keys():
        height = torch.where(state['maneuver_landed'], state['maneuver_height'], height)
    q = pose[..., 3:7]
    delta = quat_mul(quat_conjugate(state['maneuver_previous_quat']), q)
    delta = torch.where(delta[..., 3:4] < 0, -delta, delta)
    axis_norm = sqrt(sum(value * value for value in goal.rotation_axis))
    component = sum(delta[..., i:i+1] * (value / axis_norm) for i, value in enumerate(goal.rotation_axis))
    increment = 2 * torch.atan2(component, delta[..., 3:4])
    rotation = state['maneuver_rotation'] + increment
    if 'maneuver_target_displacement' in state.keys():
        extra['maneuver_target_displacement'] = state['maneuver_target_displacement']
    if 'maneuver_target_rotation' in state.keys():
        extra['maneuver_target_rotation'] = state['maneuver_target_rotation']
        extra['maneuver_touchdown_rotation'] = torch.where(
            landed_now, rotation, state['maneuver_touchdown_rotation'])
    upright = 1 - 2 * (q[..., 0:1].square() + q[..., 1:2].square())
    # The touchdown spot is goal independent, so relabeling never changes the recovery counter.
    target = touchdown if goal.touchdown_position else target_position(state, goal, displacement)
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


def launched_in_place(state, goal: ManeuverGoal) -> torch.Tensor:
    """Whether both feet took off near their previous landing, rather than after walking."""
    if goal.takeoff_radius is None:
        return torch.ones_like(state['maneuver_landed'])
    moved = (state['jump_takeoff'] - state['jump_stance']).norm(dim=-1)
    return (moved <= goal.takeoff_radius).all(-1, keepdim=True)


def rotation_error(values, goal: ManeuverGoal) -> torch.Tensor:
    key = 'maneuver_touchdown_rotation' if goal.touchdown_heading else 'maneuver_rotation'
    return (values[key] - values.get('maneuver_target_rotation', goal.rotation)).abs()


def maneuver_recovered(values, goal: ManeuverGoal) -> torch.Tensor:
    """Success wherever the body touched down."""
    aligned = rotation_error(values, goal) <= goal.rotation_tolerance
    if goal.touchdown_heading:
        aligned = aligned & ((values['maneuver_rotation'] - values['maneuver_target_rotation']).abs() <= goal.rotation_tolerance)
    return (values['maneuver_landed'] & (values['maneuver_height'] >= goal.min_height)
            & aligned
            & (values['maneuver_stable_steps'] >= goal.stable_steps))


def maneuver_success(values, goal: ManeuverGoal) -> torch.Tensor:
    target = target_position(values, goal, values['maneuver_touchdown'])
    return (maneuver_recovered(values, goal)
            & ((values['maneuver_touchdown']-target).norm(dim=-1, keepdim=True) <= goal.landing_radius))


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
        axis = torch.cat([torch.full_like(base, value) for value in self.goal.rotation_axis], -1)
        constant = torch.cat((target_position(state, self.goal, state['maneuver_touchdown']), axis), -1)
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
            error = (xy - target_position(state, goal, xy)).norm(dim=-1, keepdim=True)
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


def _settle_alignment(error):
    """Share of the pose terms paid for a touchdown this far from the command.

    The floor keeps the factor invertible, so relabeling can replace it exactly.
    """
    return .1 + .9 * torch.exp(-(error / .7).square())


def _settle_nearness(miss):
    """Share of the pose terms paid for a touchdown this far from the commanded spot."""
    return .1 + .9 * torch.exp(-(miss / .3).square())


@dataclass(frozen=True)
class ManeuverSettle(ManeuverReward):
    """Paid every step after touchdown for settling at the commanded heading.

    ``facing`` follows the accumulated rotation. ``upright`` (``body``), ``stay``
    (at the touchdown spot, within the landing radius) and ``arms`` (``joints``
    at their default) are scaled by the touchdown angle, so that a hop without
    the commanded turn earns little. A goal away from the start also scales all
    four by the touchdown position, so that a hop in place earns little. So does
    a sampled displacement, whatever its value.
    """

    component: str = 'facing'
    weight: float = .25
    joints: str = ''
    root: str = 'pelvis'
    _root_index: int = -1
    _joint_ids: torch.Tensor | None = runtime_field()
    _default: torch.Tensor | None = runtime_field()

    @property
    @override
    def physical_fields(self):
        fields = super().physical_fields
        return fields | {(self.entity, 'joint_pos')} if self.component == 'arms' else fields

    @property
    @override
    def bounds(self) -> RewardBounds:
        return RewardBounds(0., self.weight)

    @override
    def _initialize(self, scene: 'Scene') -> Self:
        indices, _ = scene.entities[self.entity].find_bodies(self.root)
        if len(indices) != 1:
            raise ValueError('Maneuver root must identify exactly one body')
        bound = replace(super()._initialize(scene), _root_index=indices[0])
        if self.component != 'arms':
            return bound
        entity = scene.entities[self.entity]
        ids, _ = entity.find_joints(self.joints)
        ids = torch.as_tensor(ids, device=entity.default_position.device)
        return replace(bound, _joint_ids=ids, _default=entity.default_position[0, ids].clone())

    @override
    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        # The sensor and root memory follow the pelvis; only ``upright`` reads ``body``.
        root = self._root_index
        state = _advance(physical_state, mdp_state, self.entity, root, self.sensor, self.goal)
        target = state.get('maneuver_target_rotation', self.goal.rotation)
        if self.component == 'facing':
            score = torch.exp(-((state['maneuver_rotation'] - target) / self.goal.rotation_tolerance).square())
        else:
            key = 'maneuver_touchdown_rotation' if self.goal.touchdown_heading else 'maneuver_rotation'
            score = _settle_alignment(state.get(key, state['maneuver_rotation']) - target)
            poses = physical_state[self.entity, 'body_pose_w']
            if self.component == 'upright':
                q = poses[..., self._index, 3:7]
                cosine = 1 - 2 * (q[..., 0:1].square() + q[..., 1:2].square())
                score = score * torch.exp(-(torch.acos(cosine.clamp(-1, 1)) / .35).square())
            elif self.component == 'stay':
                displacement = poses[..., root, :2] - mdp_state['maneuver_origin'][..., :2]
                from_goal = displacement - target_position(state, self.goal, displacement)
                score = (score * torch.exp(-((displacement - state['maneuver_touchdown']).norm(dim=-1, keepdim=True) / .1).square())
                         * (from_goal.norm(dim=-1, keepdim=True) <= self.goal.landing_radius))
            else:
                error = physical_state[self.entity, 'joint_pos'].index_select(-1, self._joint_ids) - self._default
                score = score * torch.exp(-error.square().mean(-1, keepdim=True) / .5 ** 2)
        if any(self.goal.displacement) or 'maneuver_target_displacement' in state.keys():
            touchdown = state['maneuver_touchdown']
            score = score * _settle_nearness((touchdown - target_position(state, self.goal, touchdown)).norm(dim=-1, keepdim=True))
        recovery = state['maneuver_landed']
        if 'jump_continue' in mdp_state.keys():
            recovery = recovery & ~mdp_state['jump_continue'] & launched_in_place(mdp_state, self.goal)
        return self.weight * score * recovery


def goal_points(goal: ManeuverGoal, state: TensorDict) -> torch.Tensor:
    """A ring of the landing radius on the ground at the goal, and dots towards the goal heading."""
    origin = state['maneuver_origin']
    angle = torch.linspace(0, 2 * pi, 33, device=origin.device)[:-1]
    ring = goal.landing_radius * torch.stack((angle.cos(), angle.sin()), -1)
    center = origin[:, :2] + target_position(state, goal, origin)
    points = center[:, None] + ring
    if goal.rotation_axis[:2] == (0., 0.):
        # Yaw now, minus the turn so far, is the start heading.
        x, y, z, w = state['maneuver_previous_quat'].unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
        target = state.get('maneuver_target_rotation', None)
        target = goal.rotation if target is None else target[:, 0]
        heading = yaw + goal.rotation_axis[2] / abs(goal.rotation_axis[2]) * (target - state['maneuver_rotation'][:, 0])
        radius = goal.landing_radius * torch.linspace(.3, 1.6, 8, device=origin.device)
        arrow = radius[:, None] * torch.stack((heading.cos(), heading.sin()), -1)[:, None]
        points = torch.cat((points, center[:, None] + arrow), 1)
    return torch.cat((points, torch.full_like(points[..., :1], .01)), -1)


@dataclass(frozen=True)
class ManeuverGoalMarker:
    """The goal points in the browser viewer."""

    goal: ManeuverGoal

    physical_fields = frozenset()
    input_fields = ()

    @property
    def mdp_fields(self) -> tuple[str, ...]:
        target = ('maneuver_target_rotation',) if self.sampled_rotation else ()
        if self.sampled_displacement:
            target += ('maneuver_target_displacement',)
        return ('maneuver_origin', 'maneuver_previous_quat', 'maneuver_rotation', *target)

    sampled_rotation: bool = False
    sampled_displacement: bool = False

    @property
    def markers(self) -> tuple[Marker, ...]:
        return (Marker('maneuver/goal', 'points', size=0.018, color=0xFF8C1A, group='Goal'),)

    def _initialize(self, scene: 'Scene') -> Self:
        return self

    def sample(self, physical_state: TensorDict, mdp_state: TensorDict, inputs: TensorDict | None = None):
        points = goal_points(self.goal, mdp_state)
        return {'maneuver/goal': (points, torch.ones_like(points[..., 0], dtype=torch.bool))}


@dataclass
class ManeuverMDP(LocomotionMDP):
    goal: ManeuverGoal = ManeuverGoal()
    sensor: str = 'feet_ground'
    track_rise: bool = False
    rotation_range: tuple[float, float] | None = None
    # Commanded landing displacement in metres, drawn at each reset. An axis
    # without a range keeps the goal's value.
    displacement_x_range: tuple[float, float] | None = None
    displacement_y_range: tuple[float, float] | None = None
    _body_index: int = -1

    @override
    def _initialize(self, scene: 'Scene') -> Self:
        if self.rotation_range is not None:
            low, high = self.rotation_range
            if not (isfinite(low) and isfinite(high) and low <= high):
                raise ValueError('Invalid rotation range in radians')
        for axis in (self.displacement_x_range, self.displacement_y_range):
            if axis is not None and not (isfinite(axis[0]) and isfinite(axis[1]) and axis[0] <= axis[1]):
                raise ValueError('Invalid displacement range in metres')
        if self.samples_displacement and not self.goal.touchdown_position:
            raise ValueError('A sampled displacement needs touchdown_position')
        bound = super()._initialize(scene)
        indices, _ = scene.entities[self.entity].find_bodies(self.root_body)
        if len(indices) != 1:
            raise ValueError('Maneuver root must identify exactly one body')
        bound._body_index = indices[0]
        return bound

    @property
    def samples_displacement(self) -> bool:
        return self.displacement_x_range is not None or self.displacement_y_range is not None

    @property
    def displacement_bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Command range of each axis."""
        ranges = (self.displacement_x_range, self.displacement_y_range)
        return tuple((value, value) if axis is None else tuple(axis)
                     for axis, value in zip(ranges, self.goal.displacement, strict=True))

    @override
    def initial_state(self, num_envs: int, action_dim: int, device: torch.device) -> TensorDict:
        state = super().initial_state(num_envs, action_dim, device)
        zero = torch.zeros(num_envs, 1, device=device)
        if self.rotation_range is not None:
            state['maneuver_target_rotation'] = torch.full_like(zero, self.goal.rotation)
            state['maneuver_touchdown_rotation'] = zero.clone()
        if self.samples_displacement:
            state['maneuver_target_displacement'] = torch.cat(
                [torch.full_like(zero, value) for value in self.goal.displacement], -1)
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
        if self.samples_displacement:
            extra += ('maneuver_target_displacement',)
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
        for column, axis in enumerate((self.displacement_x_range, self.displacement_y_range)):
            if axis is not None:
                low, high = axis
                draw, rng = self._uniform(state['command_rng'][ids], 1, torch.float32)
                state['command_rng'][ids] = rng
                state['maneuver_target_displacement'][ids, column:column + 1] = low + (high - low) * draw
        return state, poses

    @override
    def finalize_reset(self, physical_state: TensorDict, mdp_state: TensorDict, ids: torch.Tensor | slice) -> TensorDict:
        state = super().finalize_reset(physical_state, mdp_state, ids)
        pose = physical_state[self.entity, 'body_pose_w'][..., self._body_index, :]
        for key in self.replay_fields:
            if key.startswith('maneuver_') and not key.startswith('maneuver_target_'):
                state[key][ids] = 0
        state['maneuver_origin'][ids] = pose[ids, :3]
        state['maneuver_previous_quat'][ids] = pose[ids, 3:7]
        return state

    @override
    def _advance_task_state(self, physical_state: TensorDict, state: TensorDict) -> dict[str, torch.Tensor]:
        state.update(_advance(physical_state, state, self.entity, self._body_index, self.sensor, self.goal))
        return {}

    @override
    def goal_points(self, mdp_state: TensorDict) -> torch.Tensor:
        return goal_points(self.goal, mdp_state)

    @override
    def visualizations(self):
        marker = ManeuverGoalMarker(self.goal, self.rotation_range is not None, self.samples_displacement)
        return (*super().visualizations(), marker)

    def make_hindsight(self) -> 'RotationHindsight | DisplacementHindsight':
        if self.samples_displacement:
            return self._displacement_hindsight()
        if self.rotation_range is None or self.rotation_range[0] >= self.rotation_range[1]:
            raise ValueError('Rotation hindsight requires a sampled rotation range')
        components = {key: group.terms[0][1] for key, group in self.rewards.items()
                      if isinstance(group.terms[0][1], ManeuverComponent)
                      and group.terms[0][1].component == 'rotation'}
        success = self.rewards['task'].terms[0][1]
        if not isinstance(success, ManeuverReward):
            raise ValueError('Rotation hindsight requires a ManeuverReward task term')
        settle = {key: tuple(term for _, term in group.terms) for key, group in self.rewards.items()
                  if isinstance(group.terms[0][1], ManeuverSettle)}
        return RotationHindsight(self.goal, self.rotation_range, components, success.weight, settle)

    def _displacement_hindsight(self) -> 'DisplacementHindsight':
        bounds = self.displacement_bounds
        if self.rotation_range is not None or all(low >= high for low, high in bounds):
            raise ValueError('Displacement hindsight requires a sampled displacement and a fixed rotation')
        components = {key: group.terms[0][1] for key, group in self.rewards.items()
                      if isinstance(group.terms[0][1], ManeuverComponent)
                      and group.terms[0][1].component == 'touchdown'}
        success = self.rewards['task'].terms[0][1]
        settle = {key: tuple(term for _, term in group.terms) for key, group in self.rewards.items()
                  if isinstance(group.terms[0][1], ManeuverSettle)}
        return DisplacementHindsight(self.goal, bounds, components, success.weight, settle)


@dataclass(frozen=True)
class RotationHindsight(Hindsight):
    """Replay-only rotation substitution. XY, flight and recovery memory are goal independent."""

    goal: ManeuverGoal
    bounds: tuple[float, float]
    components: dict[str, ManeuverComponent]
    success_weight: float = 10.0
    settle: dict[str, tuple[ManeuverSettle, ...]] = field(default_factory=dict)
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
        commanded = current[..., 5:6].clone()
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
        for key, terms in self.settle.items():
            # One column per term. Only ``facing`` reads the command beyond the shared alignment.
            touchdown = after['maneuver_touchdown_rotation']
            ratio = (_settle_alignment(touchdown - after['maneuver_target_rotation'])
                     / _settle_alignment(touchdown - commanded))
            error = after['maneuver_rotation'] - after['maneuver_target_rotation']
            facing = torch.exp(-(error / self.goal.rotation_tolerance).square()) * after['maneuver_landed']
            value = torch.cat([term.weight * facing if term.component == 'facing'
                               else rewards[key][..., i:i+1] * ratio for i, term in enumerate(terms)], -1)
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


@dataclass(frozen=True)
class DisplacementHindsight(Hindsight):
    """Replay-only displacement substitution. Flight and recovery memory are goal independent."""

    goal: ManeuverGoal
    bounds: tuple[tuple[float, float], tuple[float, float]]
    components: dict[str, ManeuverComponent]
    success_weight: float = 10.0
    settle: dict[str, tuple[ManeuverSettle, ...]] = field(default_factory=dict)
    fields = ()

    observation_key = 'command'
    episode_end = True

    @override
    def context_steps(self, window: int) -> int:
        return self.goal.horizon

    @staticmethod
    def _memory(command):
        # Inverse of ManeuverObservation for the terms affected by the displacement.
        return {'maneuver_target_displacement': command[..., 0:2].clone(),
                'maneuver_touchdown': command[..., 20:22],
                'maneuver_rotation': command[..., 22:23],
                'maneuver_height': command[..., 23:24],
                'maneuver_stable_steps': command[..., 26:27],
                'maneuver_takeoff': command[..., 27:28].bool(),
                'maneuver_landed': command[..., 28:29].bool()}

    @override
    def relabel(self, batch: TensorDict, memory: TensorDict, observation: TensorDict,
                complete: torch.Tensor, attempt: torch.Tensor) -> dict[str, torch.Tensor]:
        """Command the spot the first touchdown reached, clamped to the ranges.

        Relabel complete episodes whose touchdown is then within the landing
        radius, so a miss outside the ranges still counts, as does the recovery.
        """
        terminal = observation['command']
        outcome = self._memory(terminal)
        touchdown = outcome['maneuver_touchdown']
        target = torch.cat([touchdown[..., i:i+1].clamp(*axis) for i, axis in enumerate(self.bounds)], -1)
        commanded = outcome['maneuver_target_displacement']
        outcome['maneuver_target_displacement'] = target
        miss = (touchdown - target).norm(dim=-1, keepdim=True)
        eligible = (complete & terminal.isfinite().all(-1, keepdim=True)
                    & outcome['maneuver_landed'] & outcome['maneuver_takeoff']
                    & (outcome['maneuver_height'] >= self.goal.min_height)
                    & (miss <= self.goal.landing_radius))
        selected = attempt & eligible & ((target - commanded).abs().amax(-1, keepdim=True) > 1e-4)
        mask = selected[:, None] & batch['valid']
        current = batch['observation', 'command']
        successor = batch['next', 'observation', 'command']
        previous = self._memory(successor)['maneuver_target_displacement']
        for command in (current, successor):
            command[..., 0:2] = torch.where(mask, target[:, None], command[..., 0:2])

        before, after = self._memory(current), self._memory(successor)
        final = batch['mdp_state', 'episode_step'] + 1 >= self.goal.horizon
        rewards = batch['next', 'reward']
        task = (final & maneuver_success(after, self.goal)).float() * self.success_weight
        rewards['task'] = torch.where(mask, task, rewards['task'])
        for key, term in self.components.items():
            value = term.evaluate(before, after, final)
            if term.discount is None:
                value, _ = value
            rewards[key] = torch.where(mask, value, rewards[key])
        touchdown = after['maneuver_touchdown']
        relabeled = after['maneuver_target_displacement']
        nearness = _settle_nearness((touchdown - relabeled).norm(dim=-1, keepdim=True))
        ratio = nearness / _settle_nearness((touchdown - previous).norm(dim=-1, keepdim=True))
        # ``stay`` also checks the goal radius, which has no ratio. Rescore it from the root position.
        from_start = successor[..., 6:8] - successor[..., 13:15]
        stay = (_settle_alignment(after['maneuver_rotation'] - self.goal.rotation)
                * torch.exp(-((from_start - touchdown).norm(dim=-1, keepdim=True) / .1).square())
                * ((from_start - relabeled).norm(dim=-1, keepdim=True) <= self.goal.landing_radius)
                * nearness
                * after['maneuver_landed'])
        for key, terms in self.settle.items():
            value = torch.cat([term.weight * stay if term.component == 'stay'
                               else rewards[key][..., i:i+1] * ratio for i, term in enumerate(terms)], -1)
            rewards[key] = torch.where(mask, value, rewards[key])
        rates = torch.cat((eligible, selected, selected & maneuver_success(outcome, self.goal)), -1).float().mean(0)
        return {'her/attempted': attempt.float().mean(), 'her/eligible': rates[0], 'her/relabeled': rates[1],
                'her/success': (selected & maneuver_success(outcome, self.goal)).sum() / selected.sum().clamp_min(1)}
