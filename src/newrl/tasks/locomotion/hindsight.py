"""Local motion goals for online locomotion replay."""
from abc import abstractmethod
from dataclasses import dataclass
from typing import override

import torch
from tensordict import TensorDict

from newrl.core.hindsight import Hindsight
from newrl.core.mdp import ObservationGroup, RewardGroup
from newrl.tasks.locomotion.terms import twist_tracking
from newrl.utils.math import quat_yaw, wrap_to_pi, yaw_rotate


@dataclass(frozen=True)
class RootMotion:
    """Compact pose and yaw-frame twist, outside the policy observation groups."""
    entity: str
    body: int
    shape = torch.Size([6])

    @property
    def physical_fields(self):
        return frozenset({(self.entity, 'body_pose_w'), (self.entity, 'body_twist_w')})

    def __call__(self, physical_state, mdp_state):
        pose = physical_state[self.entity, 'body_pose_w'][..., self.body, :]
        twist = physical_state[self.entity, 'body_twist_w'][..., self.body, :]
        yaw = quat_yaw(pose[..., 3:7])
        linear = yaw_rotate(-yaw, twist[..., :3])
        return torch.cat((pose[..., :2], yaw[..., None], linear[..., :2], twist[..., 5:6]), -1)


@dataclass(frozen=True)
class GoalSlots:
    """Native commands have a zero mode flag and unused secondary goal."""
    width: int
    physical_fields = frozenset()

    @property
    def shape(self):
        return torch.Size([1 + self.width])

    def __call__(self, physical_state, mdp_state):
        return mdp_state['velocity_command'].new_zeros((*mdp_state.batch_size, 1 + self.width))


def _union(first, second):
    return min(first[0], second[0]), max(first[1], second[1])


class MixedTracking(RewardGroup):
    """Declare the relabeled target tracking alongside the native velocity terms."""

    @property
    @override
    def step_bounds(self):
        return _union(super().step_bounds, twist_tracking('robot', 'base').step_bounds)

    @override
    def discounted_bounds(self, gamma):
        return _union(super().discounted_bounds(gamma), twist_tracking('robot', 'base').discounted_bounds(gamma))


def bind_hindsight(mdp, scene):
    her = mdp.make_hindsight()
    entity = scene.entities[mdp.entity]
    (root,), _ = entity.find_bodies(mdp.root_body)
    if root != entity.root_body_index(scene.model):
        raise ValueError('Hindsight requires the free root as the tracked body')
    mdp.observations['motion'] = ObservationGroup({'root_motion': RootMotion(mdp.entity, root)})
    command = mdp.observations['command']
    if her.separate:
        mdp.observations['command'] = ObservationGroup((*command.terms, ('goal', GoalSlots(her.width))))
        mdp.rewards['tracking'] = MixedTracking(mdp.rewards['tracking'].terms)


@dataclass(frozen=True)
class MotionHindsight(Hindsight):
    steps: int
    separate: bool = True
    fields = ()
    observation_key = 'motion'
    episode_end = False
    width = 3

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError('hindsight_steps must be a positive integer')

    def command(self, native: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """Encode a target for replay or inference, clearing the source command."""
        if not self.separate:
            return goal
        return torch.cat((torch.zeros_like(native[..., :-self.width-1]),
                          torch.ones_like(goal[..., :1]), goal), -1)

    @abstractmethod
    def targets(self, start, future, window):
        """Return current goals, successor goals and tracking scores."""
        ...

    @override
    def relabel(self, batch, memory, observation, complete, attempt):
        """Replace tracking only, keeping source dynamics, other costs and boundaries."""
        future = observation['motion']
        start = batch['observation', 'motion'][:, :1]
        finite = start.isfinite().all(-1) & future.isfinite().all(-1).all(-1, keepdim=True)
        eligible = complete & finite
        selected = attempt & eligible
        mask = selected[:, None] & batch['valid']
        current, successor, scores = self.targets(start, future, batch.size(1))
        for obs, goal in ((batch['observation'], current), (batch['next', 'observation'], successor)):
            native = obs['command']
            obs['command'] = torch.where(mask, self.command(native, goal), native)
        reward = batch['next', 'reward', 'tracking']
        if reward.size(-1) != scores.size(-1):
            # Parkour has one or two terms. SAC sums each group into a single head.
            scores = torch.nn.functional.pad(scores.sum(-1, keepdim=True), (0, reward.size(-1) - 1))
        batch['next', 'reward', 'tracking'] = torch.where(mask, scores, reward)
        return {'her/attempted': attempt.float().mean(), 'her/eligible': eligible.float().mean(),
                'her/relabeled': selected.float().mean()}


class TwistHindsight(MotionHindsight):
    """Mean local forward, lateral and yaw speeds held for the full backup."""

    @override
    def context_steps(self, window):
        return max(window, self.steps)

    @override
    def targets(self, start, future, window):
        goal = future[:, :self.steps, 3:].mean(1, keepdim=True).expand(-1, window, -1)
        return goal, goal, tracking_scores(future[:, :window, 3:], goal)


def relative_pose(origin, target):
    """World XY/yaw to forward, left, shortest heading difference."""
    delta = target - origin
    xy = yaw_rotate(-origin[..., 2].expand_as(delta[..., 2]), delta)[..., :2]
    return torch.cat((xy, wrap_to_pi(delta[..., 2:3])), -1)


class TrajectoryHindsight(MotionHindsight):
    """A rolling path of K poses in each decision's current yaw frame."""

    @property
    @override
    def width(self):
        return 3 * self.steps

    @override
    def context_steps(self, window):
        return window + self.steps

    @override
    def targets(self, start, future, window):
        poses = torch.cat((start[..., :3], future[..., :3]), 1)
        origins = poses[:, :window+1, None]
        waypoints = future[..., :3].unfold(1, self.steps, 1).transpose(-2, -1)
        paths = relative_pose(origins, waypoints).flatten(2)
        current = paths[:, :-1]
        # A recorded path hits its first waypoint exactly. Score in the same
        # frame as the command, without a spurious error at the yaw branch cut.
        reached = relative_pose(poses[:, :window], future[:, :window, :3])
        return current, paths[:, 1:], self.score(reached, current[..., :3])

    @staticmethod
    def score(reached, waypoint):
        error = reached - waypoint
        xy = error[..., :2].square().sum(-1, keepdim=True)
        yaw = wrap_to_pi(error[..., 2:3]).square()
        return torch.cat((2 * (-xy / .05**2).exp(), 1.2 * (-yaw / .1**2).exp()), -1)


def tracking_scores(measured, goal):
    return torch.cat([term.score(measured[..., term.components] - goal[..., term.components],
                                 goal[..., term.components])
                      for _, term in twist_tracking('robot', 'base').terms], -1)
