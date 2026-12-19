"""Stationary-start tasks for trajectory-optimization priors and online RL."""
from dataclasses import replace
from functools import partial
from math import pi

from newrl.assets.robots import assetx_as2, assetx_g1
from newrl.assets.robots.g1 import g1_action_scales
from newrl.collision import MujocoCollisionConfig
from newrl.core.configs import EnvironmentConfig
from newrl.core.mdp import History, ObservationGroup, RewardGroup
from newrl.mdp.actions import JointPosition
from newrl.mdp.episode_ends import Timeout
from newrl.mdp.observations import BodyAngularVelocity, BodyHeight, BodyLinearVelocity, ContactObservation, ProjectedGravity, previous_action
from newrl.mdp.observations import JointPosition as JointPositionObservation
from newrl.mdp.observations import JointVelocity as JointVelocityObservation
from newrl.sensors import ContactSensorConfig
from newrl.solver_adapters import MujocoSimConfig
from newrl.tasks.maneuver.mdp import ManeuverComponent, ManeuverGoal, ManeuverMDP, ManeuverObservation, ManeuverReward
from newrl.terrains import PlaneTerrainConfig
from newrl.utils.config import cs


def _maneuver_task(name, *, robot, root, feet, scale, goal, history):
    if type(history) is not int or history < 1:
        raise ValueError('history must be a positive integer')
    position, velocity = JointPositionObservation('robot'), JointVelocityObservation('robot')
    if history > 1:
        position, velocity = History(position, steps=history), History(velocity, steps=history)
    mdp = ManeuverMDP(
        root_body=root, root_xy_noise=0., root_yaw_noise=0.,
        uniform_root_linear_velocity={}, uniform_joint_position={'.*': (-0.001, 0.001)},
        goal=goal, actions={'position': JointPosition(scale=scale)},
        observations={
            'proprio': ObservationGroup({'joint_pos': position, 'joint_vel': velocity,
                'projected_gravity': ProjectedGravity('robot', root), 'previous_action': previous_action,
                'root_ang_vel': BodyAngularVelocity('robot', root, frame='body')}),
            'privileged': ObservationGroup({'root_lin_vel': BodyLinearVelocity('robot', root, frame='body'),
                                            'root_height': BodyHeight('robot', root),
                                            'feet_loaded': ContactObservation('feet_ground')}),
            'command': ObservationGroup({'maneuver': ManeuverObservation(goal, body=root)}),
        },
        rewards={'task': RewardGroup({'success': ManeuverReward(goal, body=root)})},
        metrics={'success': ManeuverReward(replace(goal, success_reward=1.), body=root)},
        terminations={'horizon': Timeout(goal.horizon)},
    )
    return EnvironmentConfig(name=name, num_envs=4096, robots={'robot': robot}, mdp=mdp,
        solver=MujocoSimConfig(), collision=MujocoCollisionConfig(), terrain=PlaneTerrainConfig(),
        sensors={'feet_ground': ContactSensorConfig('robot', feet)}, reset_graph=True)


def AS2Maneuver(*, history: int = 1, goal: ManeuverGoal | None = None) -> EnvironmentConfig:
    return _maneuver_task('AS2Maneuver', robot=assetx_as2, root='base_link', feet='.*_foot',
                          scale=0.4, goal=goal or ManeuverGoal(), history=history)


def AS2ForwardJump(*, history: int = 1) -> EnvironmentConfig:
    return _maneuver_task('AS2ForwardJump', robot=assetx_as2, root='base_link', feet='.*_foot',
                          scale=0.4, goal=ManeuverGoal(displacement=(0.3, 0.0)), history=history)


def _g1_maneuver_robot():
    # The position matches the stationary stance used by the TO examples.
    # Keep the ordinary joint defaults because actions are offsets from them.
    return replace(assetx_g1(), position=(0.0, 0.0, 0.7792021824))


def _g1_task(name: str, goal: ManeuverGoal, history: int) -> EnvironmentConfig:
    task = _maneuver_task(name, robot=_g1_maneuver_robot, root='pelvis',
                          feet='(left|right)_ankle_roll_link', scale=g1_action_scales(),
                          goal=goal, history=history)
    # Offsets from NewRL's default joint pose, with small reset perturbations.
    task.mdp.uniform_joint_position = {
        '.*_hip_pitch_joint': (0.211, 0.213),
        '.*_knee_joint': (-0.370, -0.368),
        '.*_ankle_pitch_joint': (0.162, 0.164),
        '.*_elbow_joint': (0.679, 0.681),
    }
    return task


def G1Maneuver(*, history: int = 1, goal: ManeuverGoal | None = None) -> EnvironmentConfig:
    return _g1_task('G1Maneuver', goal or ManeuverGoal(horizon=92), history)


def G1JumpTurn(*, history: int = 1) -> EnvironmentConfig:
    cfg = _g1_task('G1JumpTurn', ManeuverGoal(horizon=93, rotation_axis=(0., 0., 1.), rotation=pi), history)
    cfg.mdp.rotation_range = (pi / 2, pi)
    cfg.output_mdp_fields = ('maneuver_touchdown_rotation',)
    return cfg


def _decomposed(factory, suffix, *, history=1, discount=0.99):
    cfg = factory(history=history)
    cfg.name += suffix
    mdp = cfg.mdp
    shaped = suffix == 'Shaped'
    if shaped:
        mdp.track_rise = True
        mdp.observations['command'] = ObservationGroup({
            'maneuver': ManeuverObservation(mdp.goal, body=mdp.root_body, track_rise=True),
        })
    # One group per SAC value head. Distinct names prevent mixing prior objectives.
    weights = {'flight': 1., 'height': 1., 'rotation': 2., 'touchdown': 2., 'recovery': 2.}
    for name, weight in weights.items():
        term = ManeuverComponent(mdp.goal, body=mdp.root_body, component=name,
                                 weight=weight, discount=discount if shaped else None)
        mdp.rewards[f'{suffix.lower()}_{name}'] = RewardGroup({name: term})
    return cfg


MANEUVER_TASKS = {}
for task in (AS2Maneuver, AS2ForwardJump, G1Maneuver, G1JumpTurn):
    MANEUVER_TASKS[task.__name__] = task
    for suffix in ('Sparse', 'Shaped'):
        MANEUVER_TASKS[task.__name__ + suffix] = partial(_decomposed, task, suffix)

for name, factory in MANEUVER_TASKS.items():
    cs.store(name, factory, group='task', factory=True)
