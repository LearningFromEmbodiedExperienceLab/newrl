"""Stationary-start tasks for trajectory-optimization priors and online RL."""
from dataclasses import replace
from functools import partial
from math import pi

from newrl.assets.robots import assetx_as2, assetx_g1
from newrl.assets.robots.g1 import g1_action_clamps, g1_action_scales
from newrl.collision import MujocoCollisionConfig
from newrl.core.configs import EnvironmentConfig
from newrl.core.mdp import History, ObservationGroup, RewardGroup
from newrl.mdp.actions import JointPosition
from newrl.mdp.episode_ends import HeightTermination, IllegalContact, TiltTermination, Timeout
from newrl.mdp.observations import BodyAngularVelocity, BodyHeight, BodyLinearVelocity, ContactObservation, ProjectedGravity, previous_action
from newrl.mdp.observations import JointPosition as JointPositionObservation
from newrl.mdp.observations import JointVelocity as JointVelocityObservation
from newrl.mdp.rewards import ActionClip, ActionRate, JointAcc2, JointEnergy1, JointVel2, Survival
from newrl.sensors import ContactSensorConfig
from newrl.solver_adapters import MujocoSimConfig
from newrl.tasks.maneuver.mdp import ManeuverComponent, ManeuverGoal, ManeuverMDP, ManeuverObservation, ManeuverReward, ManeuverSettle
from newrl.tasks.maneuver.stream import (
    ChainObservation, GradedRecoveryReward, GradedTouchdownReward, JumpDeadline, JumpStreamMDP, StreamObservation, StreamReward,
    TwoFootObservation, TwoFootStreamReward,
)
from newrl.tasks.maneuver.rhythm import JumpChainMDP, RhythmDeadline, RhythmMDP, TwoFootRhythmMDP
from newrl.terrains import PlaneTerrainConfig
from newrl.utils.config import cs


def _maneuver_task(name, *, robot, root, feet, scale, goal, history, clamp=None, mdp_type=ManeuverMDP):
    if type(history) is not int or history < 1:
        raise ValueError('history must be a positive integer')
    position, velocity = JointPositionObservation('robot'), JointVelocityObservation('robot')
    if history > 1:
        position, velocity = History(position, steps=history), History(velocity, steps=history)
    mdp = mdp_type(
        root_body=root, root_xy_noise=0., root_yaw_noise=0.,
        uniform_root_linear_velocity={}, uniform_joint_position={'.*': (-0.001, 0.001)},
        goal=goal, actions={'position': JointPosition(scale=scale, clamp=clamp)},
        observations={
            'proprio': ObservationGroup({'joint_pos': position, 'joint_vel': velocity,
                'projected_gravity': ProjectedGravity('robot', root), 'previous_action': previous_action,
                'root_ang_vel': BodyAngularVelocity('robot', root, frame='body')}),
            'privileged': ObservationGroup({'root_lin_vel': BodyLinearVelocity('robot', root, frame='body'),
                                            'root_height': BodyHeight('robot', root),
                                            'feet_loaded': ContactObservation('feet_ground')}),
            'command': ObservationGroup({'maneuver': ManeuverObservation(goal, body=root)}),
        },
        rewards={
            'task': RewardGroup({'success': ManeuverReward(goal, body=root, weight=150.)}),
            # The survival bonus is paid every step and success once at the horizon.
            'regularization': RewardGroup({
                'action_rate': ActionRate(weight=0.002),
                'joint_energy1': JointEnergy1(weight=0.0001),
                'joint_vel2': JointVel2(weight=2.0e-4),
                'joint_acc2': JointAcc2(weight=1.0e-7),
                'survival': Survival(weight=1.0),
                # The heaviest clipping seen in trained policies discards 2.7 channels' worth
                # of action, which costs less than survival pays, so ending early never helps.
                **({} if clamp is None else {'action_clip': ActionClip(weight=0.3)}),
            }),
        },
        metrics={'success': ManeuverReward(goal, body=root, weight=1.)},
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


def AS2Backflip(*, history: int = 1) -> EnvironmentConfig:
    # Negative pitch rotates the forward-facing body upward and backward.
    cfg = _maneuver_task('AS2Backflip', robot=_as2_backflip_robot, root='base_link', feet='.*_foot',
                         scale=0.4, goal=ManeuverGoal(rotation=-2 * pi), history=history)
    cfg.mdp.uniform_joint_position = {
        '.*L_hip_joint': (-0.101, -0.099), '.*R_hip_joint': (0.099, 0.101),
        'F[L,R]_thigh_joint': (0.199, 0.201), 'R[L,R]_thigh_joint': (0.099, 0.101),
        '.*_calf_joint': (-0.301, -0.299),
    }
    return cfg


def _as2_backflip_robot():
    return replace(assetx_as2(), position=(0.0, 0.0, 0.29245774))


def _g1_maneuver_robot():
    # The position matches the stationary stance used by the TO examples.
    # Keep the ordinary joint defaults because actions are offsets from them.
    return replace(assetx_g1(), position=(0.0, 0.0, 0.7792021824))


def _g1_task(name: str, goal: ManeuverGoal, history: int, mdp_type=ManeuverMDP) -> EnvironmentConfig:
    task = _maneuver_task(name, robot=_g1_maneuver_robot, root='pelvis',
                          feet='(left|right)_ankle_roll_link', scale=g1_action_scales(),
                          clamp=g1_action_clamps(),
                          goal=goal, history=history, mdp_type=mdp_type)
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


def _g1_jump_turn(name: str, goal: ManeuverGoal, history: int, mdp_type=ManeuverMDP) -> EnvironmentConfig:
    # Horizon 193 is the prior length plus two seconds (100 steps at 50 Hz) of
    # recovery. Fallen worlds end early instead of idling until the horizon.
    cfg = _g1_task(name, goal, history, mdp_type)
    cfg.mdp.terminations.update({
        "fall_height": HeightTermination(BodyHeight("robot", cfg.mdp.root_body), min_height=.2),
        "fall_tilt": TiltTermination("robot", cfg.mdp.root_body),
    })
    return cfg


def G1JumpTurn(*, history: int = 1) -> EnvironmentConfig:
    cfg = _g1_jump_turn('G1JumpTurn', ManeuverGoal(horizon=193, stable_steps=100, rotation_axis=(0., 0., 1.), rotation=pi), history)
    cfg.mdp.rotation_range = (pi / 2, pi)
    cfg.output_mdp_fields = ('maneuver_touchdown_rotation',)
    return cfg


def G1JumpTurnFull(*, history: int = 1) -> EnvironmentConfig:
    """Sample positive accumulated rotation through one complete revolution."""
    # At 50 Hz the last 100 steps require two seconds of stable recovery.
    goal = ManeuverGoal(horizon=193, stable_steps=100, rotation_axis=(0., 0., 1.),
                        rotation=pi, touchdown_heading=True)
    cfg = _g1_jump_turn('G1JumpTurnFull', goal, history)
    cfg.output_mdp_fields = ('maneuver_touchdown_rotation',)
    cfg.mdp.rotation_range = (0., 2 * pi)
    cfg.mdp.rewards['settle'] = _g1_settle_rewards(goal)
    return cfg


def _g1_settle_rewards(goal: ManeuverGoal) -> RewardGroup:
    # About one unit per step after touchdown, as much as survival pays.
    return RewardGroup({
        name: ManeuverSettle(goal, body='torso_link' if name == 'upright' else 'pelvis', component=name,
                             joints='.*_(shoulder|elbow|wrist)_.*' if name == 'arms' else '')
        for name in ('facing', 'upright', 'stay', 'arms')
    })


def G1JumpForward(*, history: int = 1) -> EnvironmentConfig:
    """Jump one metre ahead and stand there, facing forward, for two seconds."""
    goal = ManeuverGoal(horizon=193, stable_steps=100, rotation_axis=(0., 0., 1.), displacement=(1., 0.))
    cfg = _g1_jump_turn('G1JumpForward', goal, history)
    cfg.mdp.rewards['settle'] = _g1_settle_rewards(goal)
    return cfg


def G1JumpForwardRange(*, history: int = 1) -> EnvironmentConfig:
    """Jump 0.5 to 1.2 metres ahead and stand where it landed for two seconds."""
    goal = ManeuverGoal(horizon=193, stable_steps=100, rotation_axis=(0., 0., 1.), displacement=(1., 0.),
                        touchdown_position=True)
    cfg = _g1_jump_turn('G1JumpForwardRange', goal, history)
    cfg.mdp.displacement_x_range = (.5, 1.2)
    cfg.mdp.rewards['settle'] = _g1_settle_rewards(goal)
    return cfg


def G1Jump(*, history: int = 1) -> EnvironmentConfig:
    """Jump up to 1.2 m ahead while turning up to a full revolution, then stand for two seconds.

    The command is a landing displacement and an accumulated yaw, both relative
    to the start. ``task.mdp.displacement_y_range`` adds sideways jumps.
    """
    goal = ManeuverGoal(horizon=193, stable_steps=100, rotation_axis=(0., 0., 1.), rotation=pi,
                        touchdown_heading=True, touchdown_position=True)
    cfg = _g1_jump_turn('G1Jump', goal, history)
    cfg.output_mdp_fields = ('maneuver_touchdown_rotation',)
    cfg.mdp.rotation_range = (0., 2 * pi)
    cfg.mdp.displacement_x_range = (0., 1.2)
    cfg.mdp.rewards['settle'] = _g1_settle_rewards(goal)
    return cfg


def G1JumpStream(*, history: int = 1, jumps: int | None = None) -> EnvironmentConfig:
    """Draw a fresh lookahead at each touchdown, or use a fixed number of jumps."""
    goal = ManeuverGoal(horizon=193, stable_steps=100, rotation_axis=(0., 0., 1.), rotation=pi,
                        touchdown_heading=True, touchdown_position=True)
    cfg = _g1_jump_turn('G1JumpStream', goal, history, JumpStreamMDP)
    mdp = cfg.mdp
    mdp.jumps = jumps
    mdp.rotation_range = (0., 2 * pi)
    mdp.displacement_x_range = (0., 1.2)
    mdp.observations['command'] = ObservationGroup({'maneuver': StreamObservation(goal, body='pelvis')})
    mdp.rewards['task'] = RewardGroup({'success': StreamReward(goal, body='pelvis', weight=150.)})
    mdp.rewards['settle'] = _g1_settle_rewards(goal)
    mdp.metrics['success'] = StreamReward(goal, body='pelvis', weight=1.)
    mdp.terminations['horizon'] = JumpDeadline(goal.horizon)
    cfg.output_mdp_fields = ('jump_index', 'jump_step', 'jump_continue', 'maneuver_touchdown_rotation')
    return cfg


def G1JumpRhythm(*, history: int = 1, jumps: int = 3, slot_steps: int = 100) -> EnvironmentConfig:
    """Fixed-length intermediate jumps followed by one full recovery slot."""
    goal = ManeuverGoal(horizon=193, stable_steps=100, min_air_steps=10, min_height=.15,
                        rotation_axis=(0., 0., 1.), rotation=pi,
                        touchdown_heading=True, touchdown_position=True)
    cfg = _g1_jump_turn('G1JumpRhythm', goal, history, RhythmMDP)
    mdp = cfg.mdp
    mdp.jumps = jumps
    mdp.slot_steps = slot_steps
    mdp.rotation_range = (0., 2 * pi)
    mdp.displacement_x_range = (0., 1.2)
    command = StreamObservation(goal, body='pelvis', slot_steps=slot_steps)
    reward = StreamReward(goal, body='pelvis', weight=150., slot_steps=slot_steps)
    mdp.observations['command'] = ObservationGroup({'maneuver': command})
    mdp.rewards['task'] = RewardGroup({'success': reward})
    mdp.rewards['settle'] = _g1_settle_rewards(goal)
    mdp.metrics['success'] = replace(reward, weight=1.)
    mdp.terminations['horizon'] = RhythmDeadline(slot_steps, goal.horizon)
    cfg.output_mdp_fields = ('jump_index', 'jump_step', 'jump_continue', 'maneuver_touchdown_rotation')
    return cfg


# Centre of each foot's touchdowns across the G1Jump demonstrations, in the
# commanded landing frame: x along the final heading, y to the left.
_G1_LANDING_FEET = ((-.03, .13), (.05, -.13))


def _g1_two_foot(name: str, mdp_type, history: int, jumps: int | None, slot_steps: int,
                 observation=TwoFootObservation, takeoff_radius: float | None = None) -> EnvironmentConfig:
    # The demonstrations rise 10 to 26 cm, so a higher bar leaves few paid examples.
    goal = ManeuverGoal(horizon=193, stable_steps=100, min_air_steps=10, min_height=.10,
                        rotation_axis=(0., 0., 1.), rotation=pi,
                        touchdown_heading=True, touchdown_position=True, foot_gap_steps=2,
                        takeoff_radius=takeoff_radius)
    cfg = _g1_jump_turn(name, goal, history, mdp_type)
    mdp = cfg.mdp
    mdp.jumps = jumps
    mdp.slot_steps = slot_steps
    mdp.rotation_range = (0., 2 * pi)
    mdp.displacement_x_range = (0., 1.2)
    cfg.sensors['body_ground'] = ContactSensorConfig('robot', r'(?!(left|right)_ankle_roll_link$).*')
    mdp.terminations['body_contact'] = IllegalContact('body_ground')
    command = observation(goal, body='pelvis', slot_steps=slot_steps, foot_offsets=_G1_LANDING_FEET)
    reward = TwoFootStreamReward(goal, body='pelvis', weight=150., slot_steps=slot_steps,
                                 foot_offsets=_G1_LANDING_FEET)
    mdp.observations['command'] = ObservationGroup({'maneuver': command})
    mdp.rewards['task'] = RewardGroup({'success': reward})
    mdp.rewards['settle'] = _g1_settle_rewards(goal)
    mdp.metrics['success'] = replace(reward, weight=1.)
    mdp.terminations['horizon'] = RhythmDeadline(slot_steps, goal.horizon)
    cfg.output_mdp_fields = ('jump_index', 'jump_step', 'jump_continue', 'maneuver_touchdown_rotation')
    return cfg


def G1JumpRhythmTwoFoot(*, history: int = 1, jumps: int = 3, slot_steps: int = 100) -> EnvironmentConfig:
    """Fixed rhythm landing both feet together, each near its own target."""
    return _g1_two_foot('G1JumpRhythmTwoFoot', TwoFootRhythmMDP, history, jumps, slot_steps)


def G1JumpChain(*, history: int = 1, jumps: int | None = None, slot_steps: int = 100) -> EnvironmentConfig:
    """Two-foot rhythm paid at every touchdown by its accuracy, if the robot did not walk first.

    Each slot continues with ``task.mdp.continuation_probability``, unless ``jumps`` fixes the count.
    """
    cfg = _g1_two_foot('G1JumpChain', JumpChainMDP, history, jumps, slot_steps,
                       ChainObservation, takeoff_radius=.15)
    options = dict(goal=cfg.mdp.goal, body='pelvis', weight=150., slot_steps=slot_steps, foot_offsets=_G1_LANDING_FEET)
    cfg.mdp.rewards['task'] = RewardGroup({'touchdown': GradedTouchdownReward(**options),
                                           'recovery': GradedRecoveryReward(**options)})
    # The feet have their own targets, and no payment asks where the pelvis is.
    cfg.mdp.metrics['success'] = replace(cfg.mdp.metrics['success'], body_target=False)
    return cfg


def G1JumpTurn90(*, history: int = 1) -> EnvironmentConfig:
    return _g1_jump_turn('G1JumpTurn90', ManeuverGoal(horizon=193, stable_steps=100, rotation_axis=(0., 0., 1.), rotation=pi / 2), history)


def G1JumpTurn270(*, history: int = 1) -> EnvironmentConfig:
    return _g1_jump_turn('G1JumpTurn270', ManeuverGoal(horizon=193, stable_steps=100, rotation_axis=(0., 0., 1.), rotation=3 * pi / 2), history)


def _g1_flip(name: str, axis: tuple[float, float, float], history: int) -> EnvironmentConfig:
    # As for the jump turns: 93 steps for the flip and two seconds of recovery.
    goal = ManeuverGoal(horizon=193, stable_steps=100, rotation_axis=axis, rotation=2 * pi, heading_tolerance=.35)
    cfg = _g1_task(name, goal, history)
    # Flight only means unloaded feet. Ending on any other ground contact rules out
    # rolling through the rotation, and also ends falls. The body is upside down
    # midway, so the tilt limit of the jump turns does not apply.
    cfg.sensors['body_ground'] = ContactSensorConfig('robot', r'(?!(left|right)_ankle_roll_link$).*')
    cfg.mdp.terminations['body_contact'] = IllegalContact('body_ground')
    return cfg


def G1FrontFlip(*, history: int = 1) -> EnvironmentConfig:
    return _g1_flip('G1FrontFlip', (0., 1., 0.), history)


def G1RightFlip(*, history: int = 1) -> EnvironmentConfig:
    return _g1_flip('G1RightFlip', (1., 0., 0.), history)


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
for task in (AS2Maneuver, AS2ForwardJump, AS2Backflip, G1Maneuver, G1JumpTurn, G1JumpTurnFull, G1JumpTurn90, G1JumpTurn270,
             G1JumpForward, G1JumpForwardRange, G1Jump,
             G1FrontFlip, G1RightFlip):
    MANEUVER_TASKS[task.__name__] = task
    for suffix in ('Sparse', 'Shaped'):
        MANEUVER_TASKS[task.__name__ + suffix] = partial(_decomposed, task, suffix)

MANEUVER_TASKS['G1JumpStream'] = G1JumpStream
MANEUVER_TASKS['G1JumpRhythm'] = G1JumpRhythm
MANEUVER_TASKS['G1JumpRhythmTwoFoot'] = G1JumpRhythmTwoFoot
MANEUVER_TASKS['G1JumpChain'] = G1JumpChain
for name, factory in MANEUVER_TASKS.items():
    cs.store(name, factory, group='task', factory=True)
