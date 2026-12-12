"""Narrow-trail tracking task."""

from newrl.assets.robots import newton_anymal_c
from newrl.collision import NewrlCollisionConfig
from newrl.core.configs import EnvironmentConfig
from newrl.core.mdp import History, ObservationGroup, RewardGroup
from newrl.mdp.actions import JointPosition
from newrl.mdp.episode_ends import TiltTermination, Timeout
from newrl.mdp.observations import (
    BodyAngularVelocity,
    BodyHeight,
    BodyLinearVelocity,
    HeightMapObservation,
    ProjectedGravity,
    previous_action,
)
from newrl.mdp.observations import JointPosition as JointPositionObservation
from newrl.mdp.observations import JointVelocity as JointVelocityObservation
from newrl.mdp.rewards import ActionRate, UndesiredContact
from newrl.sensors import ContactSensorConfig, HeightMapConfig
from newrl.solver_adapters import MujocoSimConfig
from newrl.tasks.hiking.mdp import (
    HikingFailure,
    HikingFinish,
    HikingGoal,
    HikingMDP,
    HikingProgress,
)
from newrl.terrains import HikingTrackTerrainConfig
from newrl.utils.config import cs


def AnymalHikingTrack(*, history: int = 1) -> EnvironmentConfig:
    """Follow a narrow trail with a forward terrain scan and a lookahead goal."""
    if type(history) is not int or history < 1:
        raise ValueError("Task history must be a positive integer")
    position = JointPositionObservation("robot", noise_std=0.05)
    velocity = JointVelocityObservation("robot", noise_std=0.2)
    if history > 1:
        position = History(position, steps=history)
        velocity = History(velocity, steps=history)
    mdp = HikingMDP(
        observations={
            "proprio": ObservationGroup({
                "joint_pos": position,
                "joint_vel": velocity,
                "projected_gravity": ProjectedGravity("robot", "base"),
                "previous_action": previous_action,
                "root_ang_vel_b": BodyAngularVelocity("robot", "base", frame="body"),
            }),
            "privileged": ObservationGroup({
                "root_lin_vel_b": BodyLinearVelocity("robot", "base", frame="body"),
                "root_height": BodyHeight("robot", "base"),
            }),
        },
        truncations={"timeout": Timeout(2000)},
    )
    mdp.actions = {"position": JointPosition(scale=0.5)}
    mdp.observations["command"] = ObservationGroup({"goal": HikingGoal()})
    # Spatial [C, H, W] scan for CNN encoders (see PPO's extero keys).
    mdp.observations["extero"] = ObservationGroup({"height_map": HeightMapObservation("trail_scan")})
    mdp.rewards = {"tracking": RewardGroup({
        "progress": HikingProgress(weight=5.0),
        "action_rate": ActionRate(weight=0.01),
        "undesired_contact": UndesiredContact("calves_ground", weight=1.0),
    })}
    mdp.terminations = {
        "fall_or_off_trail": HikingFailure(),
        "tilt": TiltTermination("robot", "base"),
        "finish": HikingFinish(),
    }
    return EnvironmentConfig(
        reset_graph=True,
        name="AnymalHikingTrack", num_envs=4096, robots={"robot": newton_anymal_c}, mdp=mdp,
        terrain=HikingTrackTerrainConfig(),
        # The custom terrain-mesh collider: 25% faster steps than Newton's on the trail.
        solver=MujocoSimConfig(), collision=NewrlCollisionConfig(),
        sensors={
            "trail_scan": HeightMapConfig(
                body="base", rows=15, cols=17, spacing=0.12, forward_offset=0.6,
                ray_start_height=1.2, ray_length=4.0,
            ),
            "trail_clearance": HeightMapConfig(body="base", rows=1, cols=1, forward_offset=0.0),
            "calves_ground": ContactSensorConfig("robot", r"(LF|LH|RF|RH)_SHANK"),
        },
    )


cs.store("AnymalHikingTrack", AnymalHikingTrack, group="task", factory=True)
