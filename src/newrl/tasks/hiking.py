"""Narrow-trail tracking task."""

from newrl.assets.robots import newton_anymal_c
from newrl.collision import NewrlCollisionConfig
from newrl.configs import EnvironmentConfig
from newrl.mdp.actions import JointPosition
from newrl.mdp.base import ObservationGroup, RewardGroup
from newrl.mdp.episode_ends import TiltTermination, Timeout
from newrl.mdp.hiking import HikingFailure, HikingFinish, HikingGoal, HikingMDP, HikingProgress
from newrl.mdp.observations import BodyHeight, BodyLinearVelocity, HeightMapObservation
from newrl.mdp.rewards import ActionRate, UndesiredContact
from newrl.sensors import ContactSensorConfig, HeightMapConfig
from newrl.solver_adapters import MujocoSimConfig
from newrl.terrains import HikingTrackTerrainConfig
from newrl.utils.config import cs
from .common import proprioception


def AnymalHikingTrack(*, history: int = 1) -> EnvironmentConfig:
    """Follow a narrow trail with a forward terrain scan and a lookahead goal."""
    mdp = HikingMDP(
        observations={
            "proprio": proprioception("base", history, position_noise=0.05, velocity_noise=0.2),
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
