"""SUMO's upright tasks for Spot with arm, with the leg policy frozen."""

from newrl.assets.objects import TireConfig, TrafficConeConfig
from newrl.assets.robots import assetx_spot_arm_collision
from newrl.collision import MujocoCollisionConfig
from newrl.core.configs import EnvironmentConfig
from newrl.core.mdp import History, ObservationGroup, RewardGroup
from newrl.mdp.actions import CommandedJointPosition
from newrl.mdp.actions import JointPosition as PositionAction
from newrl.mdp.episode_ends import IllegalContact, TiltTermination, Timeout
from newrl.mdp.observations import (
    BodyAngularVelocity,
    BodyHeight,
    BodyLinearVelocity,
    JointVelocity,
    ProjectedGravity,
    previous_action,
)
from newrl.mdp.observations import (
    JointPosition as PositionObservation,
)
from newrl.sensors import ContactSensorConfig
from newrl.tasks.locomotion.arm import ArmCommandObservation, BodyCommandObservation
from newrl.tasks.locomotion.terms import velocity_command
from newrl.tasks.manipulation.upright import (
    BodyObjectDistance,
    ObjectState,
    ObjectUprightness,
    UprightMDP,
)
from newrl.utils.config import cs

from .cameras import mount_cameras

# SUMO weighs uprightness at 100 and gripper proximity at 0.5 per metre. These
# keep that ratio with the proximity term capped at 3 m.
_UPRIGHT_WEIGHT = 1.0
_PROXIMITY_WEIGHT = 3.0 * 0.5 / 100.0


def _upright_task(
    name: str,
    obj,
    *,
    history: int,
    episode_steps: int,
    center: tuple[float, float],
    distance: tuple[float, float],
    axis: tuple[float, float, float],
    upright: str,
    grip_point: tuple[float, float, float],
    tolerance: float,
    proximity_weight: float = _PROXIMITY_WEIGHT,
    cameras: tuple[str, ...] = (),
) -> EnvironmentConfig:
    if type(history) is not int or history < 1:
        raise ValueError("Task history must be a positive integer")
    position = PositionObservation("robot", noise_std=0.05)
    velocity = JointVelocity("robot", noise_std=0.2)
    if history > 1:
        position = History(position, steps=history)
        velocity = History(velocity, steps=history)
    task = EnvironmentConfig(
        reset_graph=True,
        name=name, num_envs=4096, robots={"robot": assetx_spot_arm_collision},
        collision=MujocoCollisionConfig(),
        sensors={
            "feet_ground": ContactSensorConfig(
                "robot", ".*_foot", track_air_time=True, track_first_contact=True, track_contact_pose=True,
            ),
            "calves_ground": ContactSensorConfig("robot", r"(fl|fr|hl|hr)_lleg"),
            "illegal_ground": ContactSensorConfig("robot", ("base_link", r"(fl|fr|hl|hr)_uleg")),
        },
        mdp=UprightMDP(
            root_body="base_link", arm_joints="arm_.*", heading_probability=0.0,
            vx=(0.0, 0.0), vy=(0.0, 0.0), yaw_rate=(0.0, 0.0),
            actions={
                "legs": PositionAction(joint_names=r"(fl|fr|hl|hr)_(hx|hy|kn)", scale=0.5),
                "arm": CommandedJointPosition(joint_names="arm_.*", command="arm_command"),
            },
            observations={
                "proprio": ObservationGroup({
                    "joint_pos": position,
                    "joint_vel": velocity,
                    "projected_gravity": ProjectedGravity("robot", "base_link"),
                    "previous_action": previous_action,
                    "root_ang_vel_b": BodyAngularVelocity("robot", "base_link", frame="body"),
                }),
                "privileged": ObservationGroup({
                    "root_lin_vel_b": BodyLinearVelocity("robot", "base_link", frame="body"),
                    "root_height": BodyHeight("robot", "base_link"),
                    "feet_lin_vel_yaw": BodyLinearVelocity("robot", ".*_foot", frame="yaw"),
                }),
                "command": ObservationGroup({
                    "velocity_command": velocity_command,
                    "body_command": BodyCommandObservation(),
                    "arm_command": ArmCommandObservation(arm_joints="arm_.*"),
                }),
            },
            terminations={
                "tilt": TiltTermination("robot", "base_link"),
                "illegal_contact": IllegalContact("illegal_ground"),
            },
            object_entity="object", object_center=center, object_distance=distance,
            upright_axis=axis, upright=upright, tolerance=tolerance,
        ),
    )
    task.objects = {**task.objects, "object": obj}
    mdp = task.mdp
    mdp.observations["task"] = ObservationGroup({
        "object": ObjectState(body="base_link"),
    })
    mdp.rewards["goal"] = RewardGroup({
        "uprightness": ObjectUprightness(axis=axis, upright=upright, weight=_UPRIGHT_WEIGHT),
        "gripper_proximity": BodyObjectDistance(point=grip_point, weight=proximity_weight),
    })
    mdp.truncations["timeout"] = Timeout(episode_steps)
    mount_cameras(task, cameras)
    return task


def SpotArmConeUpright(
    *, history: int = 4, episode_steps: int = 750, cameras: tuple[str, ...] = (),
) -> EnvironmentConfig:
    """Stand a toppled traffic cone back up; SUMO's ``spot_cone_upright``.

    The cone lies 0.2-0.5 m from a point 1.5 m ahead of the robot. Proximity
    is measured to its center of mass, 0.24 m up its axis, as in SUMO. SUMO
    spawns any attitude more than 0.1 from upright, but a cone spawned just
    past that lands on its base and stands; this one spawns tilted at least
    60 degrees so it settles on its side.
    """
    return _upright_task(
        "SpotArmConeUpright", TrafficConeConfig(),
        history=history, episode_steps=episode_steps,
        center=(1.5, 0.0), distance=(0.2, 0.5),
        axis=(0.0, 0.0, 1.0), upright="vertical", grip_point=(0.0, 0.0, 0.24),
        tolerance=0.5, cameras=cameras,
    )


def SpotArmTireUpright(
    *, history: int = 4, episode_steps: int = 750, cameras: tuple[str, ...] = (),
) -> EnvironmentConfig:
    """Stand a 15.3 kg tire on its tread; SUMO's ``spot_tire_upright``.

    The tire lies 1-2 m from the robot in any direction. Upright means its
    axle is level. SUMO rejects spawn attitudes within 0.1 of upright, but a
    tire dropped at a moderate tilt rolls onto its wide tread and stands, so
    most resets would start solved; this one spawns at least 45 degrees
    from upright so the tire settles flat.

    Lifting a flat tire takes the gripper in its hole first. At SUMO's
    proximity weight, 0.005 per metre here, a planner that sees two seconds
    ahead never goes there; 0.2 per metre does.
    """
    return _upright_task(
        "SpotArmTireUpright", TireConfig(),
        history=history, episode_steps=episode_steps,
        center=(0.0, 0.0), distance=(1.0, 2.0),
        axis=(0.0, 1.0, 0.0), upright="level", grip_point=(0.0, 0.0, 0.0),
        tolerance=0.7, proximity_weight=0.6, cameras=cameras,
    )


for factory in (SpotArmConeUpright, SpotArmTireUpright):
    cs.store(factory.__name__, factory, group="task", factory=True)
