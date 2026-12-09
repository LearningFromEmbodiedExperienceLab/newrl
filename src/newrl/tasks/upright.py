"""SUMO's upright tasks for Spot with arm, with the leg policy frozen."""

from dataclasses import replace

from newrl.assets.objects import TireConfig, TrafficConeConfig
from newrl.assets.robots import assetx_spot_arm_collision
from newrl.configs import EnvironmentConfig
from newrl.mdp.base import ObservationGroup, RewardGroup
from newrl.mdp.episode_ends import Timeout
from newrl.mdp.external_command import external_command_task
from newrl.mdp.upright import BodyObjectDistance, ObjectState, ObjectUprightness, UprightMDP
from newrl.utils.config import cs
from .locomotion import SpotArmLoco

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
) -> EnvironmentConfig:
    task = external_command_task(
        SpotArmLoco(history=history),
        mdp_type=UprightMDP,
        arm_joints="arm_.*",
        object_entity="object",
        object_center=center,
        object_distance=distance,
        upright_axis=axis,
        upright=upright,
        tolerance=tolerance,
    )
    task.name = name
    # The locomotion asset drops arm collision; manipulation needs it.
    task.robots = {**task.robots, "robot": assetx_spot_arm_collision}
    task.objects = {**task.objects, "object": obj}
    # A tire lying flat touches the ground with most of its tread segments:
    # about 70 contacts and 240 constraint rows per world, over MuJoCo's
    # locomotion defaults of 80 and 100. Twice the measured peak leaves room
    # for the arm and legs pressing on it.
    task.solver = replace(task.solver, nconmax=160, njmax=480)
    mdp = task.mdp
    mdp.observations["task"] = ObservationGroup({
        "object": ObjectState(body="base_link"),
    })
    mdp.rewards["goal"] = RewardGroup({
        "uprightness": ObjectUprightness(axis=axis, upright=upright, weight=_UPRIGHT_WEIGHT),
        "gripper_proximity": BodyObjectDistance(point=grip_point, weight=proximity_weight),
    })
    mdp.truncations["timeout"] = Timeout(episode_steps)
    return task


def SpotArmConeUpright(*, history: int = 4, episode_steps: int = 750) -> EnvironmentConfig:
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
        tolerance=0.5,
    )


def SpotArmTireUpright(*, history: int = 4, episode_steps: int = 750) -> EnvironmentConfig:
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
        tolerance=0.7, proximity_weight=0.6,
    )


for factory in (SpotArmConeUpright, SpotArmTireUpright):
    cs.store(factory.__name__, factory, group="task", factory=True)
