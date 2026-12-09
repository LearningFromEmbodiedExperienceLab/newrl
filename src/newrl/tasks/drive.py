"""Downstream navigation presets for a frozen locomotion controller."""

from newrl.assets.objects import BoxConfig
from newrl.assets.robots import assetx_spot_arm_collision
from newrl.configs import EnvironmentConfig
from newrl.mdp.base import ObservationGroup, RewardGroup
from newrl.mdp.drive import DriveToTargetMDP, TargetDistance, TargetOffset
from newrl.mdp.episode_ends import Timeout
from newrl.mdp.external_command import external_command_task
from newrl.mdp.push import (
    BoxGoalDistance, BoxOffset, BoxPushMDP, BoxSpeed, GoalOffset, PushPointDistance,
)
from newrl.utils.config import cs
from .locomotion import SpotArmLoco


def SpotArmDrive(*, history: int = 4, episode_steps: int = 500) -> EnvironmentConfig:
    """Steer Spot with arm to a ground target, with the leg policy frozen.

    Built from ``SpotArmLoco`` so the controller trained there receives exactly
    the observations it trained on. The velocity command is this task's control
    input: an outer loop writes ``mdp_state["velocity_command"]``, and nothing
    in the task resamples it. The goal reward is the distance left to the
    target, which doubles as a planner's per-step cost.
    """
    task = external_command_task(
        SpotArmLoco(history=history),
        mdp_type=DriveToTargetMDP,
        arm_joints="arm_.*",
    )
    task.name = "SpotArmDrive"
    mdp = task.mdp
    mdp.observations["task"] = ObservationGroup({
        "target_offset": TargetOffset(root_body="base_link"),
    })
    mdp.rewards["goal"] = RewardGroup({
        "target_distance": TargetDistance(root_body="base_link", weight=1.0),
    })
    mdp.truncations["timeout"] = Timeout(episode_steps)
    return task


def SpotArmPush(*, history: int = 4, episode_steps: int = 600) -> EnvironmentConfig:
    """Push a box to a ground goal with Spot, with the leg policy frozen.

    The box is passive, so pushing is the only way to move it. The outer loop
    drives the base velocity and arm commands; the arm starts reaching forward
    with the gripper at mid-box height. The goal reward is the distance the box
    still has to travel, and a smaller term pulls the gripper to the face of
    the box opposite the goal; both double as a planner's per-step cost.
    """
    task = external_command_task(
        SpotArmLoco(history=history),
        mdp_type=BoxPushMDP,
        arm_joints="arm_.*",
        # Shoulder and elbow lowered from the trained default, which holds the
        # gripper at the box's top edge, to put it about 0.95 m ahead of the
        # base at mid-box height; inside the arm ranges the controller saw.
        arm_pose=(0.0, -0.3, 1.2, 0.0, -0.9, 0.0, 0.0),
    )
    task.name = "SpotArmPush"
    # The locomotion asset drops arm collision, so the gripper would pass
    # through the box. Same bodies, joints and actuators otherwise, so the
    # controller's observation and action layout are unchanged.
    task.robots = {**task.robots, "robot": assetx_spot_arm_collision}
    # SUMO's box: a 0.508 m cube of 1.5 kg (11.4 kg/m^3), with its 0.7 ground
    # friction, so about 10 N gets it sliding. Its top sits near the base, in
    # reach of a gripper held forward at mid-height.
    half = 0.254
    task.objects["box"] = BoxConfig(
        half_extents=(half, half, half), density=1.5 / (2 * half) ** 3, friction=0.7,
    )
    mdp = task.mdp
    mdp.observations["task"] = ObservationGroup({
        "box_offset": BoxOffset(root_body="base_link"),
        "goal_offset": GoalOffset(root_body="base_link"),
    })
    mdp.rewards["goal"] = RewardGroup({
        "box_goal_distance": BoxGoalDistance(root_body="base_link", weight=2.0),
        "push_point": PushPointDistance(root_body="arm_link_fngr", weight=0.5),
        # 0.5 per (m/s)^2 against the goal's 0.5 per m: SUMO's balance of
        # 20 against 60, rescaled to this goal's slope and rounded up.
        "box_speed": BoxSpeed(weight=2.0, cap=2.0),
    })
    mdp.truncations["timeout"] = Timeout(episode_steps)
    return task


for factory in (SpotArmDrive, SpotArmPush):
    cs.store(factory.__name__, factory, group="task", factory=True)
