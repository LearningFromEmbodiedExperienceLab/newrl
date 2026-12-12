"""Downstream navigation presets for a frozen locomotion controller."""

from dataclasses import replace
from math import pi

from newrl.assets.objects import BoxConfig, ChairConfig
from newrl.assets.robots import (
    DoorAsset,
    assetx_spot_arm,
    assetx_spot_arm_collision,
    assetx_spot_arm_manipulation,
    door,
)
from newrl.collision import MujocoCollisionConfig, NewrlCollisionConfig
from newrl.core.configs import EnvironmentConfig
from newrl.core.mdp import History, ObservationGroup, RewardGroup
from newrl.core.objects import ObjectVariants
from newrl.core.robots import RobotConfig
from newrl.mdp.actions import CommandedJointPosition
from newrl.mdp.actions import JointPosition as PositionAction
from newrl.mdp.episode_ends import IllegalContact, TiltTermination, Timeout
from newrl.mdp.observations import (
    BodyAngularVelocity,
    BodyHeight,
    BodyLinearVelocity,
    JointPosition,
    JointVelocity,
    PerspectiveHeightMapObservation,
    ProjectedGravity,
    previous_action,
)
from newrl.mdp.observations import (
    JointPosition as PositionObservation,
)
from newrl.sensors import ContactSensorConfig, PerspectiveHeightMapConfig
from newrl.tasks.locomotion.arm import ArmCommandObservation, BodyCommandObservation
from newrl.tasks.locomotion.terms import velocity_command
from newrl.tasks.manipulation.drive import (
    DriveToTargetMDP,
    TargetDistance,
    TargetOffset,
)
from newrl.tasks.manipulation.external_command import ExternalCommandMDP
from newrl.tasks.manipulation.office import (
    Arrival,
    GoalDistance,
    NavigationTargets,
    OfficeNavigationMDP,
    Progress,
)
from newrl.tasks.manipulation.push import (
    BoxGoalDistance,
    BoxOffset,
    BoxPushMDP,
    BoxSpeed,
    GoalOffset,
    PushPointDistance,
)
from newrl.tasks.manipulation.upright import BodyObjectDistance, ObjectUprightness
from newrl.terrains import OfficeTerrainConfig, PlaneTerrainConfig
from newrl.utils.config import cs

from .cameras import mount_cameras


def _spot_arm(
    name: str, history: int, robot, mdp_type: type[ExternalCommandMDP], **fields,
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
        name=name, num_envs=4096, robots={"robot": robot},
        collision=MujocoCollisionConfig(),
        sensors={
            "feet_ground": ContactSensorConfig(
                "robot", ".*_foot", track_air_time=True, track_first_contact=True, track_contact_pose=True,
            ),
            "calves_ground": ContactSensorConfig("robot", r"(fl|fr|hl|hr)_lleg"),
            "illegal_ground": ContactSensorConfig("robot", ("base_link", r"(fl|fr|hl|hr)_uleg")),
        },
        mdp=mdp_type(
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
            **fields,
        ),
    )
    return task


def SpotArmOffice(
    *, history: int = 4, episode_steps: int = 1000, cameras: tuple[str, ...] = (),
) -> EnvironmentConfig:
    """Navigate successive goals across the two-storey office."""
    task = _spot_arm("SpotArmOffice", history, assetx_spot_arm_collision, OfficeNavigationMDP,
                     root_xy_noise=0.0)
    task.terrain = OfficeTerrainConfig()
    task.sensors["terrain_scan"] = PerspectiveHeightMapConfig()
    task.mdp.observations["extero"] = ObservationGroup({
        "terrain_scan": PerspectiveHeightMapObservation("terrain_scan"),
    })
    task.collision = NewrlCollisionConfig()
    task.mdp.observations["task"] = ObservationGroup({"targets": NavigationTargets()})
    task.mdp.observations["privileged"] = ObservationGroup({
        **dict(task.mdp.observations["privileged"].terms), "goal_distance": GoalDistance(),
    })
    task.mdp.rewards["navigation"] = RewardGroup({
        "progress": Progress(), "arrival": Arrival(),
    })
    task.mdp.truncations["timeout"] = Timeout(episode_steps)
    mount_cameras(task, cameras)
    return task


def SpotArmDrive(
    *, history: int = 4, episode_steps: int = 500, cameras: tuple[str, ...] = (),
) -> EnvironmentConfig:
    """Steer Spot with arm to a ground target, with the leg policy frozen.

    The controller trained on ``SpotArmLoco`` receives exactly
    the observations it trained on. The velocity command is this task's control
    input: an outer loop writes ``mdp_state["velocity_command"]``, and nothing
    in the task resamples it. The goal reward is the distance left to the
    target, which doubles as a planner's per-step cost.
    """
    task = _spot_arm(
        "SpotArmDrive", history, assetx_spot_arm, DriveToTargetMDP,
    )
    mdp = task.mdp
    mdp.observations["task"] = ObservationGroup({
        "target_offset": TargetOffset(root_body="base_link"),
    })
    mdp.rewards["goal"] = RewardGroup({
        "target_distance": TargetDistance(root_body="base_link", weight=1.0),
    })
    mdp.truncations["timeout"] = Timeout(episode_steps)
    mount_cameras(task, cameras)
    return task


def SpotArmPush(
    *, history: int = 4, episode_steps: int = 600, cameras: tuple[str, ...] = (),
) -> EnvironmentConfig:
    """Push a box to a ground goal with Spot, with the leg policy frozen.

    The box is passive, so pushing is the only way to move it. The outer loop
    drives the base velocity and arm commands; the arm starts reaching forward
    with the gripper at mid-box height. The goal reward is the distance the box
    still has to travel, and a smaller term pulls the gripper to the face of
    the box opposite the goal; both double as a planner's per-step cost.
    """
    task = _spot_arm(
        "SpotArmPush", history, assetx_spot_arm_collision, BoxPushMDP,
        # Shoulder and elbow lowered from the trained default, which holds the
        # gripper at the box's top edge, to put it about 0.95 m ahead of the
        # base at mid-box height; inside the arm ranges the controller saw.
        arm_pose=(0.0, -0.3, 1.2, 0.0, -0.9, 0.0, 0.0),
    )
    # The locomotion asset drops arm collision, so the gripper would pass
    # through the box. Same bodies, joints and actuators otherwise, so the
    # controller's observation and action layout are unchanged.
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
    mount_cameras(task, cameras)
    return task




CHAIR = ChairConfig(seat_height=0.80, width=0.60, depth=0.56, back_height=0.12,
                    mass=5.0, friction=0.2, contact_priority=1)
"""The chair SpotArmChairDrag drags: tall, so a level gripper reaches the seat
edges and the rail at heights where the controller holds the arm steadily, and
sliding on low friction, so the gripper's pinch can drag it. Its stance is wide
for its height, because a grip on one leg pulls well above the floor and a
narrower chair tips over its feet instead of sliding. Scripts read its geometry
to place grasps; the task spawns :data:`CHAIR_MASSES` variants of it."""
CHAIR_MASSES = (3.5, 4.25, 5.0, 5.75, 6.5)
"""Chair masses drawn per world. Uniform density, so each sets the chair's
whole inertia."""


def SpotArmChairDrag(
    *, history: int = 4, episode_steps: int = 1000, cameras: tuple[str, ...] = (),
) -> EnvironmentConfig:
    """Grip a chair with Spot's arm and move it to a ground goal.

    The chair stands 1.8 m ahead of the robot at any heading, and the goal is
    2-3.5 m from it in any direction, so reaching it means pulling, pushing or
    carrying the chair sideways. The seat edges and the backrest rail are flat
    plates a parallel gripper can pinch, and the legs are posts it can pinch
    across a diagonal. Each world draws one of :data:`CHAIR_MASSES`, so a
    policy meets a range of inertias. The leg policy is frozen; an outer
    loop such as a scripted state machine or a planner drives the base and
    arm commands. The goal, proximity and upright terms double as a planner's
    per-step cost.
    """
    task = _spot_arm(
        "SpotArmChairDrag", history, assetx_spot_arm_manipulation, BoxPushMDP,
        object_entity="chair",
        spawn_offset=(1.8, 0.0, 0.0),
        spawn_yaw=(-pi, pi),
        goal_range=(2.0, 3.5),
        goal_bearing=(-pi, pi),
    )
    chair = CHAIR
    task.objects["chair"] = ObjectVariants(
        tuple(replace(chair, mass=mass) for mass in CHAIR_MASSES)
    )
    mdp = task.mdp
    mdp.observations["task"] = ObservationGroup({
        "chair_offset": BoxOffset(root_body="base_link", object_entity="chair"),
        "goal_offset": GoalOffset(root_body="base_link", object_entity="chair"),
    })
    mdp.rewards["goal"] = RewardGroup({
        "chair_goal_distance": BoxGoalDistance(root_body="base_link", object_entity="chair", weight=2.0),
        "gripper_proximity": BodyObjectDistance(
            object_entity="chair", body="arm_link_fngr", point=(0.0, 0.0, chair.seat_height),
            weight=0.5,
        ),
        "upright": ObjectUprightness(object_entity="chair", axis=(0.0, 0.0, 1.0), upright="vertical"),
        "chair_speed": BoxSpeed(object_entity="chair", weight=1.0, cap=1.0),
    })
    mdp.truncations["timeout"] = Timeout(episode_steps)
    mount_cameras(task, cameras)
    return task

DOOR = DoorAsset(width=1.1)
"""The door SpotArmDoor builds. Scripts read its geometry to place a grasp on
the lever, to find the hinge its panel swings about, and to size the gap a
swung-open panel leaves. The opening is wider than the default because the
panel's hinge edge presses into its own jamb past about 70 degrees and springs
back from anything further: a pulled door stays standing in part of its own
doorway, so the opening has to be wide enough that what is left takes Spot."""
DOOR_POSITION = (0.0, 2.5, 0.0)
"""Where the door stands in each world, 2.5 m along +Y. Its panel swings toward
+Y, so a robot short of it pushes it open and one beyond it pulls."""
DOOR_SPAWNS = tuple(
    (lateral, DOOR_POSITION[1] - side * distance, 0.0)
    for side in (1.0, -1.0)
    for distance in (1.6, 2.2)
    for lateral in (-0.6, 0.0, 0.6)
)
"""Ground anchors a reset draws the robot's spawn from, six on each side of the
door, so half the worlds have to push the panel open and half have to pull it
toward themselves and walk around it. Every anchor stands off to one side of
the doorway, and the robot faces +X at all of them, so no world starts square
on to the door."""


def door_ahead() -> RobotConfig:
    """The procedural latched door at :data:`DOOR_POSITION`."""
    return door(DOOR, position=DOOR_POSITION)


def SpotArmDoor(
    *, history: int = 4, episode_steps: int = 2000, cameras: tuple[str, ...] = (),
) -> EnvironmentConfig:
    """Open a latched door and walk through it, with the leg policy frozen.

    The door (:func:`newrl.assets.robots.door`) stands shut and latched; the
    latch releases once the lever is pressed down past its release angle. The
    panel swings one way only, so :data:`DOOR_SPAWNS` decides each world's
    job: it draws the spawn from anchors on both sides of the door, half of
    them on the side the panel swings toward, where the door has to be pulled
    open and walked around rather than pushed through. Spawns sit off to one
    side at a spread of distances and headings, so approaching is part of the
    task. The outer loop, such as a scripted state machine, drives the base
    and arm commands. The task observes the hinge and lever angles; it scores
    nothing, so a learner or planner adds its own rewards.
    """
    task = _spot_arm("SpotArmDoor", history, assetx_spot_arm_manipulation, ExternalCommandMDP)
    task.robots = {**task.robots, "door": door_ahead}
    task.terrain = PlaneTerrainConfig(spawn_locations=DOOR_SPAWNS)
    task.mdp.root_xy_noise = 0.25
    task.mdp.root_yaw_noise = pi / 2
    task.mdp.observations["task"] = ObservationGroup({
        "door_joints": JointPosition(entity="door", joint_names=("hinge", "handle")),
    })
    task.mdp.truncations["timeout"] = Timeout(episode_steps)
    mount_cameras(task, cameras)
    return task


for factory in (SpotArmOffice, SpotArmDrive, SpotArmPush, SpotArmChairDrag, SpotArmDoor):
    cs.store(factory.__name__, factory, group="task", factory=True)
