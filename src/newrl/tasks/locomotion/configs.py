"""Locomotion presets for legged and wheeled robots."""

from collections.abc import Callable
from dataclasses import asdict, replace
from math import pi

from newrl.assets.robots import (
    assetx_a2,
    assetx_as2,
    assetx_as2w,
    assetx_as2w_sphere,
    assetx_g1,
    assetx_m20s,
    assetx_spot,
    assetx_spot_arm,
    newton_anymal_c,
)
from newrl.assets.robots.g1 import g1_action_clamps, g1_action_scales
from newrl.collision import (
    BoxBVHCollisionConfig, MujocoCollisionConfig, NewrlCollisionConfig, TerrainGridCollisionConfig,
)
from newrl.core.configs import EnvironmentConfig
from newrl.core.mdp import (
    ActionConfig,
    History,
    ObservationGroup,
    RewardGroup,
    RewardTerm,
)
from newrl.core.robots import RobotConfig
from newrl.mdp.actions import CommandedJointPosition, JointPosition, JointVelocity
from newrl.mdp.episode_ends import (
    HeightTermination,
    IllegalContact,
    TiltTermination,
    Timeout,
)
from newrl.mdp.metrics import BodyContactCount
from newrl.mdp.observations import (
    BodyAngularVelocity,
    BodyHeight,
    BodyLinearVelocity,
    BodyPosition,
    ContactObservation,
    DepthCameraObservation,
    HeightMapObservation,
    PerspectiveHeightMapObservation,
    ProjectedGravity,
    previous_action,
)
from newrl.mdp.observations import JointPosition as JointPositionObservation
from newrl.mdp.observations import JointVelocity as JointVelocityObservation
from newrl.mdp.perturbations import RandomForcePulse
from newrl.mdp.rewards import (
    ActionRate,
    BodyAngularVelocity2,
    BodyLinearVelocity2,
    BodyUpright,
    FeetAirTimeOnContact,
    FeetDutyCycle,
    FeetTimingVariance,
    FootClearance,
    FootSlip,
    JointAcc2,
    JointDeviation2,
    JointEnergy1,
    JointLimit,
    JointVel2,
    SoftLandingForce,
    SoftLandingSpeed,
    StanceFootTilt,
    Survival,
    UndesiredContact,
)
from newrl.randomization import (
    BodyMassScale,
    DomainRandomizationConfig,
    JointGainScale,
    ShapeFriction,
)
from newrl.sensors import (
    CameraConfig,
    ContactSensorConfig,
    HeightMapConfig,
    OptixCameraConfig,
    PerspectiveHeightMapConfig,
    SpatialRTCameraConfig,
)
from newrl.solver_adapters import MujocoSimConfig, steel_light
from newrl.tasks.cameras import mount_cameras
from newrl.tasks.locomotion.arm import (
    ArmCommandObservation,
    ArmLocomotionMDP,
    BodyCommandObservation,
    TrackBodyHeight,
    TrackBodyPitch,
)
from newrl.tasks.locomotion.gaits import GaitClock, GaitMDP, GaitTracking
from newrl.tasks.locomotion.mdp import LocomotionMDP, VelocityMDP
from newrl.tasks.locomotion.office import (
    Arrival,
    GoalDistance,
    NavigationTargets,
    OfficeNavigationMDP,
    Progress,
    ScanHeading,
)
from newrl.tasks.locomotion.office_graph import office_probes
from newrl.tasks.locomotion.indoor import IndoorNavigation, Travel, Arrival as IndoorArrival
from newrl.tasks.locomotion.parkour import (
    CourseCommand,
    CourseFailure,
    CourseFinish,
    CourseLevel,
    CourseTracking,
    DirectionParkourMDP,
    DirectionTracking,
    ParkourMDP,
    PerceptiveParkourMDP,
    PrecisionTouchdown,
    StanceWidth,
)
from newrl.tasks.locomotion.terms import (
    TrackVelocity,
    velocity_command,
    twist_tracking,
)
from newrl.terrains import IndoorTerrainConfig, OfficeTerrainConfig, PlaneTerrainConfig
from newrl.terrains.parkour import ParkourTerrainConfig
from newrl.terrains.parkour_routes import ParkourRoutesConfig
from newrl.terrains.presets import rough_hard
from newrl.utils.config import cs


def _locomotion_task(
    name: str, robot: Callable[[], RobotConfig], *, actions: dict[str, ActionConfig],
    base: str, feet: str, calves: str | None, history: int,
    contact_observation: bool, foot_slip_weight: float | None,
    rough: bool = False, light_steel: bool = False,
    mdp_type: type[LocomotionMDP] = VelocityMDP,
) -> EnvironmentConfig:
    if type(history) is not int or history < 1:
        raise ValueError("Task history must be a positive integer")
    position = JointPositionObservation("robot", noise_std=0.05)
    velocity = JointVelocityObservation("robot", noise_std=0.2)
    if history > 1:
        position = History(position, steps=history)
        velocity = History(velocity, steps=history)
    privileged = {
        "root_lin_vel_b": BodyLinearVelocity("robot", base, frame="body"),
        "root_height": BodyHeight("robot", base),
        "feet_lin_vel_yaw": BodyLinearVelocity("robot", feet, frame="yaw"),
    }
    if contact_observation:
        privileged["feet_loaded"] = ContactObservation("feet_ground")
    regularization = {
        "root_angvel_xy": BodyAngularVelocity2("robot", base, axis=(1.0, 1.0, 0.0), frame="body", weight=0.02),
        "root_linvel_z": BodyLinearVelocity2("robot", base, axis=(0.0, 0.0, 1.0), frame="body", weight=2.0),
        "action_rate": ActionRate(weight=0.01),
        "joint_energy1": JointEnergy1(weight=0.0002),
        "joint_vel2": JointVel2(weight=2.0e-4),
        "joint_acc2": JointAcc2(weight=1.0e-7),
    }
    sensors = {"feet_ground": ContactSensorConfig(
        "robot", feet, track_air_time=True, track_first_contact=True, track_contact_pose=True,
    )}
    if calves is not None:
        regularization["undesired_contact"] = UndesiredContact("calves_ground", weight=1.0)
        sensors["calves_ground"] = ContactSensorConfig("robot", calves)
    gait: dict[str, RewardTerm] = {}
    if foot_slip_weight is not None:
        gait["foot_slip"] = FootSlip(sensor="feet_ground", weight=foot_slip_weight)
    regularization["survival"] = Survival(weight=1.0)
    rewards = {}
    if issubclass(mdp_type, VelocityMDP):
        # The exponential scores reward fine tracking near the command. The
        # error penalty carries the pull home from far away, where the
        # exponentials flatten out and standing still is otherwise a local
        # optimum.
        rewards["tracking"] = twist_tracking("robot", base)
    rewards["regularization"] = RewardGroup(regularization)
    if gait:
        rewards["gait"] = RewardGroup(gait)
    mdp = mdp_type(
        root_body=base,
        actions=actions,
        perturbations={"push": RandomForcePulse(body=base)},
        observations={
            "proprio": ObservationGroup({
                "joint_pos": position,
                "joint_vel": velocity,
                "projected_gravity": ProjectedGravity("robot", base),
                "previous_action": previous_action,
                "root_ang_vel_b": BodyAngularVelocity("robot", base, frame="body"),
            }),
            "privileged": ObservationGroup(privileged),
        },
        rewards=rewards,
        metrics={
            "feet_contact_count": BodyContactCount("feet_ground"),
            "feet_impact_speed": SoftLandingSpeed("feet_ground", weight=1.0),
            "feet_impact_force": SoftLandingForce("feet_ground", weight=1.0, threshold=0.0),
        },
        terminations={"tilt": TiltTermination("robot", base)},
        truncations={"timeout": Timeout(1000)},
    )
    if isinstance(mdp, VelocityMDP):
        mdp.observations["command"] = ObservationGroup({"velocity_command": velocity_command})
    if rough:
        mdp.observations["extero"] = ObservationGroup({"height_map": HeightMapObservation("terrain_scan")})
        sensors["terrain_scan"] = HeightMapConfig(
            body=base, rows=21, cols=15, spacing=0.1,
            forward_offset=0.4, ray_start_height=1.2, ray_length=4.0,
        )
    return EnvironmentConfig(
        name=name, num_envs=4096, robots={"robot": robot},
        # The light Steel setup is for quadrupeds with point feet. Its cost grows quickly with
        # joints and contacts, so humanoids stay on MuJoCo; wheels are untested.
        solver=steel_light() if light_steel else MujocoSimConfig(),
        collision=TerrainGridCollisionConfig() if light_steel else MujocoCollisionConfig(),
        terrain=rough_hard() if rough else PlaneTerrainConfig(),
        reset_graph=True,
        mdp=mdp, sensors=sensors,
    )


def AnymalLocoFlat(*, history: int = 1, contact_observation: bool = False, foot_slip_weight: float = 0.1) -> EnvironmentConfig:
    return _locomotion_task(
        "AnymalLocoFlat", newton_anymal_c, actions={"position": JointPosition(scale=0.5)},
        base="base", feet=r"(LF|LH|RF|RH)_FOOT", calves=r"(LF|LH|RF|RH)_SHANK",
        history=history, contact_observation=contact_observation, foot_slip_weight=foot_slip_weight,
    )


def AnymalLocoRough(*, history: int = 1, contact_observation: bool = False, foot_slip_weight: float = 0.1) -> EnvironmentConfig:
    return _locomotion_task(
        "AnymalLocoRough", newton_anymal_c, actions={"position": JointPosition(scale=0.5)},
        base="base", feet=r"(LF|LH|RF|RH)_FOOT", calves=r"(LF|LH|RF|RH)_SHANK",
        rough=True, light_steel=True, history=history, contact_observation=contact_observation, foot_slip_weight=foot_slip_weight,
    )


def _spot_terms(task: EnvironmentConfig) -> None:
    task.sensors["illegal_ground"] = ContactSensorConfig(
        "robot", ("base_link", r"(fl|fr|hl|hr)_uleg"),
    )
    regularization = task.mdp.rewards["regularization"].terms
    task.mdp.rewards["regularization"] = RewardGroup((
        *regularization,
        ("hip_deviation", JointDeviation2(entity="robot", joint_names=r".*_hx", weight=0.1)),
        ("thigh_deviation", JointDeviation2(entity="robot", joint_names=r".*_hy", weight=0.05)),
    ))
    # Spot is a large quadruped, so the period should be long enough. The duty
    # cycle, timing variance and clearance weights are relic's Spot values,
    # rescaled by this task's tracking weight.
    navigation = isinstance(task.mdp, OfficeNavigationMDP)
    terms = dict(task.mdp.rewards["gait"].terms)
    terms["feet_air_time"] = FeetAirTimeOnContact(sensor="feet_ground", weight=0.1, threshold=0.5)
    terms["duty_cycle"] = FeetDutyCycle(
        sensor="feet_ground", base=BodyLinearVelocity("robot", "base_link", frame="body"),
        weight=0.2, cycle_time=0.8, always_moving=navigation,
    )
    terms["timing_variance"] = FeetTimingVariance(sensor="feet_ground", weight=2.0)
    terms["foot_clearance"] = FootClearance(
        sensor="feet_ground", weight=0.2, target_height=0.1, relative_to_liftoff=navigation,
    )
    terms["soft_landing_speed"] = SoftLandingSpeed("feet_ground", weight=1.0, threshold=0.1)
    task.mdp.rewards["gait"] = RewardGroup(terms)
    task.mdp.terminations["illegal_contact"] = IllegalContact("illegal_ground")


def SpotLocoFlat(*, history: int = 1, contact_observation: bool = False, foot_slip_weight: float = 0.1) -> EnvironmentConfig:
    task = _locomotion_task(
        "SpotLocoFlat", assetx_spot,
        actions={"position": JointPosition(scale=0.5, alpha=0.9)},
        base="base_link", feet=".*_foot", calves=r"(fl|fr|hl|hr)_lleg",
        history=history, contact_observation=contact_observation, foot_slip_weight=foot_slip_weight,
    )
    _spot_terms(task)
    return task


def SpotLocoRough(*, history: int = 1, contact_observation: bool = False, foot_slip_weight: float = 0.1) -> EnvironmentConfig:
    task = _locomotion_task(
        "SpotLocoRough", assetx_spot,
        actions={"position": JointPosition(scale=0.5, alpha=0.9)},
        base="base_link", feet=".*_foot", calves=r"(fl|fr|hl|hr)_lleg",
        rough=True, light_steel=True, history=history, contact_observation=contact_observation, foot_slip_weight=foot_slip_weight,
    )
    _spot_terms(task)
    return task


def SpotLocoIndoor(
    *, directory: str = "scene:robohome_studio@1", cameras: tuple[str, ...] = (),
    history: int = 1,
) -> EnvironmentConfig:
    """Inspect a cooked interior with Spot and an optional baked RGB-D camera."""
    task = _locomotion_task(
        "SpotLocoIndoor", assetx_spot,
        actions={"position": JointPosition(scale=0.5, alpha=0.9)},
        base="base_link", feet=".*_foot", calves=r"(fl|fr|hl|hr)_lleg",
        history=history, contact_observation=False, foot_slip_weight=0.1,
    )
    _spot_terms(task)
    terrain = IndoorTerrainConfig(directory=directory)
    task.terrain = terrain
    task.collision = NewrlCollisionConfig()
    if cameras:
        mount_cameras(task, cameras, wrist=False)
        task.sensors["head"] = OptixCameraConfig(
            **asdict(task.sensors["head"]), surface=str(terrain.surface), rgb_samples=2,
        )
    return task


def SpotLocoOffice(
    *, history: int = 4, contact_observation: bool = False, foot_slip_weight: float = 0.1,
    episode_steps: int = 1000, cameras: tuple[str, ...] = (), camera_backend: str = "newton",
) -> EnvironmentConfig:
    """Train Spot to navigate successive office goals with direct leg control."""
    task = _locomotion_task(
        "SpotLocoOffice", assetx_spot,
        actions={"position": JointPosition(scale=0.5, alpha=0.9)},
        base="base_link", feet=".*_foot", calves=r"(fl|fr|hl|hr)_lleg",
        history=history, contact_observation=contact_observation, foot_slip_weight=foot_slip_weight,
        mdp_type=OfficeNavigationMDP,
    )
    _spot_terms(task)
    task.terrain = OfficeTerrainConfig()
    task.collision = NewrlCollisionConfig()
    task.sensors["terrain_scan"] = PerspectiveHeightMapConfig()
    mdp = task.mdp
    mdp.observations["command"] = ObservationGroup({"targets": NavigationTargets()})
    mdp.observations["privileged"] = ObservationGroup({
        **dict(mdp.observations["privileged"].terms), "goal_distance": GoalDistance(),
    })
    mdp.observations["extero"] = ObservationGroup({
        "terrain_scan": PerspectiveHeightMapObservation("terrain_scan"),
    })
    mdp.rewards["navigation"] = RewardGroup({
        "progress": Progress(), "arrival": Arrival(), "scan_heading": ScanHeading(),
    })
    mdp.truncations["timeout"] = Timeout(episode_steps)
    mount_cameras(task, cameras, wrist=False)
    if camera_backend not in ("newton", "optix", "spatialrt"):
        raise ValueError(f"Unknown camera backend {camera_backend!r}")
    if camera_backend == "optix" and cameras:
        task.sensors["head"] = OptixCameraConfig(**asdict(task.sensors["head"]))
    if camera_backend == "spatialrt" and cameras:
        task.sensors["head"] = SpatialRTCameraConfig(
            **asdict(task.sensors["head"]), probe_positions=office_probes,
        )
    return task


_SPOT_LEG_JOINTS = r"(fl|fr|hl|hr)_(hx|hy|kn)"
# Sumo's planner soft limits around the unstowed arm (judo ARM_SOFT_*_JOINT_LIMITS)
# and the gripper's closed (0) to open (-1.54) range.
_SPOT_ARM_RANGES = {
    "arm_sh0": (-1.0, 1.0),
    "arm_sh1": (-1.9, -0.1),
    "arm_el0": (1.0, 2.4),
    "arm_el1": (-pi / 2, pi / 2),
    "arm_wr0": (-1.6, 0.0),
    "arm_wr1": (-pi / 4, pi / 4),
    "arm_f1x": (-1.54, 0.0),
}


def SpotArmLoco(*, history: int = 1, contact_observation: bool = False, foot_slip_weight: float = 0.1) -> EnvironmentConfig:
    """Leg policy for Spot with arm, steered by base velocity, height, pitch and arm targets.

    The arm and gripper are outside the policy: the MDP samples planner-like
    joint targets and ``CommandedJointPosition`` drives them, as in Sumo. The
    policy keeps balance and tracks base commands under arm motion, end-effector
    loads and pushes.
    """
    task = _locomotion_task(
        "SpotArmLoco", assetx_spot_arm,
        actions={
            "legs": JointPosition(joint_names=_SPOT_LEG_JOINTS, scale=0.5),
            "arm": CommandedJointPosition(joint_names="arm_.*", command="arm_command"),
        },
        base="base_link", feet=".*_foot", calves=r"(fl|fr|hl|hr)_lleg",
        history=history, contact_observation=contact_observation,
        foot_slip_weight=foot_slip_weight, mdp_type=ArmLocomotionMDP,
    )
    mdp = task.mdp
    mdp.arm_joints = "arm_.*"
    mdp.arm_ranges = dict(_SPOT_ARM_RANGES)
    mdp.vy = (-0.7, 0.7)
    mdp.observations["command"] = ObservationGroup({
        "velocity_command": velocity_command,
        "body_command": BodyCommandObservation(),
        "arm_command": ArmCommandObservation(arm_joints="arm_.*"),
    })
    mdp.rewards["tracking"] = RewardGroup((
        *mdp.rewards["tracking"].terms,
        # Walking bobs and tilts the base, so a tight posture tolerance makes
        # standing rigidly worth more than tracking the velocity command. These
        # sigmas admit the motion of a normal gait: tightening height to 0.05
        # costs two thirds of the commanded speed.
        ("track_height", TrackBodyHeight(BodyHeight("robot", "base_link"), weight=1.0, sigma=0.12)),
        ("track_pitch", TrackBodyPitch(ProjectedGravity("robot", "base_link"), weight=1.0, sigma=0.4)),
    ))
    # Effort penalties cover the policy's legs; the arm follows its command.
    mdp.rewards["regularization"] = RewardGroup((
        *(
            (name, replace(term, joint_names=_SPOT_LEG_JOINTS) if name in ("joint_energy1", "joint_vel2") else term)
            for name, term in mdp.rewards["regularization"].terms
        ),
        ("hip_deviation", JointDeviation2(entity="robot", joint_names=r".*_hx", weight=0.1)),
        ("thigh_deviation", JointDeviation2(entity="robot", joint_names=r".*_hy", weight=0.05)),
    ))
    gait = dict(mdp.rewards["gait"].terms)
    gait["feet_air_time"] = FeetAirTimeOnContact(sensor="feet_ground", weight=0.1, threshold=0.5)
    gait["duty_cycle"] = FeetDutyCycle(
        sensor="feet_ground", base=BodyLinearVelocity("robot", "base_link", frame="body"),
        weight=0.2, cycle_time=0.8,
    )
    gait["timing_variance"] = FeetTimingVariance(sensor="feet_ground", weight=2.0)
    gait["foot_clearance"] = FootClearance(sensor="feet_ground", weight=0.2, target_height=0.1)
    gait["soft_landing_speed"] = SoftLandingSpeed("feet_ground", weight=1.0, threshold=0.1)
    mdp.rewards["gait"] = RewardGroup(gait)
    task.sensors["illegal_ground"] = ContactSensorConfig(
        "robot", ("base_link", r"(fl|fr|hl|hr)_uleg"),
    )
    mdp.terminations["illegal_contact"] = IllegalContact("illegal_ground")
    task.mdp.perturbations = {
        "push": RandomForcePulse(body="base_link"),
        # Horizontal pulls at the gripper, about 10-40 N on the 39 kg robot.
        "gripper_pull": RandomForcePulse(
            body="arm_link_fngr", wait_s=(1.0, 4.0), duration_s=(0.5, 2.0), acceleration=(0.25, 1.0),
            collision_contacts=False,
        ),
    }
    task.randomization = DomainRandomizationConfig(
        # Payload: the 0.22 kg finger link scaled up to 2.2 kg.
        mass=BodyMassScale(body_names="arm_link_fngr", bounds=(1.0, 10.0)),
        friction=ShapeFriction(body_names=".*_foot", bounds=(0.5, 1.5)),
        gains=JointGainScale(joint_names=".*", bounds=(0.9, 1.1)),
    )
    return task


def _parkour_terms(task: EnvironmentConfig, timeout: int, foot_positions: bool) -> None:
    mdp = task.mdp
    if task.robots["robot"] is assetx_as2w:
        # The simpler courses contain only ground. Routes also have walls and roofs.
        groups = ("ground",) if isinstance(task.terrain, ParkourRoutesConfig) else ()
        task.sensors["upper_legs_ground"] = ContactSensorConfig(
            "robot", r"(FL|FR|RL|RR)_(hip|thigh)", terrain_groups=groups,
        )
        if not isinstance(mdp, PerceptiveParkourMDP):
            task.sensors["base_ground"] = ContactSensorConfig("robot", mdp.root_body, terrain_groups=groups)
        mdp.rewards["ground_collision"] = RewardGroup({
            "upper_legs": UndesiredContact("upper_legs_ground", weight=1.0),
            "base": UndesiredContact("base_ground", weight=1.0),
        })
    if foot_positions:
        mdp.observations["privileged"] = ObservationGroup({
            **dict(mdp.observations["privileged"].terms),
            "feet_pos_b": BodyPosition("robot", ".*_foot", root_body=mdp.root_body),
        })
    mdp.perturbations = {}
    mdp.terminations = {"course_failure": CourseFailure()}
    mdp.truncations = {"finish": CourseFinish(), "timeout": Timeout(timeout)}
    mdp.metrics["level"] = CourseLevel()
    weights = {"root_linvel_z": 0.5, "survival": 0.2}
    mdp.rewards["regularization"] = RewardGroup((
        (name, replace(term, weight=weights[name]) if name in weights else term)
        for name, term in mdp.rewards["regularization"].terms
    ))


def _as2w_actions() -> dict[str, ActionConfig]:
    actions: dict[str, ActionConfig] = {}
    for leg in ("FL", "FR", "RL", "RR"):
        actions[f"{leg}_position"] = JointPosition(joint_names=f"{leg}_(hip|thigh|calf)", scale=0.4)
        actions[f"{leg}_velocity"] = JointVelocity(joint_names=f"{leg}_foot", scale=10.0)
    return actions


def _parkour_robot(robot: Callable[[], RobotConfig]) -> dict:
    if robot is assetx_spot:
        actions = {"position": JointPosition(scale=0.5, alpha=0.9)}
        calves = r"(fl|fr|hl|hr)_lleg"
    else:
        actions = _as2w_actions() if robot is assetx_as2w else {"position": JointPosition(scale=0.4)}
        calves = r"(FL|FR|RL|RR)_calf"
    return dict(
        robot=robot, actions=actions, base="base_link", feet=".*_foot", calves=calves,
        rough=True, contact_observation=True, foot_slip_weight=None if robot is assetx_as2w else 0.05,
    )


def _box_collision(task: EnvironmentConfig) -> None:
    """Look up boxes in the shared tree when Newton detects the contacts."""
    if not isinstance(task.collision, MujocoCollisionConfig):
        task.collision = BoxBVHCollisionConfig()


def _configure_parkour(
    task: EnvironmentConfig, *,
    stall_weight: float = 0.8, foot_positions: bool = False,
) -> None:
    task.terrain = ParkourTerrainConfig()
    _box_collision(task)
    _parkour_terms(task, timeout=450, foot_positions=foot_positions)
    task.mdp.rewards["tracking"] = RewardGroup({
        "course": CourseTracking(BodyLinearVelocity("robot", "base_link"), stall_weight=stall_weight),
        "track_yaw_rate": TrackVelocity(
            BodyAngularVelocity("robot", "base_link", frame="yaw"), slice(2, 3), weight=0.6, sigma=0.5,
        ),
    })


def A2LocoParkour(
    *, history: int = 1, stall_weight: float = 0.8, foot_positions: bool = False,
) -> EnvironmentConfig:
    task = _locomotion_task(
        "A2LocoParkour", **_parkour_robot(assetx_a2), history=history,
        light_steel=True, mdp_type=ParkourMDP,
    )
    _configure_parkour(task, stall_weight=stall_weight, foot_positions=foot_positions)
    return task


def AS2LocoParkour(
    *, history: int = 1, stall_weight: float = 0.8, foot_positions: bool = False,
) -> EnvironmentConfig:
    task = _locomotion_task(
        "AS2LocoParkour", **_parkour_robot(assetx_as2), history=history,
        light_steel=True, mdp_type=ParkourMDP,
    )
    _configure_parkour(task, stall_weight=stall_weight, foot_positions=foot_positions)
    return task


def SpotLocoParkour(
    *, history: int = 1, stall_weight: float = 0.8, foot_positions: bool = False,
) -> EnvironmentConfig:
    task = _locomotion_task(
        "SpotLocoParkour", **_parkour_robot(assetx_spot), history=history,
        light_steel=True, mdp_type=ParkourMDP,
    )
    _configure_parkour(task, stall_weight=stall_weight, foot_positions=foot_positions)
    return task


def AS2WLocoParkour(
    *, history: int = 1, stall_weight: float = 0.8, foot_positions: bool = False,
) -> EnvironmentConfig:
    task = _locomotion_task(
        "AS2WLocoParkour", **_parkour_robot(assetx_as2w), history=history,
        mdp_type=ParkourMDP,
    )
    _configure_parkour(task, stall_weight=stall_weight, foot_positions=foot_positions)
    return task


def _configure_parkour_diverse(
    task: EnvironmentConfig, *,
    stall_weight: float = 0.8, overspeed_cap: float = 0.1, foot_positions: bool = False,
) -> None:
    task.terrain = ParkourTerrainConfig(length=8.0, width=3.0)
    _box_collision(task)
    _parkour_terms(task, timeout=750, foot_positions=foot_positions)
    task.mdp.observations["command"] = ObservationGroup({"direction": CourseCommand()})
    task.mdp.rewards["tracking"] = RewardGroup({"direction": DirectionTracking(stall_weight, overspeed_cap)})


def A2LocoParkourDiverse(
    *, history: int = 1, stall_weight: float = 0.8, overspeed_cap: float = 0.1, foot_positions: bool = False,
) -> EnvironmentConfig:
    task = _locomotion_task(
        "A2LocoParkourDiverse", **_parkour_robot(assetx_a2), history=history,
        light_steel=True, mdp_type=DirectionParkourMDP,
    )
    _configure_parkour_diverse(
        task,
        stall_weight=stall_weight, overspeed_cap=overspeed_cap, foot_positions=foot_positions,
    )
    return task


def AS2LocoParkourDiverse(
    *, history: int = 1, stall_weight: float = 0.8, overspeed_cap: float = 0.1, foot_positions: bool = False,
) -> EnvironmentConfig:
    task = _locomotion_task(
        "AS2LocoParkourDiverse", **_parkour_robot(assetx_as2), history=history,
        light_steel=True, mdp_type=DirectionParkourMDP,
    )
    _configure_parkour_diverse(
        task,
        stall_weight=stall_weight, overspeed_cap=overspeed_cap, foot_positions=foot_positions,
    )
    return task


def SpotLocoParkourDiverse(
    *, history: int = 1, stall_weight: float = 0.8, overspeed_cap: float = 0.1, foot_positions: bool = False,
) -> EnvironmentConfig:
    task = _locomotion_task(
        "SpotLocoParkourDiverse", **_parkour_robot(assetx_spot), history=history,
        light_steel=True, mdp_type=DirectionParkourMDP,
    )
    _configure_parkour_diverse(
        task,
        stall_weight=stall_weight, overspeed_cap=overspeed_cap, foot_positions=foot_positions,
    )
    return task


def AS2WLocoParkourDiverse(
    *, history: int = 1, stall_weight: float = 0.8, overspeed_cap: float = 0.1, foot_positions: bool = False,
) -> EnvironmentConfig:
    task = _locomotion_task(
        "AS2WLocoParkourDiverse", **_parkour_robot(assetx_as2w), history=history,
        mdp_type=DirectionParkourMDP,
    )
    _configure_parkour_diverse(
        task,
        stall_weight=stall_weight, overspeed_cap=overspeed_cap, foot_positions=foot_positions,
    )
    return task


def _configure_parkour_routes(
    task: EnvironmentConfig, *,
    stall_weight: float = 0.8, overspeed_cap: float = 0.1, foot_positions: bool = False,
) -> None:
    task.collision = BoxBVHCollisionConfig()
    task.terrain = ParkourRoutesConfig()
    task.sensors["terrain_scan"] = replace(
        task.sensors["terrain_scan"], rows=31, cols=31, forward_offset=0.8,
    )
    task.mdp.hold_steps = 1200
    _parkour_terms(task, timeout=1200, foot_positions=foot_positions)
    task.mdp.observations["command"] = ObservationGroup({"direction": CourseCommand()})
    task.mdp.rewards["tracking"] = RewardGroup({"direction": DirectionTracking(stall_weight, overspeed_cap)})


def A2LocoParkourRoutes(
    *, history: int = 1, stall_weight: float = 0.8, overspeed_cap: float = 0.1, foot_positions: bool = False,
) -> EnvironmentConfig:
    task = _locomotion_task(
        "A2LocoParkourRoutes", **_parkour_robot(assetx_a2), history=history,
        light_steel=True, mdp_type=DirectionParkourMDP,
    )
    _configure_parkour_routes(
        task,
        stall_weight=stall_weight, overspeed_cap=overspeed_cap, foot_positions=foot_positions,
    )
    return task


def AS2LocoParkourRoutes(
    *, history: int = 1, stall_weight: float = 0.8, overspeed_cap: float = 0.1, foot_positions: bool = False,
) -> EnvironmentConfig:
    task = _locomotion_task(
        "AS2LocoParkourRoutes", **_parkour_robot(assetx_as2), history=history,
        light_steel=True, mdp_type=DirectionParkourMDP,
    )
    _configure_parkour_routes(
        task,
        stall_weight=stall_weight, overspeed_cap=overspeed_cap, foot_positions=foot_positions,
    )
    return task


def SpotLocoParkourRoutes(
    *, history: int = 1, stall_weight: float = 0.8, overspeed_cap: float = 0.1, foot_positions: bool = False,
) -> EnvironmentConfig:
    task = _locomotion_task(
        "SpotLocoParkourRoutes", **_parkour_robot(assetx_spot), history=history,
        light_steel=True, mdp_type=DirectionParkourMDP,
    )
    _configure_parkour_routes(
        task,
        stall_weight=stall_weight, overspeed_cap=overspeed_cap, foot_positions=foot_positions,
    )
    return task


def AS2WLocoParkourRoutes(
    *, history: int = 1, stall_weight: float = 0.8, overspeed_cap: float = 0.1, foot_positions: bool = False,
) -> EnvironmentConfig:
    task = _locomotion_task(
        "AS2WLocoParkourRoutes", **_parkour_robot(assetx_as2w), history=history,
        mdp_type=DirectionParkourMDP,
    )
    _configure_parkour_routes(
        task,
        stall_weight=stall_weight, overspeed_cap=overspeed_cap, foot_positions=foot_positions,
    )
    return task


def _configure_parkour_perceptive(
    task: EnvironmentConfig, *,
    scan: str = "perspective", depth: bool = True, stall_weight: float = 0.8,
    overspeed_cap: float = 0.1, collision_weight: float = 0.5,
    foothold_weight: float = 0., speed_floor: float = 1., stance_weight: float = 0.,
    camera_backend: str = "newton",
) -> None:
    """Perceptive routes with optional precision landing and speed tolerance."""
    if camera_backend not in ("newton", "optix"):
        raise ValueError(f"Unknown perceptive camera backend {camera_backend!r}")
    if not 0 < speed_floor <= 1 or not 0 <= foothold_weight < float("inf"):
        raise ValueError("Expected speed_floor in (0, 1] and finite nonnegative foothold_weight")
    robot = task.robots["robot"]
    task.collision = BoxBVHCollisionConfig()
    task.terrain = ParkourRoutesConfig(roof_thickness=(0.40, 0.75))
    mdp = task.mdp
    mdp.hold_steps = 1200
    _parkour_terms(task, timeout=1200, foot_positions=True)
    mdp.observations["command"] = ObservationGroup({"direction": CourseCommand()})
    mdp.rewards["tracking"] = RewardGroup({
        "direction": DirectionTracking(stall_weight, overspeed_cap, speed_floor=speed_floor),
    })
    if not 0 <= stance_weight < float("inf"):
        raise ValueError("Expected finite nonnegative stance_weight")
    if stance_weight:
        feet = ("fl_foot", "fr_foot", "hl_foot", "hr_foot") if robot is assetx_spot else (
            "FL_foot", "FR_foot", "RL_foot", "RR_foot",
        )
        mdp.rewards["stance"] = RewardGroup({"width": StanceWidth(stance_weight, feet=feet)})
    if foothold_weight:
        mdp.rewards["foothold"] = RewardGroup({"touchdown": PrecisionTouchdown(foothold_weight)})
    _perceptive_sensors(task, scan, depth, camera_backend)

    for sensor in ("feet_ground", "calves_ground"):
        task.sensors[sensor] = replace(task.sensors[sensor], terrain_groups=("ground",))
    for name in ("ground", "wall", "ceiling"):
        sensor = f"base_{name}"
        task.sensors[sensor] = ContactSensorConfig("robot", "base_link", terrain_groups=(name,))
        mdp.metrics[sensor] = IllegalContact(sensor)
    mdp.rewards["collision"] = RewardGroup({
        name: UndesiredContact(f"base_{name}", weight=collision_weight) for name in ("wall", "ceiling")
    })


def _perceptive_sensors(task, scan, depth, camera_backend="newton"):
    robot = task.robots["robot"]
    mdp = task.mdp
    grid = dict(body="base_link", rows=25, cols=21, spacing=0.08, forward_offset=0.4)
    height = {assetx_a2: 0.44, assetx_as2: 0.32, assetx_as2w: 0.40, assetx_spot: 0.52}[robot]
    if scan == "perspective":
        task.sensors["terrain_scan"] = PerspectiveHeightMapConfig(**grid, nominal_height=height, ray_length=2.5)
        mdp.observations["extero"] = ObservationGroup({
            "scan": PerspectiveHeightMapObservation("terrain_scan", include_valid=True),
        })
    elif scan == "vertical":
        task.sensors["terrain_scan"] = HeightMapConfig(**grid, ray_start_height=1.2, ray_length=4.0)
    else:
        raise ValueError("scan must be perspective or vertical")
    if depth:
        camera_config = OptixCameraConfig if camera_backend == "optix" else CameraConfig
        task.sensors["forward"] = camera_config(
            body="base_link", pos=(0.45 if robot in (assetx_a2, assetx_spot) else 0.33, 0., 0.04), rpy=(0., pi / 36, 0.),
            width=32, height=24, fov_y=pi / 2, max_depth=3.0, outputs=("depth",),
        )
        mdp.observations["depth"] = ObservationGroup({"forward": DepthCameraObservation("forward")})


def SpotNavigateIndoor(*, directory: str = "scene:aster_hall@1", history: int = 1) -> EnvironmentConfig:
    """Track short-horizon directions on connected Aster Hall routes."""
    task = _locomotion_task(
        "SpotNavigateIndoor", **_parkour_robot(assetx_spot), history=history, mdp_type=IndoorNavigation,
    )
    task.terrain = IndoorTerrainConfig(directory=directory)
    task.collision = NewrlCollisionConfig()
    _spot_terms(task)
    _perceptive_sensors(task, "perspective", True)
    mdp = task.mdp
    mdp.perturbations = {}
    mdp.observations["command"] = ObservationGroup({"direction": CourseCommand()})
    mdp.observations["privileged"] = ObservationGroup({
        **dict(mdp.observations["privileged"].terms),
        "feet_pos_b": BodyPosition("robot", ".*_foot", root_body=mdp.root_body),
    })
    mdp.truncations = {"arrival": IndoorArrival(), "timeout": Timeout(1200)}
    mdp.rewards["navigation"] = RewardGroup({"travel": Travel()})
    return task


def A2LocoParkourPerceptive(
    *, history: int = 1, scan: str = "perspective", depth: bool = True, stall_weight: float = 0.8,
    overspeed_cap: float = 0.1, collision_weight: float = 0.5,
    foothold_weight: float = 0., speed_floor: float = 1., stance_weight: float = 0.,
    camera_backend: str = "newton",
) -> EnvironmentConfig:
    task = _locomotion_task(
        "A2LocoParkourPerceptive", **_parkour_robot(assetx_a2), history=history,
        mdp_type=PerceptiveParkourMDP,
    )
    _configure_parkour_perceptive(
        task,
        scan=scan, depth=depth, stall_weight=stall_weight,
        overspeed_cap=overspeed_cap, collision_weight=collision_weight, foothold_weight=foothold_weight,
        speed_floor=speed_floor, stance_weight=stance_weight,
        camera_backend=camera_backend,
    )
    return task


def AS2LocoParkourPerceptive(
    *, history: int = 1, scan: str = "perspective", depth: bool = True, stall_weight: float = 0.8,
    overspeed_cap: float = 0.1, collision_weight: float = 0.5,
    foothold_weight: float = 0., speed_floor: float = 1., stance_weight: float = 0.,
    camera_backend: str = "newton",
) -> EnvironmentConfig:
    task = _locomotion_task(
        "AS2LocoParkourPerceptive", **_parkour_robot(assetx_as2), history=history,
        mdp_type=PerceptiveParkourMDP,
    )
    _configure_parkour_perceptive(
        task,
        scan=scan, depth=depth, stall_weight=stall_weight,
        overspeed_cap=overspeed_cap, collision_weight=collision_weight, foothold_weight=foothold_weight,
        speed_floor=speed_floor, stance_weight=stance_weight,
        camera_backend=camera_backend,
    )
    return task


def SpotLocoParkourPerceptive(
    *, history: int = 1, scan: str = "perspective", depth: bool = True, stall_weight: float = 0.8,
    overspeed_cap: float = 0.1, collision_weight: float = 0.5,
    foothold_weight: float = 0., speed_floor: float = 1., stance_weight: float = 0.,
    camera_backend: str = "newton",
) -> EnvironmentConfig:
    task = _locomotion_task(
        "SpotLocoParkourPerceptive", **_parkour_robot(assetx_spot), history=history,
        mdp_type=PerceptiveParkourMDP,
    )
    _configure_parkour_perceptive(
        task,
        scan=scan, depth=depth, stall_weight=stall_weight,
        overspeed_cap=overspeed_cap, collision_weight=collision_weight, foothold_weight=foothold_weight,
        speed_floor=speed_floor, stance_weight=stance_weight,
        camera_backend=camera_backend,
    )
    return task


def AS2WLocoParkourPerceptive(
    *, history: int = 1, scan: str = "perspective", depth: bool = True, stall_weight: float = 0.8,
    overspeed_cap: float = 0.1, collision_weight: float = 0.5,
    foothold_weight: float = 0., speed_floor: float = 1., stance_weight: float = 0.,
    camera_backend: str = "newton",
) -> EnvironmentConfig:
    task = _locomotion_task(
        "AS2WLocoParkourPerceptive", **_parkour_robot(assetx_as2w), history=history,
        mdp_type=PerceptiveParkourMDP,
    )
    _configure_parkour_perceptive(
        task,
        scan=scan, depth=depth, stall_weight=stall_weight,
        overspeed_cap=overspeed_cap, collision_weight=collision_weight, foothold_weight=foothold_weight,
        speed_floor=speed_floor, stance_weight=stance_weight,
        camera_backend=camera_backend,
    )
    return task


def A2LocoFlat(*, history: int = 1, contact_observation: bool = False, foot_slip_weight: float = 0.1) -> EnvironmentConfig:
    task = _locomotion_task(
        "A2LocoFlat", assetx_a2, actions={"position": JointPosition(scale=0.4)},
        base="base_link", feet=".*_foot", calves=r"(FL|FR|RL|RR)_calf",
        history=history, contact_observation=contact_observation, foot_slip_weight=foot_slip_weight,
    )
    for sensor, bodies in (
        ("base_ground", task.mdp.root_body),
        ("hips_ground", r"(FL|FR|RL|RR)_hip"),
        ("thighs_ground", r"(FL|FR|RL|RR)_thigh"),
    ):
        task.sensors[sensor] = ContactSensorConfig("robot", bodies)
        task.mdp.terminations[sensor] = IllegalContact(sensor)
    return task


def A2LocoRough(*, history: int = 1, contact_observation: bool = False, foot_slip_weight: float = 0.1) -> EnvironmentConfig:
    return _locomotion_task(
        "A2LocoRough", assetx_a2, actions={"position": JointPosition(scale=0.4)},
        base="base_link", feet=".*_foot", calves=r"(FL|FR|RL|RR)_calf",
        rough=True, light_steel=True, history=history, contact_observation=contact_observation, foot_slip_weight=foot_slip_weight,
    )


def AS2LocoFlat(*, history: int = 1, contact_observation: bool = False, foot_slip_weight: float = 0.1) -> EnvironmentConfig:
    return _locomotion_task(
        "AS2LocoFlat", assetx_as2, actions={"position": JointPosition(scale=0.4)},
        base="base_link", feet=".*_foot", calves=r"(FL|FR|RL|RR)_calf",
        history=history, contact_observation=contact_observation, foot_slip_weight=foot_slip_weight,
    )


def AS2LocoRough(*, history: int = 1, contact_observation: bool = False, foot_slip_weight: float = 0.1) -> EnvironmentConfig:
    return _locomotion_task(
        "AS2LocoRough", assetx_as2, actions={"position": JointPosition(scale=0.4)},
        base="base_link", feet=".*_foot", calves=r"(FL|FR|RL|RR)_calf",
        rough=True, light_steel=True, history=history, contact_observation=contact_observation, foot_slip_weight=foot_slip_weight,
    )


def _g1_terms(task: EnvironmentConfig, *, foot_tilt_deg: float) -> None:
    task.mdp.terminations["height"] = HeightTermination(BodyHeight("robot", "pelvis"), min_height=0.45)
    task.sensors["legs_ground"] = ContactSensorConfig(
        "robot", r"(left|right)_(hip_.*|knee|ankle_pitch)_link",
    )
    task.mdp.terminations["illegal_contact"] = IllegalContact("legs_ground")
    regularization = task.mdp.rewards["regularization"].terms
    task.mdp.rewards["regularization"] = RewardGroup((
        *regularization,
        ("joint_limit", JointLimit(weight=2.0)),
        ("waist_jvel", JointVel2(weight=0.02, entity="robot", joint_names="waist_.*_joint")),
        ("hip_deviation", JointDeviation2(entity="robot", joint_names=".*_hip_roll_joint", weight=0.1)),
        ("arm_deviation", JointDeviation2(entity="robot", joint_names=".*_shoulder_.*_joint", weight=0.1)),
        ("body_upright", BodyUpright("robot", "torso_link", weight=1.0)),
    ))
    task.mdp.rewards["gait"] = RewardGroup((
        *task.mdp.rewards["gait"].terms,
        ("stance_foot_tilt", StanceFootTilt("feet_ground", weight=1.0, tolerance_deg=foot_tilt_deg)),
        ("soft_landing", SoftLandingForce("feet_ground", weight=0.01, threshold=100.0)),
    ))


def G1LocoFlat(*, history: int = 1, contact_observation: bool = False, foot_slip_weight: float = 0.1) -> EnvironmentConfig:
    task = _locomotion_task(
        "G1LocoFlat", assetx_g1, actions={"position": JointPosition(scale=g1_action_scales(), clamp=g1_action_clamps())}, base="pelvis",
        feet=r"(left|right)_ankle_roll_link", calves=None,
        history=history, contact_observation=contact_observation, foot_slip_weight=foot_slip_weight,
    )
    _g1_terms(task, foot_tilt_deg=10.0)
    return task


def G1LocoRough(*, history: int = 1, contact_observation: bool = False, foot_slip_weight: float = 0.1) -> EnvironmentConfig:
    task = _locomotion_task(
        "G1LocoRough", assetx_g1, actions={"position": JointPosition(scale=g1_action_scales(), clamp=g1_action_clamps())}, base="pelvis",
        feet=r"(left|right)_ankle_roll_link", calves=None,
        rough=True, history=history, contact_observation=contact_observation, foot_slip_weight=foot_slip_weight,
    )
    _g1_terms(task, foot_tilt_deg=20.0)
    return task


def AS2WLocoFlat(*, history: int = 1, contact_observation: bool = False, sphere_wheels: bool = False) -> EnvironmentConfig:
    actions = _as2w_actions()
    task = _locomotion_task(
        "AS2WSphereLocoFlat" if sphere_wheels else "AS2WLocoFlat",
        assetx_as2w_sphere if sphere_wheels else assetx_as2w, actions=actions,
        base="base_link", feet=r"(FL|FR|RL|RR)_foot", calves=r"(FL|FR|RL|RR)_calf",
        history=history, contact_observation=contact_observation, foot_slip_weight=None,
    )
    if not sphere_wheels:
        task.collision = NewrlCollisionConfig()
    return task


def AS2WLocoRough(*, history: int = 1, contact_observation: bool = False) -> EnvironmentConfig:
    actions = _as2w_actions()
    task = _locomotion_task(
        "AS2WLocoRough",
        assetx_as2w, actions=actions,
        base="base_link", feet=r"(FL|FR|RL|RR)_foot", calves=r"(FL|FR|RL|RR)_calf",
        rough=True, history=history, contact_observation=contact_observation, foot_slip_weight=None,
    )
    return task


def AS2WSphereLocoFlat(*, history: int = 1, contact_observation: bool = False) -> EnvironmentConfig:
    actions = _as2w_actions()
    task = _locomotion_task(
        "AS2WSphereLocoFlat",
        assetx_as2w_sphere, actions=actions,
        base="base_link", feet=r"(FL|FR|RL|RR)_foot", calves=r"(FL|FR|RL|RR)_calf",
        history=history, contact_observation=contact_observation, foot_slip_weight=None,
    )
    return task


def M20SLocoFlat(*, history: int = 1, contact_observation: bool = False) -> EnvironmentConfig:
    actions: dict[str, ActionConfig] = {}
    for leg in ("fl", "fr", "hl", "hr"):
        actions[f"{leg}_position"] = JointPosition(joint_names=f"{leg}_(hipx|hipy|knee)_joint", scale=0.4)
        actions[f"{leg}_velocity"] = JointVelocity(joint_names=f"{leg}_wheel_joint", scale=10.0)
    task = _locomotion_task(
        "M20SLocoFlat", assetx_m20s, actions=actions, base="base_link",
        feet=r"(fl|fr|hl|hr)_wheel", calves=r"(fl|fr|hl|hr)_knee",
        history=history, contact_observation=contact_observation, foot_slip_weight=None,
    )
    task.collision = NewrlCollisionConfig()
    return task


def M20SLocoRough(*, history: int = 1, contact_observation: bool = False) -> EnvironmentConfig:
    actions: dict[str, ActionConfig] = {}
    for leg in ("fl", "fr", "hl", "hr"):
        actions[f"{leg}_position"] = JointPosition(joint_names=f"{leg}_(hipx|hipy|knee)_joint", scale=0.4)
        actions[f"{leg}_velocity"] = JointVelocity(joint_names=f"{leg}_wheel_joint", scale=10.0)
    task = _locomotion_task(
        "M20SLocoRough", assetx_m20s, actions=actions, base="base_link",
        feet=r"(fl|fr|hl|hr)_wheel", calves=r"(fl|fr|hl|hr)_knee",
        rough=True, history=history, contact_observation=contact_observation, foot_slip_weight=None,
    )
    return task


def _gait_task(name, robot, history):
    spot = robot is assetx_spot
    task = _locomotion_task(
        name, robot, history=history, mdp_type=GaitMDP, base="base_link", feet=".*_foot",
        calves=r"(fl|fr|hl|hr)_lleg" if spot else r"(FL|FR|RL|RR)_calf",
        actions={"position": JointPosition(scale=.5, alpha=.9) if spot else JointPosition(scale=.4)},
        contact_observation=False, foot_slip_weight=.1,
    )
    mdp = task.mdp
    gait = dict(mdp.rewards["gait"].terms)
    if spot:
        _spot_terms(task)
        mdp.cadence_scale = .85
        legs = ("fl", "fr", "hl", "hr")
    else:
        legs = ("FL", "FR", "RL", "RR")
        for sensor, bodies in (("base_ground", "base_link"), ("hips_ground", r"(FL|FR|RL|RR)_hip"),
                               ("thighs_ground", r"(FL|FR|RL|RR)_thigh")):
            task.sensors[sensor] = ContactSensorConfig("robot", bodies)
            mdp.terminations[sensor] = IllegalContact(sensor)
    mdp.observations["command"] = ObservationGroup((*mdp.observations["command"].terms, ("clock", GaitClock())))
    gait["phase_tracking"] = GaitTracking(tuple(f"{leg}_foot" for leg in legs))
    mdp.rewards["gait"] = RewardGroup(gait)
    terms = dict(mdp.rewards["regularization"].terms)
    for key, weight in (("root_linvel_z", .4), ("root_angvel_xy", .01)):
        terms[key] = replace(terms[key], weight=weight)
    mdp.rewards["regularization"] = RewardGroup(terms)
    return task


def A2LocoGait(*, history: int = 1):
    return _gait_task("A2LocoGait", assetx_a2, history)


def SpotLocoGait(*, history: int = 1):
    return _gait_task("SpotLocoGait", assetx_spot, history)


for factory in (
    A2LocoGait, SpotLocoGait,
    AnymalLocoFlat, AnymalLocoRough, SpotLocoFlat, SpotLocoRough, SpotLocoIndoor, SpotNavigateIndoor, SpotLocoOffice, SpotArmLoco,
    A2LocoFlat, A2LocoRough, AS2LocoFlat, AS2LocoRough, G1LocoFlat, G1LocoRough,
    A2LocoParkour, AS2LocoParkour, SpotLocoParkour, AS2WLocoParkour,
    A2LocoParkourDiverse, AS2LocoParkourDiverse, SpotLocoParkourDiverse, AS2WLocoParkourDiverse,
    A2LocoParkourRoutes, AS2LocoParkourRoutes, SpotLocoParkourRoutes, AS2WLocoParkourRoutes,
    A2LocoParkourPerceptive, AS2LocoParkourPerceptive, SpotLocoParkourPerceptive, AS2WLocoParkourPerceptive,
    AS2WLocoFlat, AS2WLocoRough, AS2WSphereLocoFlat, M20SLocoFlat, M20SLocoRough,
):
    cs.store(factory.__name__, factory, group="task", factory=True)
