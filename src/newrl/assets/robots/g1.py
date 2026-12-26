import math
from pathlib import Path

from assetx import (
    Compose,
    EditBodies,
    MujocoAsset,
    NormalizeGeomNames,
    NormalizeJointNames,
    RemoveActuators,
    RemoveGeoms,
    RemoveSceneSettings,
    RemoveSensors,
)

from newrl.utils.symmetry import mirrored

from ..cooking import cooked_robot, cooked_usd, robot_model_dir
from newrl.core.robots import ActuatorGroup, RobotConfig, legged_foot_contact


MJLAB_G1 = (
    "https://github.com/mujocolab/mjlab/tree/"
    "1f48001802bd89257537c2dc16979d41b9686e86/"
    "src/mjlab/asset_zoo/robots/unitree_g1/xmls"
)


def build_g1(vendor_dir: Path) -> MujocoAsset:
    return Compose([
        NormalizeGeomNames(),
        NormalizeJointNames(),
        # Keep the two side rails and two outer toe capsules on each foot.
        RemoveGeoms([
            f"{side}_foot{index}_collision"
            for side in ("left", "right") for index in (3, 4, 5)
        ]),
        RemoveSensors(names=[".*"]),
        RemoveActuators(names=[".*"]),
        RemoveSceneSettings(),
        # RobotConfig.position owns the root placement.
        EditBodies("pelvis", pos=[0.0, 0.0, 0.0]),
    ]).transform(MujocoAsset.from_file(vendor_dir / "g1.xml"))


_G1_LIMB_MIRROR_SIGNS = (
    ("hip_pitch", 1),
    ("hip_roll", -1),
    ("hip_yaw", -1),
    ("knee", 1),
    ("ankle_pitch", 1),
    ("ankle_roll", -1),
    ("shoulder_pitch", 1),
    ("shoulder_roll", -1),
    ("shoulder_yaw", -1),
    ("elbow", 1),
    ("wrist_roll", -1),
    ("wrist_pitch", 1),
    ("wrist_yaw", -1),
)


def g1_joint_mirror() -> dict[str, tuple[str, int]]:
    return mirrored({
        **{
            f"left_{name}_joint": (f"right_{name}_joint", sign)
            for name, sign in _G1_LIMB_MIRROR_SIGNS
        },
        "waist_yaw_joint": ("waist_yaw_joint", -1),
        "waist_roll_joint": ("waist_roll_joint", -1),
        "waist_pitch_joint": ("waist_pitch_joint", 1),
    })


def g1_body_mirror() -> dict[str, tuple[str, int]]:
    return mirrored({
        **{
            f"left_{name}_link": f"right_{name}_link"
            for name, _ in _G1_LIMB_MIRROR_SIGNS
        },
        "pelvis": "pelvis",
        "torso_link": "torso_link",
        "waist_yaw_link": "waist_yaw_link",
        "waist_roll_link": "waist_roll_link",
    })


def g1_actuators() -> tuple[ActuatorGroup, ...]:
    # Reflected motor inertias from mjlab's unitree_g1/g1_constants.py.
    armature_5020 = 0.139e-4 * ((1 + 46 / 18) * 4.5) ** 2 + 0.017e-4 * 4.5**2 + 0.169e-4
    armature_7520_14 = (
        0.489e-4 * (4.5 * (1 + 48 / 22)) ** 2
        + 0.098e-4 * (1 + 48 / 22)**2 + 0.533e-4
    )
    armature_7520_22 = 0.489e-4 * (4.5 * 5)**2 + 0.109e-4 * 5**2 + 0.738e-4
    armature_4010 = 0.068e-4 * (5 * 5)**2
    frequency = 10 * 2 * math.pi
    return tuple(
        ActuatorGroup(
            joint_names=names,
            stiffness=armature * frequency**2,
            damping=4 * armature * frequency,
            armature=armature,
            effort_limit=effort,
            velocity_limit=speed,
        )
        for names, armature, effort, speed in (
            (
                (".*_elbow_joint", ".*_shoulder_(pitch|roll|yaw)_joint", ".*_wrist_roll_joint"),
                armature_5020, 25.0, 37.0,
            ),
            ((".*_hip_(pitch|yaw)_joint", "waist_yaw_joint"), armature_7520_14, 88.0, 32.0),
            ((".*_hip_roll_joint", ".*_knee_joint"), armature_7520_22, 139.0, 20.0),
            ((".*_wrist_(pitch|yaw)_joint",), armature_4010, 5.0, 22.0),
            # Parallel linkages use two 5020 motors per joint.
            (
                ("waist_(pitch|roll)_joint", ".*_ankle_(pitch|roll)_joint"),
                2 * armature_5020, 50.0, 37.0,
            ),
        )
    )


def g1_action_scales(factor: float = 0.25) -> dict[str, float]:
    return {
        pattern: factor * group.effort_limit / group.stiffness
        for group in g1_actuators()
        for pattern in group.joint_names
    }


def g1_action_clamps() -> dict[str, float]:
    """Generous symmetric policy-action bounds for every G1 joint.

    Values are applied before :func:`g1_action_scales`, so they limit numerical
    outliers while still allowing position targets well beyond the nominal pose.
    Wrists receive a wider bound because their small torque-derived scale makes
    the corresponding position offset much smaller than the other joints.
    Shoulder pitch and elbows allow 5, the range the jump-turn action seeds use
    to swing the arms and build spin at takeoff.
    """
    return {
        ".*_elbow_joint": 5.0,
        ".*_shoulder_pitch_joint": 5.0,
        ".*_shoulder_(roll|yaw)_joint": 4.0,
        ".*_wrist_roll_joint": 4.0,
        ".*_hip_(pitch|yaw)_joint": 4.0,
        "waist_yaw_joint": 4.0,
        ".*_hip_roll_joint": 4.0,
        ".*_knee_joint": 4.0,
        ".*_wrist_(pitch|yaw)_joint": 8.0,
        "waist_(pitch|roll)_joint": 4.0,
        ".*_ankle_(pitch|roll)_joint": 4.0,
    }


def assetx_g1() -> RobotConfig:
    """mjlab's 29-DoF G1 with its bent-knee pose and implicit motor gains."""
    bundle = cooked_robot("g1", robot_model_dir())
    return RobotConfig(
        asset=cooked_usd(bundle),
        position=(0.0, 0.0, 0.76),
        joint_position={
            ".*_hip_pitch_joint": -0.312,
            ".*_knee_joint": 0.669,
            ".*_ankle_pitch_joint": -0.363,
            ".*_elbow_joint": 0.6,
            ".*_shoulder_pitch_joint": 0.2,
            "left_shoulder_roll_joint": 0.2,
            "right_shoulder_roll_joint": -0.2,
            ".*_(hip_roll|hip_yaw|ankle_roll|shoulder_yaw|wrist_roll|wrist_pitch|wrist_yaw)_joint": 0.0,
            "waist_(yaw|roll|pitch)_joint": 0.0,
        },
        actuators=g1_actuators(),
        joint_mirror=g1_joint_mirror(),
        body_mirror=g1_body_mirror(),
        self_collision_groups=((r"(left|right)_knee_link",),),
        **legged_foot_contact(r".*_ankle_roll_link"),
    )
