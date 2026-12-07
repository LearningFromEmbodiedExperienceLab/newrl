from pathlib import Path

from assetx import (
    AddDummyBody,
    ApproximateWithCapsule,
    Compose,
    GeomsToBody,
    MujocoAsset,
    NormalizeGeomNames,
    NormalizeJointNames,
    RemoveActuators,
    RemoveSceneSettings,
    RemoveSensors,
    RenameBodies,
)

from newrl.utils.symmetry import mirrored

from ..cooking import cooked_robot, cooked_usd, robot_model_dir
from .config import ActuatorGroup, RobotConfig, legged_foot_contact

MENAGERIE_SPOT = (
    "https://github.com/google-deepmind/mujoco_menagerie/tree/"
    "71f066ad0be9cd271f7ed58c030243ef157af9f4/boston_dynamics_spot"
)
_SPOT_LEGS = ("fl", "fr", "hl", "hr")
_SPOT_ARM_JOINTS = {
    "arm_sh0": -1,
    "arm_sh1": 1,
    "arm_el0": 1,
    "arm_el1": -1,
    "arm_wr0": 1,
    "arm_wr1": -1,
    "arm_f1x": 1,
}
_SPOT_ARM_BODIES = (
    "arm_link_sh0",
    "arm_link_sh1",
    "arm_link_hr0",
    "arm_link_el0",
    "arm_link_el1",
    "arm_link_wr0",
    "arm_link_wr1",
    "arm_link_fngr",
    "grasp_point",
)


def _spot_leg_transforms() -> list:
    return [
        NormalizeGeomNames(),
        NormalizeJointNames(),
        RemoveSensors(names=[".*"]),
        RemoveActuators(names=[".*"]),
        RemoveSceneSettings(),
        RenameBodies({"body": "base_link"}),
        *(GeomsToBody([leg.upper()], f"{leg}_foot", mass=0.05) for leg in _SPOT_LEGS),
        ApproximateWithCapsule(
            [[f"{leg}_uleg_collision0"] for leg in _SPOT_LEGS],
            names=[f"{leg}_uleg_collision0" for leg in _SPOT_LEGS],
            replace=True,
            coverage_quantile=0.95,
            radius_scale=0.6,
        ),
        ApproximateWithCapsule(
            [[f"{leg}_lleg_collision0"] for leg in _SPOT_LEGS],
            names=[f"{leg}_lleg_collision0" for leg in _SPOT_LEGS],
            replace=True,
            coverage_quantile=0.95,
            radius_scale=0.9,
        ),
    ]


def _spot_leg_actuators() -> tuple[ActuatorGroup, ...]:
    return (
        ActuatorGroup(
            joint_names=(".*_hx", ".*_hy"),
            stiffness=60.0,
            damping=1.5,
            armature=0.01,
            effort_limit=45.0,
            velocity_limit=20.0,
            friction=0.01,
        ),
        ActuatorGroup(
            joint_names=(".*_kn",),
            stiffness=60.0,
            damping=1.5,
            armature=0.01,
            effort_limit=90.0,
            velocity_limit=20.0,
            friction=0.01,
        ),
    )


def _spot_leg_joint_mirror() -> dict[str, tuple[str, int]]:
    return mirrored({
        "fl_hx": ("fr_hx", -1),
        "hl_hx": ("hr_hx", -1),
        "fl_hy": ("fr_hy", 1),
        "hl_hy": ("hr_hy", 1),
        "fl_kn": ("fr_kn", 1),
        "hl_kn": ("hr_kn", 1),
    })


def _spot_leg_body_mirror() -> dict[str, tuple[str, int]]:
    return mirrored({
        "base_link": "base_link",
        "fl_hip": "fr_hip",
        "hl_hip": "hr_hip",
        "fl_uleg": "fr_uleg",
        "hl_uleg": "hr_uleg",
        "fl_lleg": "fr_lleg",
        "hl_lleg": "hr_lleg",
        "fl_foot": "fr_foot",
        "hl_foot": "hr_foot",
    })


def build_spot(vendor_dir: Path) -> MujocoAsset:
    return Compose(_spot_leg_transforms()).transform(
        MujocoAsset.from_file(vendor_dir / "spot.xml")
    )


def build_spot_arm(vendor_dir: Path) -> MujocoAsset:
    return Compose(
        [
            *_spot_leg_transforms(),
            ApproximateWithCapsule(
                [["arm_link_hr0_collision0"], ["arm_link_el1_collision0"]],
                names=["arm_link_hr0_collision0", "arm_link_el1_collision0"],
                replace=True,
                coverage_quantile=0.95,
            ),
            AddDummyBody(
                parent_path="arm_link_wr1",
                name="grasp_point",
                pos=(0.18, 0.0, -0.02),
                align_to="world",
                marker_size=0.01,
                rgba=(1.0, 0.0, 0.0, 0.6),
            ),
        ]
    ).transform(MujocoAsset.from_file(vendor_dir / "spot_arm.xml"))


def assetx_spot() -> RobotConfig:
    bundle = cooked_robot("spot", robot_model_dir())
    return RobotConfig(
        asset=cooked_usd(bundle),
        self_collision_groups=((r"(fl|fr|hl|hr)_lleg",),),
        position=(0.0, 0.0, 0.60),
        joint_position={".*_hx": 0.0, ".*_hy": 1.04, ".*_kn": -1.8},
        actuators=_spot_leg_actuators(),
        joint_mirror=_spot_leg_joint_mirror(),
        body_mirror=_spot_leg_body_mirror(),
        **legged_foot_contact(r".*_foot"),
    )


def assetx_spot_arm() -> RobotConfig:
    bundle = cooked_robot("spot_arm", robot_model_dir())
    return RobotConfig(
        asset=cooked_usd(bundle),
        self_collision_groups=((r"(fl|fr|hl|hr)_lleg",),),
        position=(0.0, 0.0, 0.60),
        joint_position={
            ".*_hx": 0.0,
            ".*_hy": 1.04,
            ".*_kn": -1.8,
            "arm_sh0": 0.0,
            "arm_sh1": -1.57,
            "arm_el0": 1.57,
            "arm_el1": 0.0,
            "arm_wr0": 0.0,
            "arm_wr1": 0.0,
            "arm_f1x": -1.57,
        },
        actuators=(
            *_spot_leg_actuators(),
            ActuatorGroup(
                joint_names=("arm_sh0", "arm_sh1", "arm_el0", "arm_el1", "arm_wr0", "arm_wr1"),
                stiffness=60.0,
                damping=2.0,
                armature=0.01,
                effort_limit=60.0,
                velocity_limit=10.0,
                friction=0.01,
            ),
            ActuatorGroup(
                joint_names=("arm_f1x",),
                stiffness=20.0,
                damping=0.5,
                armature=0.01,
                effort_limit=15.0,
                velocity_limit=10.0,
                friction=0.01,
            ),
        ),
        joint_mirror=mirrored({
            **_spot_leg_joint_mirror(),
            **{name: (name, sign) for name, sign in _SPOT_ARM_JOINTS.items()},
        }),
        body_mirror=mirrored({
            **_spot_leg_body_mirror(),
            **{name: name for name in _SPOT_ARM_BODIES},
        }),
        **legged_foot_contact(r".*_foot"),
    )
