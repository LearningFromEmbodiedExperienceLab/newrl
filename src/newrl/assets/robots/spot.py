from dataclasses import replace
from math import pi
from pathlib import Path
from typing import override

import mujoco
import numpy as np

from assetx import (
    AddSite,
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
    Transform,
)

from newrl.sensors import CameraConfig
from newrl.utils.symmetry import mirrored

from ..cooking import cooked_robot, cooked_usd, robot_model_dir
from newrl.core.robots import ActuatorGroup, RobotConfig, legged_foot_contact

MENAGERIE_SPOT = (
    "https://github.com/google-deepmind/mujoco_menagerie/tree/"
    "71f066ad0be9cd271f7ed58c030243ef157af9f4/boston_dynamics_spot"
)
_SPOT_LEGS = ("fl", "fr", "hl", "hr")
# Body inertials (mass [kg], COM, full inertia ixx iyy izz ixy ixz iyz) from judo's
# spot_primitive model, which Sumo plans with. The menagerie model weighs 50.5 kg
# without the arm (base alone 32.9 kg); these total 31.6 kg, matching the robot.
# Its body frames match the menagerie's, so the values transfer directly.
_JUDO_INERTIALS = {
    "base_link": (16.70765207, (0.0, 0.0, -0.00496172), (0.081543792, 0.549231154, 0.569454373, 0.0, 0.0, 0.0)),
    "fl_hip": (1.13688339, (-0.01586739, 0.00855842, 9.03e-06), (0.00122166, 0.00158957, 0.00172903, -0.00017754, 4.3e-07, -4.9e-07)),
    "fl_uleg": (2.25620359, (0.00214442, -0.01110184, -0.07881204), (0.02692501, 0.02583907, 0.00318737, -8.782e-05, 0.00054873, 0.00207146)),
    "fl_lleg": (0.33, (0.0059736, 0.0, -0.17466427), (0.00701356, 0.00709946, 0.00014529, 0.0, 6.6e-05, 0.0)),
    "fr_hip": (1.13688339, (-0.01586739, -0.00855842, 9.03e-06), (0.00122166, 0.00158957, 0.00172903, 0.00017754, 4.3e-07, 4.9e-07)),
    "fr_uleg": (2.25620359, (0.00214442, 0.01110184, -0.07881204), (0.02692501, 0.02583907, 0.00318737, 8.782e-05, 0.00054873, -0.00207146)),
    "fr_lleg": (0.33, (0.0059736, 0.0, -0.17466427), (0.00701356, 0.00709946, 0.00014529, 0.0, 6.6e-05, 0.0)),
    "hl_hip": (1.13688339, (0.01586739, 0.00855842, 9.03e-06), (0.00122166, 0.00158957, 0.00172903, 0.00017754, -4.3e-07, -4.9e-07)),
    "hl_uleg": (2.25620359, (0.00214442, -0.01110184, -0.07881204), (0.02692501, 0.02583907, 0.00318737, -8.782e-05, 0.00054873, 0.00207146)),
    "hl_lleg": (0.33, (0.0059736, 0.0, -0.17466427), (0.00701356, 0.00709946, 0.00014529, 0.0, 6.6e-05, 0.0)),
    "hr_hip": (1.13688339, (0.01586739, -0.00855842, 9.03e-06), (0.00122166, 0.00158957, 0.00172903, -0.00017754, -4.3e-07, 4.9e-07)),
    "hr_uleg": (2.25620359, (0.00214442, 0.01110184, -0.07881204), (0.02692501, 0.02583907, 0.00318737, 8.782e-05, 0.00054873, -0.00207146)),
    "hr_lleg": (0.33, (0.0059736, 0.0, -0.17466427), (0.00701356, 0.00709946, 0.00014529, 0.0, 6.6e-05, 0.0)),
}
_JUDO_ARM_INERTIALS = {
    "arm_link_sh0": (1.904699, (-0.008399, 0.000272, -0.024603), (0.008896, 0.004922, 0.007303, 5e-06, -0.000193, 3.3e-05)),
    "arm_link_sh1": (1.85701942, (0.08084909, -0.00167243, 0.00045644), (0.00261526, 0.02703868, 0.02819929, -0.00040406, 0.00010019, 5.47e-06)),
    "arm_link_el0": (0.94831958, (0.04476621, -0.0027113, 0.04991363), (0.00175909, 0.00269233, 0.00202854, 6.087e-05, 0.0009238, 5.217e-05)),
    "arm_link_el1": (1.0175482, (-0.16867073, -0.01616121, 1.149e-05), (0.0011771, 0.01649389, 0.01689901, -0.00260549, 1.56e-06, -2.87e-06)),
    "arm_link_wr0": (0.5826374, (0.00952465, -0.01144406, 1.86e-06), (0.00046738, 0.00044968, 0.00053616, 6.957e-05, 4e-07, 1.6e-07)),
    "arm_link_wr1": (0.93335298, (0.09751283, 9.265e-05, -0.01120523), (0.00098836, 0.00197018, 0.00165791, -1.26e-06, -0.00036919, -7.4e-07)),
    "arm_link_fngr": (0.22383315, (0.03565178, 0.000672, -0.01227516), (0.00025226, 0.00048453, 0.00059145, -5.36e-06, -0.00015067, 1.84e-06)),
}


class _SetInertials(Transform):
    """Replace named bodies' inertials; full inertia tensors are stored in principal axes."""

    def __init__(self, inertials: dict) -> None:
        self.inertials = inertials

    @override
    def transform(self, asset: MujocoAsset) -> MujocoAsset:
        spec = asset.spec.copy()
        for name, (mass, com, (ixx, iyy, izz, ixy, ixz, iyz)) in self.inertials.items():
            body = spec.body(name)
            if body is None:
                raise ValueError(f"No body {name!r} to set inertials on")
            values, axes = np.linalg.eigh(np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]))
            if np.linalg.det(axes) < 0:
                axes[:, 0] *= -1
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, axes.flatten())
            body.mass, body.ipos, body.inertia, body.iquat = mass, com, values, quat
            body.explicitinertial = True
        return replace(asset, spec=spec)

class _SetJointRange(Transform):
    """Replace one joint's position limits [rad]."""

    def __init__(self, joint: str, lower: float, upper: float) -> None:
        self.joint, self.limits = joint, (lower, upper)

    @override
    def transform(self, asset: MujocoAsset) -> MujocoAsset:
        spec = asset.spec.copy()
        joint = spec.joint(self.joint)
        if joint is None:
            raise ValueError(f"No joint {self.joint!r} to set limits on")
        joint.range = self.limits
        return replace(asset, spec=spec)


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
)


def _spot_leg_transforms() -> list:
    return [
        NormalizeGeomNames(),
        NormalizeJointNames(),
        RemoveSensors(names=[".*"]),
        RemoveActuators(names=[".*"]),
        RemoveSceneSettings(),
        RenameBodies({"body": "base_link"}),
        _SetInertials(_JUDO_INERTIALS),
        # The menagerie stops this hip 0.05 rad short of the other three and of judo.
        _SetJointRange("fr_hy", -0.898845, 2.29511),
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


# Gains and torque limits follow the RL locomotion policy on Spot hardware, as
# used by Sumo (rai-opensource/sumo, sumo/tasks/spot/spot_constants.py).
_SPOT_LEG_POSITION = {"(fl|hl)_hx": 0.12, "(fr|hr)_hx": -0.12, ".*_hy": 0.72, ".*_kn": -1.45}
# Sumo's unstowed arm with the gripper closed; open is -1.54.
_SPOT_ARM_POSITION = {
    "arm_sh0": 0.0, "arm_sh1": -0.9, "arm_el0": 1.8, "arm_el1": 0.0,
    "arm_wr0": -0.9, "arm_wr1": 0.0, "arm_f1x": 0.0,
}


def _spot_leg_actuators() -> tuple[ActuatorGroup, ...]:
    return (
        ActuatorGroup(
            joint_names=(".*_hx", ".*_hy"),
            stiffness=75.0,
            damping=1.5,
            armature=0.01,
            effort_limit=45.0,
            velocity_limit=20.0,
            friction=0.01,
        ),
        ActuatorGroup(
            joint_names=(".*_kn",),
            stiffness=75.0,
            damping=1.5,
            armature=0.01,
            effort_limit=60.0,
            velocity_limit=20.0,
            friction=0.01,
        ),
    )


def _spot_arm_actuators(damping: float = 2.0) -> tuple[ActuatorGroup, ...]:
    """Arm joint drives; ``damping`` applies to the six arm joints, not the gripper."""
    return tuple(
        ActuatorGroup(
            joint_names=(joint,), stiffness=stiffness, damping=joint_damping, armature=0.01,
            effort_limit=effort, velocity_limit=10.0, friction=0.01,
        )
        for joint, stiffness, joint_damping, effort in (
            ("arm_sh0", 120.0, damping, 90.9),
            ("arm_sh1", 120.0, damping, 181.8),
            ("arm_el0", 120.0, damping, 90.9),
            ("arm_el1", 100.0, damping, 30.3),
            ("arm_wr0", 100.0, damping, 30.3),
            ("arm_wr1", 100.0, damping, 30.3),
            ("arm_f1x", 16.0, 0.32, 15.32),
        )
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
            AddSite(
                body_path="arm_link_wr1",
                name="grasp_point",
                pos=(0.18, 0.0, -0.02),
                size=(0.01, 0.01, 0.01),
                rgba=(1.0, 0.0, 0.0, 0.6),
            ),
            _SetInertials(_JUDO_ARM_INERTIALS),
        ]
    ).transform(MujocoAsset.from_file(vendor_dir / "spot_arm.xml"))


SPOT_CAMERA_RATE_HZ = 10.0
"""Capture rate of Spot's cameras. The controller runs at 50 Hz, so a camera
this slow renders on one control step in five and holds its frame between
captures, which is both the cost of vision and the size of what it records."""


def spot_cameras(
    outputs: tuple[str, ...],
    *,
    width: int = 128,
    height: int = 96,
    control_hz: float = 50.0,
) -> dict[str, CameraConfig]:
    """Spot's head and wrist cameras, or nothing for an empty ``outputs``.

    The head sits just above and ahead of the body looking slightly down, so
    the horizon stays in frame and a door or a chair ahead fills the middle;
    mounted lower it sees mostly its own front legs and the ground. The wrist
    camera sits above the palm, pitched toward the grasp line, so the jaws
    frame the view and what the gripper is reaching for stays between them.
    Both mounts were placed against rendered frames of a walking and reaching
    robot. ``outputs`` selects RGB, depth or both; both come from one ray
    trace, which costs about as much as either alone.
    """
    if not outputs:
        return {}
    interval = max(1, round(control_hz / SPOT_CAMERA_RATE_HZ))
    common = dict(entity="robot", width=width, height=height,
                  update_every=interval, outputs=outputs)
    return {
        "head": CameraConfig(body="base_link", pos=(0.35, 0.0, 0.16), rpy=(0.0, 0.15, 0.0),
                             fov_y=pi / 2.5, max_depth=8.0, **common),
        "wrist": CameraConfig(body="arm_link_wr1", pos=(0.10, 0.0, 0.11), rpy=(0.0, 0.45, 0.0),
                              fov_y=pi / 2.5, max_depth=4.0, **common),
    }


def assetx_spot() -> RobotConfig:
    bundle = cooked_robot("spot", robot_model_dir())
    return RobotConfig(
        asset=cooked_usd(bundle),
        self_collision_groups=((r"(fl|fr|hl|hr)_lleg",),),
        position=(0.0, 0.0, 0.60),
        joint_position=_SPOT_LEG_POSITION,
        actuators=_spot_leg_actuators(),
        joint_mirror=_spot_leg_joint_mirror(),
        body_mirror=_spot_leg_body_mirror(),
        **legged_foot_contact(r".*_foot"),
    )


def assetx_spot_arm(*, arm_collision: bool = False, arm_damping: float = 2.0) -> RobotConfig:
    """Spot with arm. Locomotion drops arm/EEF collision; manipulation keeps it."""
    bundle = cooked_robot("spot_arm", robot_model_dir())
    return RobotConfig(
        asset=cooked_usd(bundle),
        self_collision_groups=((r"(fl|fr|hl|hr)_lleg",),),
        no_collision_bodies=() if arm_collision else r"arm_.*",
        position=(0.0, 0.0, 0.60),
        joint_position={**_SPOT_LEG_POSITION, **_SPOT_ARM_POSITION},
        actuators=(*_spot_leg_actuators(), *_spot_arm_actuators(arm_damping)),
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


def assetx_spot_arm_collision() -> RobotConfig:
    return assetx_spot_arm(arm_collision=True)


def assetx_spot_arm_manipulation() -> RobotConfig:
    """Spot with arm collision and near-critically damped arm joints.

    The default arm damping leaves the joints ringing at a damping ratio near
    0.1, so the gripper wiggles under gait and target changes. Damping 6
    halves that while still letting the gripper follow a moving target: the
    drive spends ``damping * velocity`` of its torque on tracking, so stiffer
    damping buys steadiness with lag, and past about 10 a reaching gripper
    falls centimeters behind. The SpotArmLoco controller, trained with the
    default, keeps its balance with this arm.
    """
    return assetx_spot_arm(arm_collision=True, arm_damping=6.0)
