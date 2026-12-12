from typing import override
from dataclasses import replace
from pathlib import Path

import mujoco
from assetx import (
    Compose,
    MujocoAsset,
    NormalizeGeomNames,
    NormalizeJointNames,
    RemoveActuators,
    RemoveGeoms,
    RemoveSceneSettings,
    RemoveSensors,
    Transform,
)

from newrl.utils.symmetry import mirrored

from ..cooking import cooked_robot, cooked_usd, robot_model_dir
from newrl.core.robots import ActuatorGroup, RobotConfig, RoundedWheel, legged_foot_contact


DEEP_M20S = (
    "https://github.com/DeepRoboticsLab/deep_robotics_model/tree/"
    "a547a0289deb7cda23578b252b4d54debfdcec19/M20S/mjcf"
)


class _RemoveUnnamedSensors(Transform):
    @override
    def transform(self, asset: MujocoAsset) -> MujocoAsset:
        spec = asset.spec.copy()
        for sensor in list(spec.sensors):
            if not sensor.name:
                spec.delete(sensor)
        spec.compile()
        return replace(asset, spec=spec)


class _M20SCapsules(Transform):
    @override
    def transform(self, asset: MujocoAsset) -> MujocoAsset:
        spec = asset.spec.copy()
        for geom in spec.geoms:
            if geom.type == mujoco.mjtGeom.mjGEOM_CYLINDER and "_wheel" not in geom.name:
                geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        return replace(asset, spec=spec)


def build_m20s(vendor_dir: Path) -> MujocoAsset:
    return Compose([
        NormalizeGeomNames(),
        NormalizeJointNames(),
        RemoveSensors(names=[".*"]),
        _RemoveUnnamedSensors(),
        RemoveActuators(names=[".*"]),
        RemoveSceneSettings(),
        RemoveGeoms(["floor"]),
        _M20SCapsules(),
    ]).transform(MujocoAsset.from_file(vendor_dir / "M20S.xml"))


def assetx_m20s() -> RobotConfig:
    bundle = cooked_robot("m20s", robot_model_dir())
    return RobotConfig(
        asset=cooked_usd(bundle),
        self_collision_groups=((r"(fl|fr|hl|hr)_knee",),),
        wheels=(RoundedWheel((".*_wheel",), 0.090, 0.027),),
        position=(0.0, 0.0, 0.55),
        joint_position={
            ".*_hipx_joint": 0.0,
            "(fl|fr)_hipy_joint": 0.7,
            "(hl|hr)_hipy_joint": -0.7,
            "(fl|fr)_knee_joint": -1.4,
            "(hl|hr)_knee_joint": 1.4,
            ".*_wheel_joint": 0.0,
        },
        actuators=(
            ActuatorGroup(
                joint_names=(".*_(hipx|hipy|knee)_joint",),
                stiffness=60.0,
                damping=1.5,
                armature=0.02,
                effort_limit=60.0,
                velocity_limit=20.0,
                friction=0.01,
            ),
            ActuatorGroup(
                joint_names=(".*_wheel_joint",),
                stiffness=0.0,
                damping=1.5,
                armature=0.01,
                effort_limit=28.5,
                velocity_limit=30.0,
                friction=0.01,
            ),
        ),
        joint_mirror=mirrored({
            "fl_hipx_joint": ("fr_hipx_joint", -1),
            "fl_hipy_joint": ("fr_hipy_joint", 1),
            "fl_knee_joint": ("fr_knee_joint", 1),
            "fl_wheel_joint": ("fr_wheel_joint", 1),
            "hl_hipx_joint": ("hr_hipx_joint", -1),
            "hl_hipy_joint": ("hr_hipy_joint", 1),
            "hl_knee_joint": ("hr_knee_joint", 1),
            "hl_wheel_joint": ("hr_wheel_joint", 1),
        }),
        body_mirror=mirrored({
            "base_link": "base_link",
            "fl_wheel": "fr_wheel",
            "hl_wheel": "hr_wheel",
        }),
        **legged_foot_contact(r".*_wheel"),
    )
