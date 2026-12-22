from pathlib import Path

from assetx import (
    Compose,
    GeomsToBody,
    MujocoAsset,
    NormalizeGeomNames,
    NormalizeJointNames,
    RemoveActuators,
    RemoveSceneSettings,
    RemoveSensors,
    ReplaceCylinderWithCapsule,
)

from newrl.utils.symmetry import mirrored

from ..cooking import cooked_robot, cooked_usd, robot_model_dir
from newrl.core.robots import ActuatorGroup, RobotConfig, legged_foot_contact


UNITREE_A2 = (
    "https://github.com/unitreerobotics/unitree_ros/tree/"
    "37e8cf528f1e2bded0cd615b63b7b66b6881b3cc/robots/a2_description"
)


_A2_FEET = (
    ("FL", "FL_calf_collision4", "FL_calf_visual1"),
    ("FR", "FR_calf_collision4", "FR_calf_visual1"),
    ("RL", "RL_calf_collision4", "RL_calf_visual1"),
    ("RR", "RR_calf_collision4", "RR_calf_visual1"),
)


def build_a2(vendor_dir: Path) -> MujocoAsset:
    return Compose(
        [
            NormalizeGeomNames(),
            NormalizeJointNames(),
            RemoveSensors(names=[".*"]),
            RemoveActuators(names=[".*"]),
            RemoveSceneSettings(),
            *(
                GeomsToBody([collision, visual], f"{prefix}_foot", mass=0.05)
                for prefix, collision, visual in _A2_FEET
            ),
            ReplaceCylinderWithCapsule(),
        ]
    ).transform(MujocoAsset.from_file(vendor_dir / "a2.xml"))


def assetx_a2() -> RobotConfig:
    # Simulation PD gains and stance. Effort and speed limits follow the MJCF and URDF.
    bundle = cooked_robot("a2", robot_model_dir())
    return RobotConfig(
        asset=cooked_usd(bundle),
        self_collision_groups=((r"(FL|FR|RL|RR)_calf",),),
        position=(0.0, 0.0, 0.55),
        joint_position={
            ".*L_hip_joint": 0.05,
            ".*R_hip_joint": -0.05,
            "F[LR]_thigh_joint": 0.7,
            "R[LR]_thigh_joint": 0.8,
            ".*_calf_joint": -1.5,
        },
        actuators=(
            ActuatorGroup(
                joint_names=(".*_hip_joint", ".*_thigh_joint"),
                stiffness=160.0, damping=4.0, armature=0.03,
                effort_limit=120.0, velocity_limit=22.0, friction=1.0,
            ),
            ActuatorGroup(
                joint_names=(".*_calf_joint",),
                stiffness=160.0, damping=5.0, armature=0.03,
                effort_limit=180.0, velocity_limit=14.6667, friction=3.0,
            ),
        ),
        joint_mirror=mirrored({
            "FL_hip_joint": ("FR_hip_joint", -1),
            "FL_thigh_joint": ("FR_thigh_joint", 1),
            "FL_calf_joint": ("FR_calf_joint", 1),
            "RL_hip_joint": ("RR_hip_joint", -1),
            "RL_thigh_joint": ("RR_thigh_joint", 1),
            "RL_calf_joint": ("RR_calf_joint", 1),
        }),
        body_mirror=mirrored({
            "base_link": "base_link",
            "FL_foot": "FR_foot",
            "RL_foot": "RR_foot",
        }),
        **legged_foot_contact(r".*_foot"),
    )
