import math
import newton
import trimesh
from dataclasses import replace
from pathlib import Path

from assetx import (
    Compose,
    EditBodies,
    MujocoAsset,
    NormalizeGeomNames,
    NormalizeJointNames,
    RemoveActuators,
    RemoveSceneSettings,
    RemoveSensors,
)

from ..cooking import cooked_robot, cooked_usd, robot_model_dir
from .config import ActuatorGroup, RobotConfig


MJLAB_G1 = (
    "https://github.com/mujocolab/mjlab/tree/"
    "1f48001802bd89257537c2dc16979d41b9686e86/"
    "src/mjlab/asset_zoo/robots/unitree_g1/xmls"
)


def build_g1(vendor_dir: Path) -> MujocoAsset:
    return Compose([
        NormalizeGeomNames(),
        NormalizeJointNames(),
        RemoveSensors(names=[".*"]),
        RemoveActuators(names=[".*"]),
        RemoveSceneSettings(),
        # RobotConfig.position owns the root placement.
        EditBodies("pelvis", pos=[0.0, 0.0, 0.0]),
    ]).transform(MujocoAsset.from_file(vendor_dir / "g1.xml"))


def assetx_g1() -> RobotConfig:
    """mjlab's 29-DoF G1 with its bent-knee pose and implicit motor gains."""
    bundle = cooked_robot("g1", robot_model_dir())
    return _g1_config(cooked_usd(bundle))


def _g1_config(asset: Path) -> RobotConfig:
    # Reflected motor inertias from mjlab's unitree_g1/g1_constants.py.
    armature_5020 = 0.139e-4 * ((1 + 46 / 18) * 4.5) ** 2 + 0.017e-4 * 4.5**2 + 0.169e-4
    armature_7520_14 = (
        0.489e-4 * (4.5 * (1 + 48 / 22)) ** 2
        + 0.098e-4 * (1 + 48 / 22)**2 + 0.533e-4
    )
    armature_7520_22 = 0.489e-4 * (4.5 * 5)**2 + 0.109e-4 * 5**2 + 0.738e-4
    armature_4010 = 0.068e-4 * (5 * 5)**2
    frequency = 10 * 2 * math.pi
    actuators = tuple(
        ActuatorGroup(
            names,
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
    return RobotConfig(
        asset=asset,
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
        actuators=actuators,
        action_scale={
            pattern: 0.25 * group.effort_limit / group.stiffness
            for group in actuators
            for pattern in group.joint_names
        },
    )


def g1_weave_robot() -> RobotConfig:
    """G1 Inspire USD bundled with NewRL, without object assets."""
    base = _g1_config(Path(__file__).with_name("g1_inspire_flattened.usd"))
    drivers = ("[LR]_(index|middle|ring|pinky)_proximal_joint", "[LR]_thumb_proximal_(yaw|pitch)_joint")
    passive = ("[LR]_(index|middle|ring|pinky)_intermediate_joint", "[LR]_thumb_(intermediate|distal)_joint")
    return replace(
        base,
        joint_position={**base.joint_position, "[LR]_.*_joint": 0.0},
        action_scale={**base.action_scale, "[LR]_.*_joint": 0.4},
        actuators=(*base.actuators,
                   ActuatorGroup(drivers, 5.0, 0.5, 0.001, effort_limit=1.0, friction=0.01),
                   ActuatorGroup(passive, 0.0, 0.0, 0.001, effort_limit=1.0, friction=0.01)),
    )

class HOIRobotConfig(RobotConfig):
    def build(self):
        b = super().build()
        original = len(b.shape_body)
        finger_shapes = []
        for i in range(original):
            name = b.body_label[b.shape_body[i]].rsplit("/", 1)[-1]
            if not name.startswith(("L_", "R_")) or b.shape_type[i] != newton.GeoType.MESH:
                continue
            if "/visuals/" not in b.shape_label[i]:
                continue
            mesh = b.shape_source[i]
            hull = trimesh.Trimesh(mesh.vertices, mesh.indices.reshape(-1, 3), process=False).convex_hull
            shape = b.add_shape_convex_hull(b.shape_body[i], xform=b.shape_transform[i],
                    scale=b.shape_scale[i], mesh=newton.Mesh(hull.vertices, hull.faces.flatten()),
                    cfg=replace(b.default_shape_cfg, density=0.0, mu=1.0,
                                friction_mode=newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING,
                                is_visible=False))
            finger_shapes.append(shape)
        # Preserve the robot asset's disabled self-collision for the added hulls.
        for shape in finger_shapes:
            for other in range(shape):
                if b.shape_flags[other] & int(newton.ShapeFlags.COLLIDE_SHAPES):
                    b.add_shape_collision_filter_pair(other, shape)
        return b


def g1_weave_hoi_robot():
    return HOIRobotConfig(**vars(g1_weave_robot()))
