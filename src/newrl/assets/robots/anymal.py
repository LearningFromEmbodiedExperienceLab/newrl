from pathlib import Path

import newton
import yaml

from newrl.utils.symmetry import mirrored

from newrl.core.robots import RobotConfig, legged_foot_contact


def newton_anymal_c() -> RobotConfig:
    asset = Path(newton.utils.download_asset("anybotics_anymal_c"))
    with (asset / "rl_policies" / "anymal.yaml").open() as file:
        cfg = yaml.safe_load(file)
    return RobotConfig(
        asset=asset / "usd" / "anymal_c.usda",
        self_collision_groups=((r"(LF|LH|RF|RH)_SHANK",),),
        position=(0.0, 0.0, 0.76),
        joint_position=tuple(cfg["mjw_joint_pos"]),
        stiffness=tuple(cfg["mjw_joint_stiffness"]),
        damping=tuple(cfg["mjw_joint_damping"]),
        armature=tuple(cfg["mjw_joint_armature"]),
        joint_mirror=mirrored({
            "LF_HAA": ("RF_HAA", -1),
            "LF_HFE": ("RF_HFE", 1),
            "LF_KFE": ("RF_KFE", 1),
            "LH_HAA": ("RH_HAA", -1),
            "LH_HFE": ("RH_HFE", 1),
            "LH_KFE": ("RH_KFE", 1),
        }),
        body_mirror=mirrored({
            "base": "base",
            "LF_FOOT": "RF_FOOT",
            "LH_FOOT": "RH_FOOT",
        }),
        **legged_foot_contact(r".*_FOOT"),
    )
