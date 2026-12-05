"""Passive-object tabletop example."""

from newrl.assets.objects import BoxConfig, CylinderConfig, ObjectVariants, SphereConfig, TableConfig
from newrl.assets.robots import assetx_g1
from newrl.collision import NewtonCollisionConfig
from newrl.configs import EnvironmentConfig
from newrl.mdp.base import MDP, ObservationGroup, RewardGroup
from newrl.mdp.episode_ends import Timeout
from newrl.mdp.observations import BodyPose
from newrl.mdp.rewards import Survival
from newrl.solver_adapters import SteelSimConfig
from newrl.utils.config import cs
from .common import g1_actions, joint_observation


def G1Tabletop(*, history: int = 1) -> EnvironmentConfig:
    """A survival-only example with one passive tabletop object per world."""
    x, y = 0.85, 0.0
    table = TableConfig(position=(x, y, 0))
    top = table.height
    return EnvironmentConfig(
        name="G1Tabletop",
        num_envs=4,
        # Full-body contacts can exhaust the default constraint row capacity.
        solver=SteelSimConfig(articulation_constraint_max=512),
        collision=NewtonCollisionConfig(),
        robots={"robot": assetx_g1},
        objects={
            "table": table,
            "object": ObjectVariants((
                BoxConfig(half_extents=(0.09, 0.06, 0.04), position=(x, y, top + 0.04)),
                SphereConfig(radius=0.065, position=(x, y, top + 0.065)),
                CylinderConfig(radius=0.05, half_height=0.10, position=(x, y, top + 0.10)),
            )),
        },
        mdp=MDP(
            actions=g1_actions(),
            observations={
                "proprio": ObservationGroup({"joint_pos": joint_observation("joint_pos", history)}),
                "privileged": ObservationGroup({"object_pose": BodyPose("object")}),
            },
            rewards={"survival": RewardGroup({"survival": Survival(weight=1.0)})},
            truncations={"timeout": Timeout(1000)},
        ),
    )


cs.store("G1Tabletop", G1Tabletop, group="task", factory=True)
