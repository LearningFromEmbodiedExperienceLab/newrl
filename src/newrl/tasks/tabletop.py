"""Passive-object tabletop example."""

from newrl.assets.objects import BoxConfig, CylinderConfig, SphereConfig, TableConfig
from newrl.core.objects import ObjectVariants
from newrl.assets.robots import assetx_g1
from newrl.assets.robots.g1 import g1_action_clamps, g1_action_scales
from newrl.collision import NewtonCollisionConfig
from newrl.core.configs import EnvironmentConfig
from newrl.core.mdp import MDP, History, ObservationGroup, RewardGroup
from newrl.mdp.actions import JointPosition
from newrl.mdp.episode_ends import Timeout
from newrl.mdp.observations import BodyPose
from newrl.mdp.observations import JointPosition as JointPositionObservation
from newrl.mdp.rewards import Survival
from newrl.solver_adapters import SteelSimConfig
from newrl.utils.config import cs


def G1Tabletop(*, history: int = 1) -> EnvironmentConfig:
    """A survival-only example with one passive tabletop object per world."""
    if type(history) is not int or history < 1:
        raise ValueError("Task history must be a positive integer")
    position = JointPositionObservation("robot")
    if history > 1:
        position = History(position, steps=history)
    x, y = 0.85, 0.0
    table = TableConfig(position=(x, y, 0))
    top = table.height
    return EnvironmentConfig(
        reset_graph=True,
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
            actions={"position": JointPosition(scale=g1_action_scales(), clamp=g1_action_clamps())},
            observations={
                "proprio": ObservationGroup({"joint_pos": position}),
                "privileged": ObservationGroup({"object_pose": BodyPose("object")}),
            },
            rewards={"survival": RewardGroup({"survival": Survival(weight=1.0)})},
            truncations={"timeout": Timeout(1000)},
        ),
    )


cs.store("G1Tabletop", G1Tabletop, group="task", factory=True)
