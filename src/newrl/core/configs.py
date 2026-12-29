"""Scene and simulation configuration for the batched environment."""

from collections.abc import Callable
from dataclasses import dataclass, field

import newton

from newrl.core.mechanisms import MechanismConfig
from newrl.core.objects import ObjectConfig, ObjectVariants
from newrl.core.robots import RobotConfig
from newrl.collision import CollisionConfig, NewtonCollisionConfig
from newrl.core.mdp import MDP
from newrl.randomization import DomainRandomizationConfig
from newrl.core.sensors import SensorConfig
from newrl.solver_adapters import MujocoSimConfig, SteelSimConfig
from newrl.terrains import PlaneTerrainConfig
from newrl.core.terrain import TerrainConfig


@dataclass
class EnvironmentConfig:
    num_envs: int = 1
    device: str = "cuda:0"
    sim_dt: float = 0.005
    substeps: int = 4
    solver: MujocoSimConfig | SteelSimConfig = field(default_factory=MujocoSimConfig)
    graph_capture: bool = True
    reset_graph: bool = False
    compile_mdp: bool = True
    deterministic: bool = False
    terrain: TerrainConfig | str | Callable[[newton.ModelBuilder], None] = field(
        default_factory=PlaneTerrainConfig
    )
    robots: dict[str, Callable[[], RobotConfig]] = field(
        default_factory=dict, metadata={"item_preset_group": "robot"}
    )
    objects: dict[str, ObjectConfig | ObjectVariants] = field(default_factory=dict)
    # Shared across all geometry variants of the named object.
    object_mechanisms: dict[str, tuple[MechanismConfig, ...]] = field(default_factory=dict)
    object_seed: int = 0
    mdp: MDP = field(default_factory=MDP)
    output_physical_fields: tuple[tuple[str, str], ...] = ()
    output_mdp_fields: tuple[str, ...] = ()
    name: str = "custom"
    # Contact detection backend; select a preset with task.collision=newton|mujoco|newrl|box_bvh|terrain_grid.
    collision: CollisionConfig = field(default_factory=NewtonCollisionConfig)
    sensors: dict[str, SensorConfig] = field(default_factory=dict)
    randomization: DomainRandomizationConfig | None = None
