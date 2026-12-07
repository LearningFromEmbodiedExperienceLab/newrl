"""Scene and simulation configuration for the batched environment."""

from collections.abc import Callable
from dataclasses import dataclass, field

import newton

from .assets.objects import ObjectConfig, ObjectVariants
from .assets.robots import RobotConfig
from .collision import CollisionConfig, NewtonCollisionConfig
from .mdp.base import MDP
from .perturbations import PerturbationConfig
from .randomization import DomainRandomizationConfig
from .sensors import SensorConfig
from .solver_adapters import MujocoSimConfig, SteelSimConfig
from .terrains import PlaneTerrainConfig, TerrainConfig


@dataclass
class EnvironmentConfig:
    num_envs: int = 1
    device: str = "cuda:0"
    sim_dt: float = 0.005
    substeps: int = 4
    solver: MujocoSimConfig | SteelSimConfig = field(default_factory=MujocoSimConfig)
    graph_capture: bool = True
    compile_mdp: bool = False
    deterministic: bool = False
    terrain: TerrainConfig | str | Callable[[newton.ModelBuilder], None] = field(
        default_factory=PlaneTerrainConfig
    )
    robots: dict[str, Callable[[], RobotConfig]] = field(
        default_factory=dict, metadata={"item_preset_group": "robot"}
    )
    objects: dict[str, ObjectConfig | ObjectVariants] = field(default_factory=dict)
    object_seed: int = 0
    mdp: MDP = field(default_factory=MDP)
    output_physical_fields: tuple[tuple[str, str], ...] = ()
    output_mdp_fields: tuple[str, ...] = ()
    name: str = "custom"
    # Contact detection backend; select a preset with task.collision=newton|mujoco|newrl.
    collision: CollisionConfig = field(default_factory=NewtonCollisionConfig)
    sensors: dict[str, SensorConfig] = field(default_factory=dict)
    randomization: DomainRandomizationConfig | None = None
    perturbations: dict[str, PerturbationConfig] = field(default_factory=dict)
