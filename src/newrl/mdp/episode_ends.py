from tensordict import TensorDict

import torch
from dataclasses import dataclass, replace
from typing import ClassVar, Self, TYPE_CHECKING

from newrl.utils.config import runtime_field

from .observations import BodyHeight

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass(frozen=True)
class Timeout:
    steps: int
    physical_fields: ClassVar[frozenset] = frozenset()

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return mdp_state["episode_step"] >= self.steps


@dataclass(frozen=True)
class HeightTermination:
    height: BodyHeight
    min_height: float = 0.35

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return self.height.physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        return replace(self, height=self.height._initialize(scene))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        height = physical_state[self.height.entity, "body_pose_w"].index_select(
            1, self.height._indices
        )[..., 2]
        return height[:, :1] - mdp_state.get("spawn_height", 0.0) < self.min_height


@dataclass(frozen=True)
class TiltTermination:
    """End the episode when one body's upright cosine falls below ``min_upright_cosine``.

    Reads ``projected_gravity`` from the physical snapshot. ``-gravity_z`` is 1
    when the body is upright and 0 at 90°. Observation noise is not applied.
    """

    entity: str
    body: str
    min_upright_cosine: float = 0.5
    _index: torch.Tensor | None = runtime_field()

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "projected_gravity")})

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        entity = scene.entities[self.entity]
        selected, labels = entity.find_bodies(self.body)
        if len(selected) != 1:
            raise ValueError(f"Tilt termination requires one body, {self.body!r} matched {labels}")
        index = torch.tensor(selected, device=entity.body_indices.device, dtype=torch.long)
        return replace(self, _index=index)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        gravity = physical_state[self.entity, "projected_gravity"].index_select(-2, self._index)
        return -gravity[..., 2] < self.min_upright_cosine


@dataclass(frozen=True)
class IllegalContact:
    """End an episode when any configured body is loaded."""

    sensor: str

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.sensor, "loaded")})

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        return self

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return physical_state[self.sensor, "loaded"].any(dim=-1, keepdim=True)
