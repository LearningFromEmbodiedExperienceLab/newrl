"""Checkpointed disturbances applied during physics substeps."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

import newton
import torch

from newrl.core.markers import Marker

if TYPE_CHECKING:
    from newrl.core.scene import Scene


class PerturbationConfig(ABC):
    @abstractmethod
    def bind(self, scene: "Scene", name: str) -> "Perturbation":
        """Resolve targets and create runtime buffers for a named source."""


class Perturbation(ABC):
    @abstractmethod
    def reset(self, mask: torch.Tensor, *, restart: bool) -> None:
        """Reset mask-selected rows and their RNG without host synchronization.

        Restart from the seed when there is no prior checkpoint.
        """

    @abstractmethod
    def begin_step(self, state: newton.State) -> None:
        """Prepare the disturbance once per control step, outside graph capture."""

    @abstractmethod
    def apply_substep(self, state: newton.State) -> None:
        """Apply the disturbance after forces are cleared. Must be graph safe."""

    @abstractmethod
    def checkpoint_views(self) -> dict[str, torch.Tensor]:
        """Return stable per-world buffer views for snapshot and in-place restore."""

    def visualizations(
        self, name: str,
    ) -> tuple[tuple[Marker, Callable[[newton.State], torch.Tensor]], ...]:
        """Optionally publish world-space arrow rows to the browser viewer."""
        return ()
