"""Read-only visualization inputs and marker sampling API."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, Self, TYPE_CHECKING

from .markers import Marker, RobotGhost

if TYPE_CHECKING:
    from tensordict import TensorDict
    from torch import Tensor
    from newrl.core.scene import Scene


# Reserved root key under which a learner publishes marker inputs from ``act``.
VISUALIZATION_INPUTS = "visualization"


class TaskVisualization(Protocol):
    """Sample world-space marker data from read-only task and sensor state."""

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]: ...

    @property
    def mdp_fields(self) -> tuple[str, ...]: ...

    @property
    def input_fields(self) -> tuple[str, ...]:
        """Fields the learner publishes under ``visualization`` in ``act``.

        A term declaring these draws policy-side quantities, such as a state
        estimate, which no environment read can supply. It is skipped until the
        first decision has been published.
        """
        ...

    @property
    def section(self) -> str:
        """Markers-panel subsection. Sensors, Task, Estimators, or Scene."""
        return "Task"

    @property
    def markers(self) -> tuple[Marker | RobotGhost, ...]: ...

    def _initialize(self, scene: Scene) -> Self: ...

    def sample(
        self, physical_state: TensorDict, mdp_state: TensorDict, inputs: TensorDict | None
    ) -> Mapping[str, Tensor | tuple[Tensor, Tensor]]:
        """Return arrow rows, point positions and validity, or ghost body poses.

        A trajectory marker takes the current position ``[num_worlds, 3]`` and a
        restart flag ``[num_worlds]`` that begins a new trail at that position,
        such as on an episode reset. The playback keeps the history. A Bézier
        marker takes control points ``[num_worlds, curves, degree + 1, 3]`` and
        validity ``[num_worlds, curves]``.
        """
        ...
