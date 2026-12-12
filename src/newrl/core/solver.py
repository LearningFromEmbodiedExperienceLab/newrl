"""Solver lifecycle and checkpoint contract."""

from types import SimpleNamespace
from typing import Protocol

import newton
import torch


class SolverAdapter(Protocol):
    solver: object
    contacts: newton.Contacts | None
    observables: newton.solvers.SolverMuJoCo.Observables | SimpleNamespace | None
    contact_observables: newton.solvers.SolverMuJoCo.Observables | newton.solvers.SolverSteel.Observables | None

    def step(
        self, state: newton.State, state_next: newton.State, control: newton.Control, contacts: newton.Contacts | None, dt: float, *, sample_contacts: bool
    ) -> None: ...

    def begin_step(self, state: newton.State) -> None:
        """Prepare solver history for one control step; runs inside the captured physics graph."""
        ...

    def reset(self, state: newton.State, ids: torch.Tensor | slice, mask: torch.Tensor) -> None: ...

    def capacity_overflow(self) -> torch.Tensor | None:
        """Per-world flags for dropped constraints in the last step, or None if not tracked."""
        ...

    def checkpoint_views(self) -> dict[str, torch.Tensor]: ...

    def refresh_model(self, flags: int) -> None: ...
