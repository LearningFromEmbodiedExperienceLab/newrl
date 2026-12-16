"""Stateful mechanisms attached to robots and objects.

A mechanism adds behavior that an articulation's drives cannot express, such
as a door latch that holds the hinge shut until the handle turns. The robot
asset declares its mechanisms, so the same door, drawer, or fridge behaves the
same in every task. Every articulated entity is a robot here: a passive
fixture simply has no action channels.

Mechanisms follow the simulator replay contract:

- Per-world state lives in buffers returned by ``checkpoint_views``. The
  environment snapshots and restores them with the rest of the simulator
  checkpoint, so stateless steps, branching, and partial resets stay exact.
- ``apply_substep`` runs inside the captured physics loop on every substep.
  It may add world-frame COM wrenches to State.body_f after the environment
  clears forces, or add generalized forces to ``Control.joint_f``,
  which both the MuJoCo and Steel backends apply. The scene clears every
  mechanism-owned DOF before the mechanisms run, so mechanisms acting on the
  same joint, such as a latch and a seal on a fridge hinge, sum. It must not
  synchronize with the host or mutate the model.
- A mechanism without memory, such as an adhesion snap, has no checkpoint
  views and nothing to reset.
- ``reset`` restores selected worlds only. Mechanisms do not sample random
  numbers; a task that wants per-episode variation owns it in ``mdp_state``.
- ``fields`` are read-only per-world readings that join the owning entity's
  physical fields, e.g. ``("door", "latch_locked")``.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import newton
import torch
import warp as wp

from newrl.core.markers import Marker

if TYPE_CHECKING:
    from newrl.core.scene import Scene


class Mechanism(ABC):
    """A bound mechanism with per-world state in checkpointed buffers."""

    @property
    @abstractmethod
    def fields(self) -> tuple[str, ...]:
        """Physical field names added to the owning entity."""

    @property
    def dofs(self) -> torch.Tensor | None:
        """Global joint force indices [world, K], or None for body forces only."""
        return None

    @property
    def commands(self) -> dict[str, torch.Tensor]:
        """Writable held buffers. The mechanism owns their reset and checkpoint views."""
        return {}

    def visualizations(
        self, name: str,
    ) -> tuple[tuple[Marker, Callable[[newton.State], torch.Tensor]], ...]:
        """Optional live world-space markers sampled during browser playback."""
        return ()

    @abstractmethod
    def read(self, field: str) -> torch.Tensor:
        """Return the live per-world buffer for one field. The scene copies it."""

    @abstractmethod
    def reset(self, mask: torch.Tensor) -> None:
        """Restore rows selected by the device bool vector without host synchronization."""

    @abstractmethod
    def apply_substep(self, state: newton.State, control: newton.Control) -> None:
        """Add joint forces or accumulate world COM wrenches into state.body_f. Must be graph safe."""

    @abstractmethod
    def checkpoint_views(self) -> dict[str, torch.Tensor]:
        """Stable per-world buffer views for snapshot and in-place restore."""


class MechanismConfig(ABC):
    """Asset-declared mechanism. Subclasses are frozen dataclasses with a ``name`` field."""

    name: str

    @abstractmethod
    def bind(self, scene: "Scene", entity: str) -> Mechanism:
        """Resolve joints on the named entity and allocate per-world buffers."""


@wp.kernel
def _clear_joint_forces(dofs: wp.array[wp.int32], joint_f: wp.array[wp.float32]):
    joint_f[dofs[wp.tid()]] = 0.0


def apply_mechanisms(
    mechanisms: Sequence[Mechanism], dofs: wp.array, state: newton.State, control: newton.Control,
) -> None:
    """Clear the mechanism-owned joint forces, then let each mechanism add its own."""
    if not mechanisms:
        return
    if len(dofs):
        wp.launch(_clear_joint_forces, dim=len(dofs), inputs=[dofs], outputs=[control.joint_f],
                  device=dofs.device)
    for mechanism in mechanisms:
        mechanism.apply_substep(state, control)
