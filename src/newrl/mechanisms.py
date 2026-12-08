"""Stateful joint-space mechanisms attached to articulated entities.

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
  It reads joint state and adds generalized forces to ``Control.joint_f``,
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
from dataclasses import dataclass
from math import isfinite
from collections.abc import Sequence
from typing import TYPE_CHECKING, override

import newton
import torch
import warp as wp

if TYPE_CHECKING:
    from .scene import Scene


class Mechanism(ABC):
    """A bound mechanism with per-world state in checkpointed buffers."""

    @property
    @abstractmethod
    def fields(self) -> tuple[str, ...]:
        """Physical field names added to the owning entity."""

    @property
    @abstractmethod
    def dofs(self) -> torch.Tensor:
        """Global DOF indices ``[num_envs, K]`` this mechanism adds ``joint_f`` to."""

    @abstractmethod
    def read(self, field: str) -> torch.Tensor:
        """Return the live per-world buffer for one field. The scene copies it."""

    @abstractmethod
    def reset(self, ids: torch.Tensor | slice) -> None:
        """Restore the initial state of selected worlds."""

    @abstractmethod
    def apply_substep(self, state: newton.State, control: newton.Control) -> None:
        """Advance state and add joint forces to cleared DOFs. Must be graph safe."""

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
    wp.launch(_clear_joint_forces, dim=len(dofs), inputs=[dofs], outputs=[control.joint_f],
              device=dofs.device)
    for mechanism in mechanisms:
        mechanism.apply_substep(state, control)


@wp.kernel
def _latch_substep(
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    held_q: wp.array2d[wp.int32],
    held_qd: wp.array2d[wp.int32],
    held_closed: wp.array2d[wp.float32],
    trigger_q: wp.array[wp.int32],
    trigger_rest: wp.array[wp.float32],
    release: wp.float32,
    relock: wp.float32,
    stiffness: wp.float32,
    damping: wp.float32,
    effort_limit: wp.float32,
    locked: wp.array2d[wp.bool],
    joint_f: wp.array[wp.float32],
):
    world = wp.tid()
    released = wp.abs(joint_q[trigger_q[world]] - trigger_rest[world]) >= release
    engaged = bool(locked[world, 0])
    if engaged:
        if released:
            engaged = False
    elif not released:
        shut = bool(True)
        for h in range(held_q.shape[1]):
            if wp.abs(joint_q[held_q[world, h]] - held_closed[world, h]) > relock:
                shut = False
        if shut:
            engaged = True
    locked[world, 0] = engaged
    if engaged:
        for h in range(held_q.shape[1]):
            dof = held_qd[world, h]
            error = joint_q[held_q[world, h]] - held_closed[world, h]
            joint_f[dof] += wp.clamp(
                -stiffness * error - damping * joint_qd[dof], -effort_limit, effort_limit
            )


@dataclass(frozen=True, kw_only=True)
class Latch(MechanismConfig):
    """Hold joints at their nominal pose until a trigger joint is turned.

    While locked, each ``held`` joint receives a clamped PD force toward its
    nominal position (the robot's ``joint_position``, i.e. shut). The latch
    releases once the ``trigger`` joint is displaced at least ``release`` from
    its nominal position in either direction, and engages again when every
    held joint is within ``relock`` of shut while the trigger is back below
    ``release``. Transitions are evaluated on every physics substep.

    A door latches its hinge on the handle. A latched drawer holds its slide.
    The holding force is explicit, so keep ``stiffness * sim_dt**2`` small
    relative to the held joint's inertia (armature included).
    """

    held: tuple[str, ...]
    trigger: str
    release: float
    name: str = "latch"
    relock: float = 0.05
    stiffness: float = 2000.0
    damping: float = 100.0
    effort_limit: float = 500.0
    initially_locked: bool = True

    def __post_init__(self) -> None:
        if not self.held:
            raise ValueError("A latch must hold at least one joint")
        if not self.name.isidentifier():
            raise ValueError("Mechanism names must be identifiers")
        values = (self.release, self.relock, self.stiffness, self.damping, self.effort_limit)
        if not all(isfinite(value) for value in values):
            raise ValueError("Latch parameters must be finite")
        if self.release <= 0 or self.relock <= 0 or self.effort_limit <= 0:
            raise ValueError("Latch release, relock, and effort_limit must be positive")
        if self.stiffness < 0 or self.damping < 0:
            raise ValueError("Latch gains must be nonnegative")

    @override
    def bind(self, scene: "Scene", entity: str) -> "BoundLatch":
        return BoundLatch(self, scene, entity)


class BoundLatch(Mechanism):
    def __init__(self, config: Latch, scene: "Scene", entity: str) -> None:
        robot = scene.entities[entity]
        held, held_names = robot.find_joints(config.held, preserve_order=True)
        (trigger,), _ = robot.find_joints(config.trigger)
        if trigger in held:
            raise ValueError(f"Latch {config.name!r} cannot hold its trigger joint")
        self.config = config
        self._field = f"{config.name}_locked"
        self.held_names = tuple(held_names)
        held_q = robot.joint_q_indices[:, held]
        self._held_qd = robot.joint_qd_indices[:, held]
        self._closed = robot.default_position[:, held].contiguous()
        self._trigger_rest = robot.default_position[:, trigger].contiguous()
        self._locked = torch.full(
            (len(held_q), 1), config.initially_locked, dtype=torch.bool, device=held_q.device
        )
        # Warp views share storage, so in-place restores reach captured graphs.
        self._arrays = (
            wp.from_torch(held_q.int().contiguous()),
            wp.from_torch(self._held_qd.int().contiguous()),
            wp.from_torch(self._closed),
            wp.from_torch(robot.joint_q_indices[:, trigger].int().contiguous()),
            wp.from_torch(self._trigger_rest),
        )
        self._locked_wp = wp.from_torch(self._locked)

    @property
    @override
    def fields(self) -> tuple[str, ...]:
        return (self._field,)

    @property
    @override
    def dofs(self) -> torch.Tensor:
        return self._held_qd

    @override
    def read(self, field: str) -> torch.Tensor:
        return self._locked

    @override
    def reset(self, ids: torch.Tensor | slice) -> None:
        self._locked[ids] = self.config.initially_locked

    @override
    def apply_substep(self, state: newton.State, control: newton.Control) -> None:
        cfg = self.config
        wp.launch(
            _latch_substep,
            dim=len(self._locked),
            inputs=[
                state.joint_q, state.joint_qd, *self._arrays,
                cfg.release, cfg.relock, cfg.stiffness, cfg.damping, cfg.effort_limit,
            ],
            outputs=[self._locked_wp, control.joint_f],
            device=state.joint_q.device,
        )

    @override
    def checkpoint_views(self) -> dict[str, torch.Tensor]:
        return {"locked": self._locked}


@wp.kernel
def _snap_substep(
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    q_indices: wp.array2d[wp.int32],
    qd_indices: wp.array2d[wp.int32],
    shut: wp.array2d[wp.float32],
    engage: wp.float32,
    force: wp.float32,
    damping: wp.float32,
    joint_f: wp.array[wp.float32],
):
    world, joint = wp.tid()
    offset = joint_q[q_indices[world, joint]] - shut[world, joint]
    distance = wp.abs(offset)
    if distance < engage:
        dof = qd_indices[world, joint]
        pull = force * (1.0 - distance / engage)
        joint_f[dof] += -wp.sign(offset) * pull - damping * joint_qd[dof]


@dataclass(frozen=True, kw_only=True)
class Snap(MechanismConfig):
    """Adhesion that pulls joints the last stretch shut and holds them there.

    Within ``engage`` of its nominal (shut) position, each joint is pulled
    toward shut with ``force * (1 - distance / engage)``, largest at shut and
    zero at the edge, plus viscous ``damping``. Opening a shut joint takes
    about ``force`` (N for slides, N·m for hinges); a joint released inside
    ``engage`` snaps shut, like a soft-close drawer or a magnetic seal.

    The snap has no memory. Place shut at a joint limit, as for a drawer slide
    or a one-way hinge, so the limit absorbs the pull. The force is explicit;
    keep ``force / engage * sim_dt**2`` small relative to the joint's inertia.
    """

    joints: tuple[str, ...]
    engage: float
    force: float
    damping: float = 0.0
    name: str = "snap"

    def __post_init__(self) -> None:
        if not self.joints:
            raise ValueError("A snap must act on at least one joint")
        if not self.name.isidentifier():
            raise ValueError("Mechanism names must be identifiers")
        if not all(isfinite(value) for value in (self.engage, self.force, self.damping)):
            raise ValueError("Snap parameters must be finite")
        if self.engage <= 0 or self.force <= 0 or self.damping < 0:
            raise ValueError("Snap engage and force must be positive and damping nonnegative")

    @override
    def bind(self, scene: "Scene", entity: str) -> "BoundSnap":
        return BoundSnap(self, scene, entity)


class BoundSnap(Mechanism):
    def __init__(self, config: Snap, scene: "Scene", entity: str) -> None:
        robot = scene.entities[entity]
        joints, _ = robot.find_joints(config.joints, preserve_order=True)
        self.config = config
        self._qd = robot.joint_qd_indices[:, joints]
        self._arrays = (
            wp.from_torch(robot.joint_q_indices[:, joints].int().contiguous()),
            wp.from_torch(self._qd.int().contiguous()),
            wp.from_torch(robot.default_position[:, joints].contiguous()),
        )

    @property
    @override
    def fields(self) -> tuple[str, ...]:
        return ()

    @property
    @override
    def dofs(self) -> torch.Tensor:
        return self._qd

    @override
    def read(self, field: str) -> torch.Tensor:
        raise KeyError(field)

    @override
    def reset(self, ids: torch.Tensor | slice) -> None:
        pass

    @override
    def apply_substep(self, state: newton.State, control: newton.Control) -> None:
        cfg = self.config
        wp.launch(
            _snap_substep,
            dim=tuple(self._qd.shape),
            inputs=[state.joint_q, state.joint_qd, *self._arrays, cfg.engage, cfg.force, cfg.damping],
            outputs=[control.joint_f],
            device=state.joint_q.device,
        )

    @override
    def checkpoint_views(self) -> dict[str, torch.Tensor]:
        return {}
