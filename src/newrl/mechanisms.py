"""Joint latch and snap mechanisms."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, override

import newton
import torch
import warp as wp

from newrl.core.mechanisms import Mechanism, MechanismConfig

if TYPE_CHECKING:
    from newrl.core.scene import Scene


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
    def reset(self, mask: torch.Tensor) -> None:
        self._locked.masked_fill_(mask[:, None], self.config.initially_locked)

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
    def reset(self, mask: torch.Tensor) -> None:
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
