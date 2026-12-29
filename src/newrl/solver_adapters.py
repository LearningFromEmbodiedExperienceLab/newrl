"""Adapters for solver-specific stepping, reset, and checkpoint behavior."""

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Literal, TYPE_CHECKING

import newton
import torch
import warp as wp

from newrl.core.solver import SolverAdapter
from .steel import PatchHistory, reconstruct_augmented_drive_torque

if TYPE_CHECKING:
    from newrl.core.scene import Scene


_CAPACITY_BITS = None
"""Overflow bits that mean a constraint or contact was dropped for lack of room.

``ITERATIONS`` and ``LS_ITERATIONS`` only report an unconverged solve, which a
cheap planner configuration does on purpose, and ``BADQACC`` is a non-finite
acceleration, which the NaN guard owns. Neither drops anything.
"""


def _capacity_bits() -> int:
    global _CAPACITY_BITS
    if _CAPACITY_BITS is None:
        from newton.solvers import SolverMuJoCo
        from mujoco_warp import OverflowType
        _CAPACITY_BITS = int(
            OverflowType.NEFC | OverflowType.NJMAX_NNZ | OverflowType.BROADPHASE
            | OverflowType.NARROWPHASE | OverflowType.NVMAX | OverflowType.CONTACT_MATCH
            | SolverMuJoCo.OverflowBits.SOLVER_NCONMAX | SolverMuJoCo.OverflowBits.CONTACT_PIPELINE
        )
    return _CAPACITY_BITS


@wp.kernel
def _accumulate_overflow(
    step: wp.array[wp.int32], global_entry: int, overflow: wp.array[wp.int32]
):
    # A model without per-world options reports in the trailing global entry.
    world = wp.tid()
    overflow[world] = overflow[world] | step[world] | step[global_entry]


class MujocoSim:
    def refresh_model(self, flags: int) -> None:
        self.solver.notify_model_changed(flags)

    def __init__(
        self,
        config: "MujocoSimConfig",
        scene: "Scene",
        contacts: newton.Contacts | None,
        needs_torque: bool,
        needs_contacts: bool,
        *,
        deterministic: bool,
        use_mujoco_contacts: bool=False,
    ) -> None:
        self.model = scene.model
        self.num_envs = scene.model.world_count
        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            jacobian=config.jacobian,
            solver=config.algorithm,
            integrator=config.integrator,
            cone=config.cone,
            impratio=config.impratio,
            iterations=config.iterations,
            ls_iterations=config.ls_iterations,
            nconmax=config.nconmax,
            njmax=config.njmax,
            use_mujoco_contacts=use_mujoco_contacts,
            enable_sleeping=False,
            deterministic=wp.DeterministicMode.RUN_TO_RUN if deterministic else None,
        )
        if not config.warn_overflow:
            # Set before the first step compiles the solver kernels, which bake it in.
            self.solver.mjw_model.opt.warn_overflow = 0
        if use_mujoco_contacts and needs_contacts:
            contacts = newton.Contacts(
                self.solver.get_max_contact_count(), 0, device=self.model.device
            )
        self.contacts = contacts
        # Every step requests the overflow bitmask, so dropped contacts and
        # constraint rows reach the capacity check instead of passing silently.
        kinds = {self.solver.ObservableKind.OVERFLOW}
        if needs_torque:
            kinds.add(self.solver.ObservableKind.QFRC_ACTUATOR)
        step_kinds = set(kinds)
        if needs_contacts:
            kinds.add(self.solver.ObservableKind.CONTACT_F)
        full = self.solver.observables(kinds, contacts=contacts if needs_contacts else None)
        self.contact_observables = full if needs_contacts else None
        self._step_observables = full.select(step_kinds)
        self.observables = (
            full.select({self.solver.ObservableKind.QFRC_ACTUATOR}) if needs_torque else None
        )
        # The solver clears its bitmask every substep; this keeps the union
        # over one control step.
        self._overflow = wp.zeros(self.num_envs, dtype=wp.int32, device=self.model.device)
        self._reset_defaults = {
            name: wp.to_torch(array).clone()
            for name in ("history", "mocap_pos", "mocap_quat")
            if (array := getattr(self.solver.mjw_data, name)).size
        }

    def step(
        self,
        state: newton.State,
        state_next: newton.State,
        control: newton.Control,
        contacts: newton.Contacts | None,
        dt: float,
        *,
        sample_contacts: bool,
    ) -> None:
        observables = self.contact_observables if sample_contacts else self._step_observables
        self.solver.step(
            state, state_next, control, contacts, dt, observables=observables
        )
        wp.launch(
            _accumulate_overflow,
            dim=self.num_envs,
            inputs=[observables.overflow, self.num_envs],
            outputs=[self._overflow],
            device=self.model.device,
        )

    def begin_step(self, state: newton.State) -> None:
        self._overflow.zero_()

    def capacity_overflow(self) -> torch.Tensor | None:
        return (wp.to_torch(self._overflow) & _capacity_bits()) != 0

    def reset(self, state: newton.State, mask: torch.Tensor) -> None:
        self.solver.reset(state, world_mask=wp.from_torch(mask, dtype=wp.bool))
        worlds = mask[:-1]
        wp.to_torch(self.solver.mjw_data.time).view(-1).masked_fill_(worlds, 0)
        for name, defaults in self._reset_defaults.items():
            target = wp.to_torch(getattr(self.solver.mjw_data, name))
            selected = worlds.view(-1, *([1] * (target.ndim - 1)))
            torch.where(selected, defaults, target, out=target)

    def checkpoint_views(self) -> dict[str, torch.Tensor]:
        return {
            name: wp.to_torch(array).reshape(self.num_envs, -1)
            for name in (
                "qacc_warmstart",
                "act",
                "time",
                "history",
                "mocap_pos",
                "mocap_quat",
            )
            if (array := getattr(self.solver.mjw_data, name)).size
        }


class SteelSim:
    def refresh_model(self, flags: int) -> None:
        self.solver.notify_model_changed(flags)

    def __init__(
        self, config: "SteelSimConfig", scene: "Scene", contacts: newton.Contacts | None, needs_torque: bool, needs_contacts: bool, *, deterministic: bool
    ) -> None:
        self.model = scene.model
        self.contacts = contacts
        self.num_envs = scene.model.world_count
        self.model.rigid_contact_max = contacts.rigid_contact_max
        self.solver = newton.solvers.SolverSteel(
            self.model,
            iterations=config.iterations,
            articulation_constraint_max=config.articulation_constraint_max,
            enable_joint_limits=True,
            drive_mode="augmented",
            # None keeps Steel's default anchor gain, which selects friction patches.
            friction_anchor_beta=0.0 if config.friction == "point" else None,
            contact_warmstart=config.contact_warmstart,
            nesterov_momentum=config.nesterov_momentum,
            reuse_kinematics=config.reuse_kinematics,
            contact_speculative_scale=config.contact_speculative_scale,
            contact_gap_gate=config.contact_gap_gate,
            contact_friction_gap_max=config.contact_friction_gap_max,
            update_mass_matrix_interval=config.update_mass_matrix_interval,
            deterministic=wp.DeterministicMode.RUN_TO_RUN if deterministic else None,
        )
        # Never carry a stale factorization or warm-start impulses into a branch.
        self._restart = config.update_mass_matrix_interval > 1 or config.contact_warmstart
        self._reuse = config.reuse_kinematics
        self.patches = None
        if config.friction == "patches":
            self.patches = PatchHistory(self.model, self.solver._friction_patches)
        self.observables = (
            SimpleNamespace(
                qfrc_actuator=wp.zeros(
                    self.model.joint_dof_count,
                    dtype=wp.float32,
                    device=self.model.device,
                )
            )
            if needs_torque
            else None
        )
        self.contact_observables = (
            self.solver.observables(
                {self.solver.ObservableKind.CONTACT_F}, contacts=contacts
            )
            if needs_contacts
            else None
        )
        self._indices = tuple(
            wp.from_torch(
                torch.cat(
                    [
                        getattr(entity, name).reshape(-1)
                        for entity in scene.robots.values()
                    ]
                )
                .int()
                .contiguous(),
                dtype=wp.int32,
            )
            for name in ("joint_q_indices", "joint_qd_indices", "joint_target_indices")
        )
        joint_world = wp.to_torch(self.model.joint_world).long()
        self._q_world = torch.repeat_interleave(
            joint_world, wp.to_torch(self.model.joint_q_start).long().diff()
        )
        self._dof_world = torch.repeat_interleave(
            joint_world, wp.to_torch(self.model.joint_qd_start).long().diff()
        )

    def step(
        self,
        state: newton.State,
        state_next: newton.State,
        control: newton.Control,
        contacts: newton.Contacts | None,
        dt: float,
        *,
        sample_contacts: bool,
    ) -> None:
        self.solver.step(
            state,
            state_next,
            control,
            contacts,
            dt,
            observables=self.contact_observables if sample_contacts else None,
        )
        if self.observables is not None:
            wp.launch(
                reconstruct_augmented_drive_torque,
                dim=self._indices[0].size,
                inputs=[
                    *self._indices,
                    state.joint_q,
                    state.joint_qd,
                    state_next.joint_qd,
                    control.joint_target_q,
                    control.joint_target_qd,
                    self.model.joint_target_ke,
                    self.model.joint_target_kd,
                    self.model.joint_effort_limit,
                    dt,
                    self.observables.qfrc_actuator,
                ],
                device=self.model.device,
            )

    def begin_step(self, state: newton.State) -> None:
        if self._restart:
            self.solver.reset(state)
        elif self._reuse:
            self.solver.notify_state_changed(state)

    def capacity_overflow(self) -> torch.Tensor | None:
        return wp.to_torch(self.solver.constraint_overflow)

    def reset(self, state: newton.State, mask: torch.Tensor) -> None:
        self.solver.reset(state, world_mask=wp.from_torch(mask, dtype=wp.bool))
        if self.patches:
            self.patches.q.masked_fill_(mask[:-1, None, None], 0)
        for name, worlds in (("joint_q", self._q_world), ("joint_qd", self._dof_world)):
            target = wp.to_torch(getattr(state, name))
            torch.where(mask[worlds], wp.to_torch(getattr(self.model, name)), target, out=target)

    def checkpoint_views(self) -> dict[str, torch.Tensor]:
        return {
            **(self.patches.checkpoint_views() if self.patches else {}),
            "constraint_overflow": wp.to_torch(self.solver.constraint_overflow)[
                : self.num_envs
            ].reshape(self.num_envs, 1)
        }


def overlap_collision(collision, solver: newton.solvers.SolverSteel, model: newton.Model) -> None:
    """Run captured collision passes alongside Steel's unconstrained dynamics.

    Contact rows are the first solver stage to read contacts, so only they wait
    for the collision stream. Eager steps stay sequential. The hook replaces a
    private stage of Newton 1.9's Steel solver.
    """
    device = model.device
    if not device.is_cuda:
        raise ValueError("overlap_collision requires a CUDA device")
    stream = wp.Stream(device)
    # The solver rewrites body_q in place, so collision reads a copy.
    poses = model.state()
    collide, build_rows = collision.collide, solver._stage4_build_rows

    def overlapped(state: newton.State, contacts: newton.Contacts) -> None:
        if not device.is_capturing:
            collide(state, contacts)
            return
        wp.copy(poses.body_q, state.body_q)
        with wp.ScopedStream(stream, sync_enter=True, sync_exit=False):
            collide(poses, contacts)

    def wait_then_build(*args, **kwargs):
        if device.is_capturing:
            wp.get_stream(device).wait_stream(stream)
        return build_rows(*args, **kwargs)

    collision.collide, solver._stage4_build_rows = overlapped, wait_then_build


@dataclass
class MujocoSimConfig:
    jacobian: str = "sparse"
    algorithm: str = "newton"
    integrator: str = "implicitfast"
    cone: str = "elliptic"
    impratio: float = 100.0
    iterations: int = 30
    ls_iterations: int = 40
    nconmax: int = 160
    njmax: int = 480
    # Contact detection gap per shape, in meters, applied to every shape; a pair's
    # band is the sum of both shapes' gaps. MuJoCo creates constraint rows only
    # below the contact margin and collision runs every substep, so contacts in a
    # wider band are inert but still detected, converted and processed. Newton's
    # default (0.1 m, a 20 cm band) made hiking steps 1.7-1.8x slower; on rough
    # meshes the inert candidates could also displace active contacts from the
    # newrl manifold. None keeps the gaps from the assets.
    contact_gap: float | None = 0.01
    warn_overflow: bool = False
    """Print MuJoCo Warp's per-world device warnings when a world reaches the solver or
    linesearch iteration cap. Off by default: with low caps nearly every world reaches
    them each substep, and the device prints dominate the step time."""

    def build(
        self,
        scene: "Scene",
        contacts: newton.Contacts | None,
        needs_torque: bool,
        needs_contacts: bool,
        *,
        deterministic: bool,
        use_mujoco_contacts: bool=False,
    ) -> SolverAdapter:
        return MujocoSim(
            self,
            scene,
            contacts,
            needs_torque,
            needs_contacts,
            deterministic=deterministic,
            use_mujoco_contacts=use_mujoco_contacts,
        )


@dataclass
class SteelSimConfig:
    iterations: int = 12
    articulation_constraint_max: int | None = 256
    """Constraint rows per articulation and world. Joint limits use two rows per limited
    DOF every step, so the 29-DoF G1 needs about 190 with its feet on the ground."""
    update_mass_matrix_interval: int = 1
    reuse_kinematics: bool = False
    contact_warmstart: bool = False
    nesterov_momentum: bool = False
    friction: Literal["point", "patches"] = "point"
    """Contact friction model. "point" uses two tangent rows per contact and creeps under
    sustained tangential load. "patches" uses Steel's persistent friction patches, which
    carry anchors across control steps and include them in simulator checkpoints."""
    # Steel builds speculative rows from contacts inside the gap, so the asset gaps
    # matter for its dynamics. A float overrides every shape's gap, in meters.
    contact_gap: float | None = None
    # Fraction of a contact's positive gap it may close in one step; 0 removes the
    # speculative allowance (penetration correction is unchanged).
    contact_speculative_scale: float = 1.0
    # Contacts whose gap [m] exceeds this get no rows; None solves every reported contact.
    contact_gap_gate: float | None = None
    # Contacts whose gap [m] exceeds this get a normal row only, without friction rows;
    # None gives every contact friction rows.
    contact_friction_gap_max: float | None = None
    # Detect contacts on a second CUDA stream while the solver computes the
    # unconstrained motion. The contacts are the same; only the timing changes.
    overlap_collision: bool = False

    def __post_init__(self) -> None:
        for name in ("iterations", "update_mass_matrix_interval", "articulation_constraint_max"):
            value = getattr(self, name)
            if name == "articulation_constraint_max" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.friction == "patches" and (self.contact_warmstart or self.update_mass_matrix_interval > 1):
            raise ValueError("Persistent patches cannot use options that reset solver history each control step")
        if self.overlap_collision and (self.contact_warmstart or self.friction == "patches"):
            raise ValueError("overlap_collision cannot be combined with contact_warmstart or persistent patches")
        if self.friction not in ("point", "patches"):
            raise ValueError("SteelSimConfig.friction must be 'point' or 'patches'")
        if not math.isfinite(self.contact_speculative_scale) or self.contact_speculative_scale < 0:
            raise ValueError("contact_speculative_scale must be finite and nonnegative")
        if self.contact_gap_gate is not None and (
            not math.isfinite(self.contact_gap_gate) or self.contact_gap_gate < 0
        ):
            raise ValueError("contact_gap_gate must be finite and nonnegative")
        if self.contact_friction_gap_max is not None and math.isnan(self.contact_friction_gap_max):
            raise ValueError("contact_friction_gap_max must not be NaN")

    def build(
        self,
        scene: "Scene",
        contacts: newton.Contacts | None,
        needs_torque: bool,
        needs_contacts: bool,
        *,
        deterministic: bool,
        use_mujoco_contacts: bool=False,
    ) -> SolverAdapter:
        if use_mujoco_contacts:
            raise ValueError("collision=mujoco requires the MuJoCo solver")
        return SteelSim(
            self,
            scene,
            contacts,
            needs_torque,
            needs_contacts,
            deterministic=deterministic,
        )


def steel_light() -> SteelSimConfig:
    """Fewer sweeps and mass-matrix updates than the defaults, for quadruped training throughput."""
    return SteelSimConfig(
        iterations=4, update_mass_matrix_interval=2, articulation_constraint_max=512,
        contact_gap=0.015, contact_friction_gap_max=0.02, overlap_collision=True,
    )


from .utils.config import cs

cs.store("mujoco", MujocoSimConfig, group="solver")
cs.store("steel", SteelSimConfig, group="solver")
cs.store("steel_light", steel_light, group="solver", factory=True)
