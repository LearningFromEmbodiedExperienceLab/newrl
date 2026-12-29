"""Batched Newton environment with explicit reset and true successor states."""

import math
import warnings
from contextlib import nullcontext, AbstractContextManager
from collections.abc import Callable
from functools import partial

import newton
import torch
import warp as wp
from tensordict import TensorDict

from newrl.core.configs import EnvironmentConfig
from newrl.core.mdp import MDP, PaymentGuard
from newrl.core.scene import Scene
from newrl.solver_adapters import MujocoSimConfig, SteelSim, overlap_collision
from newrl.collision import MujocoCollisionConfig
from newrl.utils.nan_guard import (
    NonFiniteError, PendingChecks, any_nonfinite, check_finite, floating_leaves, nonfinite_rows, settle,
)
from newrl.utils.profiling import RolloutProfiler, StageProfiler
from newrl.utils.symmetry import SymmetryTransform


def _describe_values(values, prefix: str = "") -> list[str]:
    lines = []
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, TensorDict):
            lines.extend(_describe_values(value, f"{name}."))
        else:
            lines.append(f"  {name}: {tuple(value.shape)} {value.dtype}")
    return lines


class SolverCapacityError(RuntimeError):
    """Raised when a physics step dropped constraints because solver capacity ran out."""


class _EnvironmentCore:
    """Shared physics and task transition implementation."""

    def __init__(
        self, config: EnvironmentConfig, mdp: MDP | None = None, *, nan_guard: bool = True
    ) -> None:
        if config.num_envs < 1 or config.substeps < 1 or config.sim_dt <= 0:
            raise ValueError("num_envs, substeps, and sim_dt must be positive")
        if not config.robots:
            raise ValueError("Configure at least one robot")
        mujoco_contacts = isinstance(config.collision, MujocoCollisionConfig)
        if mujoco_contacts and not isinstance(config.solver, MujocoSimConfig):
            raise ValueError("collision=mujoco requires the MuJoCo solver")
        if not wp.get_device(config.device).is_cuda:
            raise ValueError("The batched environment requires CUDA")
        self.config = config
        self.num_envs = config.num_envs
        self.nan_guard = nan_guard
        # The collector installs this to defer checks; None checks immediately.
        self.pending_checks: PendingChecks | None = None
        mdp = mdp if mdp is not None else config.mdp
        self.scene = Scene(config, mdp)
        self.model = self.scene.model
        self.device = torch.device(wp.device_to_torch(self.model.device))
        with self._stream():
            # Bind against nominal model parameters before domain randomization.
            self.perturbations = {
                name: perturbation.bind(self.scene, name)
                for name, perturbation in mdp.perturbations.items()
            }
            self.mdp = self.scene._initialize(mdp)
        self._mdp_transition = (
            torch.compile(self.mdp.step, fullgraph=True, dynamic=False, isolate_recompiles=True)
            if config.compile_mdp else self.mdp.step
        )
        self.output_mdp_fields = tuple(
            dict.fromkeys(("episode_step", *config.output_mdp_fields))
        )
        # The solver decides whether contacts inside the gap matter; see its contact_gap.
        if config.solver.contact_gap is not None:
            if not math.isfinite(config.solver.contact_gap) or config.solver.contact_gap < 0:
                raise ValueError("contact_gap must be finite and nonnegative")
            self.model.shape_gap.fill_(config.solver.contact_gap)
        self.collision = config.collision.build(self.scene, deterministic=config.deterministic)
        contacts = self.collision.contacts() if self.collision is not None else None
        self._solver = config.solver.build(
            self.scene,
            contacts,
            self.scene.needs_torque,
            bool(self.scene.contact_sensors),
            deterministic=config.deterministic,
            use_mujoco_contacts=mujoco_contacts,
        )
        self.contacts = self._solver.contacts
        self.sim = self._solver.solver
        self.observables = self._solver.observables
        self.state = self.model.state()
        self.state_next = self.model.state()
        if getattr(config.solver, "overlap_collision", False):
            overlap_collision(self.collision, self.sim, self.model)
        self._physics_graphs = {}
        self._physics_warmed_up = False
        self.control = self.model.control()
        self.action_dim = self.scene.actions.dim
        self.control_dt = self.scene.control_dt
        self.profiler: StageProfiler | RolloutProfiler | None = None
        self.rollout_profiler: RolloutProfiler | None = None
        joint_world = wp.to_torch(self.model.joint_world).long()
        self._joint_world = joint_world
        self._dof_world = torch.repeat_interleave(
            joint_world, wp.to_torch(self.model.joint_qd_start).long().diff()
        )

    def observation_symmetry_transform(
        self, groups: tuple[str, ...]
    ) -> SymmetryTransform:
        """Build a CPU transform in the order used to flatten those groups.

        A spatial group reflects its grid width, so it must be requested alone.
        """
        spatial = [name for name in groups if self.mdp.observations[name].spatial]
        if spatial and len(groups) > 1:
            raise ValueError(f"Spatial observation groups {spatial} must be reflected on their own")
        transforms = []
        for name in groups:
            try:
                transform = self.mdp.observations[name].symmetry_transform(self.scene)
            except ValueError as exc:
                raise ValueError(
                    f"Cannot reflect observation group {name!r}: {exc}"
                ) from exc
            transforms.append(transform)
        return SymmetryTransform.cat(transforms)

    def _stream(self) -> wp.ScopedStream:
        return wp.ScopedStream(
            wp.stream_from_torch(torch.cuda.current_stream(self.device))
        )

    def _profile_stage(self, name: str) -> AbstractContextManager[None]:
        return nullcontext() if self.profiler is None else self.profiler.stage(name)

    def _refit_camera_bvh(self) -> None:
        if self.scene.camera_bvh_refit:
            self.model.bvh_refit_shapes(self.state)
            self.model.bvh_refit_particles(self.state)

    def _sample_cameras(self) -> None:
        self._refit_camera_bvh()
        for name, sensor in (*self.scene.cameras.items(), *self.scene.height_maps.items()):
            with self._profile_stage(f"sensor/{name}"):
                sensor.sample(self.state)

    def _simulate(
        self,
        state: newton.State,
        state_next: newton.State,
        *,
        profile: bool = False,
    ) -> tuple[newton.State, newton.State]:
        overflow = getattr(self.collision, "overflow", None)
        if overflow is not None:
            overflow.zero_()
        self._solver.begin_step(state)
        for sensor in self.scene.contact_sensors.values():
            sensor.begin_step()
        actions = self.scene.actions
        solver_stage = "solver" if self.collision is not None else "solver_including_collision"
        for substep in range(self.config.substeps):
            with self._profile_stage("action_substep") if profile else nullcontext():
                actions.apply_substep(
                    self.control, state, first_substep=substep == 0,
                )
            # Contact sensors aggregate their readings over every substep.
            sample_contacts = bool(self.scene.contact_sensors)
            with self._profile_stage("forces") if profile else nullcontext():
                state.clear_forces()
            if self.collision is not None:
                with self._profile_stage("collision") if profile else nullcontext():
                    self.collision.collide(state, self.contacts)
            with self._profile_stage("forces") if profile else nullcontext():
                for perturbation in self.perturbations.values():
                    perturbation.apply_substep(state)
                self.scene.apply_mechanisms(state, self.control)
            with self._profile_stage(solver_stage) if profile else nullcontext():
                self._solver.step(
                    state,
                    state_next,
                    self.control,
                    self.contacts,
                    self.config.sim_dt,
                    sample_contacts=sample_contacts,
                )
            if sample_contacts:
                with (
                    self._profile_stage("contact_sensor") if profile else nullcontext()
                ):
                    for sensor in self.scene.contact_sensors.values():
                        sensor.update(
                            self.contacts,
                            self._solver.contact_observables,
                            state,
                            self.config.sim_dt,
                            1.0 / self.config.substeps,
                        )
            state, state_next = state_next, state
        return state, state_next

    def _advance(self) -> None:
        if not self.config.graph_capture or not self._physics_warmed_up:
            self.state, self.state_next = self._simulate(
                self.state, self.state_next, profile=self.profiler is not None
            )
            self._physics_warmed_up = True
            return

        # An odd substep count alternates which buffer the graph starts from.
        key = (id(self.state), self.config.substeps, self.config.sim_dt)
        if key not in self._physics_graphs:
            # CUDA capture requires a non-default stream. Replay uses the caller's stream.
            stream = wp.Stream(self.model.device)
            with wp.ScopedStream(stream), wp.ScopedCapture(stream=stream) as capture:
                self._simulate(self.state, self.state_next)
            self._physics_graphs[key] = capture.graph
        with self._profile_stage("physics_graph"):
            wp.capture_launch(self._physics_graphs[key])
        if self.config.substeps % 2:
            self.state, self.state_next = self.state_next, self.state

    def _transition(
        self,
        physical_state: TensorDict,
        mdp_state: TensorDict,
        result: TensorDict,
    ) -> TensorDict:
        """Expose independent successor snapshots for the configured output fields."""
        missing = [name for name in self.output_mdp_fields if name not in mdp_state]
        if missing:
            raise ValueError(f"Unknown output MDP fields: {missing}")
        result["mdp_state"] = mdp_state.select(*self.output_mdp_fields).clone()
        if self.scene.output_physical_fields:
            result["physical_state"] = physical_state.select(
                *self.scene.output_physical_fields
            ).clone()
        return result

    def _reset(
        self,
        env_ids: torch.Tensor | None,
        mdp_state: TensorDict | None,
        *,
        restart_perturbations: bool = False,
        world_mask: torch.Tensor | None = None,
    ) -> tuple[TensorDict, TensorDict]:
        if env_ids is not None and mdp_state is None:
            raise ValueError("A selective reset requires the previous MDP state")
        ids = (
            slice(None)
            if env_ids is None
            else env_ids.to(device=self.device, dtype=torch.long)
        )
        if mdp_state is None:
            mdp_state = self.mdp.initial_state(
                self.num_envs, self.action_dim, self.device
            )
        next_mdp_state, poses = self.mdp.prepare_reset(mdp_state, ids)
        if world_mask is None:
            mask = torch.zeros(self.num_envs + 1, dtype=torch.bool, device=self.device)
            mask[:-1][ids] = True
        else:
            # The captured path generates full-batch candidates. Newton uses an
            # extra false entry for joints without an owning world.
            mask = torch.cat((world_mask, world_mask.new_zeros(1)))
            # Pose writers accept indexed rows. Preserve untouched coordinates
            # while generating fixed-size candidates for graph replay.
            positions = wp.to_torch(self.state.joint_q).view(self.num_envs, -1)
            velocities = wp.to_torch(self.state.joint_qd).view(self.num_envs, -1)
            prior_q, prior_qd = positions.clone(), velocities.clone()
        worlds = mask[:-1]
        for perturbation in self.perturbations.values():
            perturbation.reset(worlds, restart=restart_perturbations)
        for mechanism in self.scene.mechanisms.values():
            mechanism.reset(worlds)
        self._solver.reset(self.state, mask)
        reset_dofs = mask[self._dof_world]
        if self.observables is not None:
            wp.to_torch(self.observables.qfrc_actuator).masked_fill_(reset_dofs, 0)
        # Reset velocities default to zero, independently of model defaults.
        wp.to_torch(self.state.joint_qd).masked_fill_(reset_dofs, 0)
        for name, pose in poses.items():
            entity = self.scene.entities[name]
            entity.write_joint_state(
                self.state, ids, joint_pos=pose.get("joint_pos"), joint_vel=pose.get("joint_vel")
            )
            entity.write_root_state(
                self.state, ids, root_pose=pose.get("root_pose"), root_twist=pose.get("root_twist")
            )
        if world_mask is not None:
            torch.where(worlds[:, None], positions, prior_q, out=positions)
            torch.where(worlds[:, None], velocities, prior_qd, out=velocities)
        joint_mask = mask[self._joint_world]
        newton.eval_fk(
            self.model,
            self.state.joint_q,
            self.state.joint_qd,
            self.state,
            joint_mask=wp.from_torch(joint_mask, dtype=wp.bool),
        )
        self.scene.actions.reset(self.control, self.state, worlds)
        self._refit_camera_bvh()
        for sensor in self.scene.active_sensors.values():
            sensor.reset(self.state, worlds)
        physical_state = self.scene.read(self.state, self.observables)
        next_mdp_state = self.mdp.finalize_reset(physical_state, next_mdp_state, ids)
        if world_mask is not None:
            next_mdp_state = next_mdp_state.where(world_mask, mdp_state)
        result = TensorDict(
            {"observation": self.mdp.compute_observation(physical_state, next_mdp_state)},
            batch_size=[self.num_envs],
            device=self.device,
        )
        result = self._transition(physical_state, next_mdp_state, result)
        if self.nan_guard and world_mask is None:
            check_finite(result, "environment reset", pending=self.pending_checks)
        return next_mdp_state, result

    def _step(self, sim_inputs: TensorDict, mdp_state: TensorDict) -> tuple[TensorDict, TensorDict]:
        if "command" in sim_inputs.keys():
            mdp_state = self._write_command(sim_inputs["command"], mdp_state)
        commanded, action, physical_state = self._physics_step(sim_inputs, mdp_state)
        with self._profile_stage("mdp"):
            next_mdp_state, result = self._mdp_transition(physical_state, mdp_state, action, commanded)
            transition = self._transition(physical_state, next_mdp_state, result)
        if self.nan_guard:
            with self._profile_stage("step_guard"):
                self._check_step(action, transition)
        return next_mdp_state, transition

    def _write_command(self, command: TensorDict, mdp_state: TensorDict) -> TensorDict:
        """Overwrite the MDP's externally owned command fields for this step.

        Returns a new state; the input checkpoint keeps its own tensors.
        """
        fields = self.mdp.command_fields
        unknown = sorted(set(command.keys()) - set(fields))
        if unknown:
            raise ValueError(
                f"{type(self.mdp).__name__} takes no external command {unknown}; "
                f"its command fields are {list(fields)}"
            )
        if self.nan_guard:
            check_finite(command, "environment command input", pending=self.pending_checks)
        written = mdp_state.copy()
        for name, value in command.items():
            if value.shape != mdp_state[name].shape:
                raise ValueError(
                    f"Command {name!r} has shape {tuple(value.shape)}, "
                    f"expected {tuple(mdp_state[name].shape)}"
                )
            written[name] = value.to(device=self.device, dtype=mdp_state[name].dtype)
        return written

    def _physics_step(
        self, sim_inputs: TensorDict, mdp_state: TensorDict
    ) -> tuple[torch.Tensor, torch.Tensor, TensorDict]:
        """Apply the action, advance physics one control step and read the successor physical state.

        Returns the action as commanded, the action as executed after clamping, and the state.
        """
        action = sim_inputs["action"]
        if action.shape != (self.num_envs, self.action_dim):
            raise ValueError(
                f"Expected action shape {(self.num_envs, self.action_dim)}, got {tuple(action.shape)}"
            )
        if self.config.sim_dt != self.scene.sim_dt:
            raise ValueError("Changing sim_dt requires rebuilding the environment")
        if self.perturbations and self.config.substeps * self.config.sim_dt != self.control_dt:
            raise ValueError("Changing control_dt with perturbations requires rebuilding the environment")
        with self._profile_stage("action"):
            commanded = action.to(device=self.device, dtype=torch.float32)
            # Components clamp their slice in place.
            action = commanded.clone()
            self.scene.actions.process_actions(action)
            self.scene.actions.process_commands(mdp_state)
            self.scene.actions.update_control(self.state)
        for perturbation in self.perturbations.values():
            with self._profile_stage("perturbation"):
                perturbation.begin_step(self.state)
        self._advance()
        if self.nan_guard:
            with self._profile_stage("capacity_guard"):
                self._check_capacity()
        self._sample_cameras()
        with self._profile_stage("state_read"):
            physical_state = self.scene.read(self.state, self.observables)
        return commanded, action, physical_state

    def _check_capacity(self) -> None:
        """Reject a physics step in which the solver dropped constraints for lack of capacity."""
        overflow = self._solver.capacity_overflow()
        pairs = getattr(self.collision, "overflow", None)
        pairs = None if pairs is None else wp.to_torch(pairs)
        flags = [value for value in (overflow, pairs) if value is not None]
        if not flags:
            return
        if self.pending_checks is not None:
            # Later physics steps overwrite the solver's buffers.
            overflow = None if overflow is None else overflow.clone()
            pairs = None if pairs is None else pairs.clone()
        settle(
            torch.stack([value.any() for value in flags]).any(),
            lambda: self._report_capacity(overflow, pairs),
            self.pending_checks,
        )

    def _report_capacity(self, overflow: torch.Tensor | None, pairs: torch.Tensor | None) -> None:
        if pairs is not None and bool(pairs.any()):
            raise SolverCapacityError(self.collision.capacity_message)
        if overflow is None or not bool(overflow.any()):
            return
        if isinstance(self._solver, SteelSim):
            try:
                self.sim.check_constraint_capacity()
            except RuntimeError as error:
                raise SolverCapacityError(str(error)) from error
        worlds = overflow.reshape(-1).nonzero().flatten().tolist()
        raise SolverCapacityError(
            f"The solver dropped constraints in worlds {worlds[:8]}{', ...' if len(worlds) > 8 else ''} "
            "because its capacity was exceeded; raise MujocoSimConfig.nconmax and njmax "
            "or SteelSimConfig.articulation_constraint_max. Disable this check with nan_guard=false."
        )

    def _check_step(self, action: torch.Tensor, transition: TensorDict) -> None:
        """Reject a non-finite action input or any non-finite step output."""
        leaves = floating_leaves(TensorDict(
            {"action": action, "next": transition}, batch_size=[self.num_envs]
        ))
        if not leaves:
            return
        joints = {
            name: wp.to_torch(getattr(self.state, name)).view(self.num_envs, -1)
            for name in ("joint_q", "joint_qd")
        }
        if self.pending_checks is not None:
            joints = {name: value.clone() for name, value in joints.items()}
        settle(any_nonfinite(leaves), lambda: self._report_step(action, leaves, joints), self.pending_checks)

    def _report_step(
        self, action: torch.Tensor, leaves: dict[str, torch.Tensor], joints: dict[str, torch.Tensor]
    ) -> None:
        found = nonfinite_rows(leaves)
        if not found:
            return
        worlds = torch.cat([rows for rows in found.values() if rows is not None]).unique()
        if "action" in found:
            note = "The action input was non-finite."
        else:
            magnitude = action[worlds.to(self.device)].abs().amax(-1).tolist()
            note = "Finite actions; max |action| in listed worlds: " + ", ".join(
                f"{world}: {value:.3g}" for world, value in zip(worlds.tolist()[:8], magnitude[:8])
            )
        world = int(worlds[0])
        for name, value in (("action", action), *joints.items()):
            note += f"\nWorld {world} {name}: [" + ", ".join(f"{x:.3g}" for x in value[world].tolist()) + "]"
        raise NonFiniteError("environment step", found, note)

    def _checkpoint_views(self) -> dict[str, torch.Tensor]:
        arrays = {
            name: getattr(self.state, name)
            for name in ("joint_q", "joint_qd")
        }
        if self.observables is not None:
            arrays["qfrc_actuator"] = self.observables.qfrc_actuator
        views = {
            name: wp.to_torch(array).reshape(self.num_envs, -1)
            for name, array in arrays.items()
        }
        views.update(self._solver.checkpoint_views())
        views.update(self.scene.actions.checkpoint_views())
        if (randomization := self.scene.randomization) is not None:
            views.update({
                f"randomization:{name}": value
                for name, value in randomization.values.items()
            })
        views.update(self.scene.checkpoint_views())
        for name, perturbation in self.perturbations.items():
            views.update({
                f"perturbation:{name}:{field}": value
                for field, value in perturbation.checkpoint_views().items()
            })
        return views

    def describe(self) -> str:
        """Summarize the fixed simulator checkpoint, task state, and physical read plan."""
        lines = [f"{self.config.name}  worlds {self.num_envs}", "sim_state"]
        for name, view in self._checkpoint_views().items():
            lines.append(f"  {name}: {tuple(view.shape)} {view.dtype}")
        lines.append("mdp_state")
        lines.extend(_describe_values(self._mdp_schema()))
        lines.append(repr(self.scene.physical_read_plan))
        return "\n".join(lines)

    def _mdp_schema(self) -> TensorDict:
        """Task state as allocated for every world, including reset-filled fields."""
        state = self.mdp.initial_state(self.num_envs, self.action_dim, self.device)
        refresh = getattr(self.mdp, "_refresh_reference", None)
        if refresh is not None:
            refresh(state)
        return state

    def _snapshot(self) -> TensorDict:
        if isinstance(self._solver, SteelSim) and self._solver.patches:
            self._solver.patches.pack()
        return TensorDict(
            {name: view.clone() for name, view in self._checkpoint_views().items()},
            batch_size=[self.num_envs],
            device=self.device,
        )

    def _restore(self, sim_state: TensorDict, env_ids: torch.Tensor | None = None) -> None:
        """Write a checkpoint with one row per world, or per entry of ``env_ids``."""
        views = self._checkpoint_views()
        rows = self.num_envs if env_ids is None else env_ids.numel()
        if sim_state.batch_size != torch.Size([rows]) or set(sim_state.keys()) != set(views):
            raise ValueError("Simulator checkpoint does not match the environment")
        for name, view in views.items():
            value = sim_state[name]
            if (
                value.shape != (rows, *view.shape[1:])
                or value.dtype != view.dtype
                or value.device != view.device
            ):
                raise ValueError(f"Invalid simulator checkpoint field {name!r}")
        if (randomization := self.scene.randomization) is not None:
            values = {
                name: sim_state[f"randomization:{name}"]
                if env_ids is None
                else current.index_copy(0, env_ids, sim_state[f"randomization:{name}"])
                for name, current in randomization.values.items()
            }
            if randomization.restore(values):
                self._solver.refresh_model(randomization.flags)
        patches = self._solver.patches if isinstance(self._solver, SteelSim) else None
        if patches and env_ids is not None:
            # Restoring rebuilds every world's anchors from the packed views.
            patches.pack()
        for name, view in views.items():
            if name.startswith("randomization:"):
                continue
            if env_ids is None:
                view.copy_(sim_state[name])
            else:
                view.index_copy_(0, env_ids, sim_state[name])
        if patches:
            patches.restore()
        # Body pose and twist are forward kinematics of the joint coordinates.
        # Collision reads them before the solver recomputes FK.
        joint_mask = None
        if env_ids is not None:
            # The extra false entry covers joints without an owning world.
            mask = torch.zeros(self.num_envs + 1, dtype=torch.bool, device=self.device)
            mask[env_ids] = True
            joint_mask = wp.from_torch(mask[self._joint_world], dtype=wp.bool)
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state, joint_mask=joint_mask)
        self.scene.actions.restore_outputs(self.control)


class StatefulEnvironment(_EnvironmentCore):
    """Own live physics buffers and MDP state. Resets are always explicit.

    Reset and step outputs include a snapshot of ``mdp_state.episode_step``
    for the returned observation; other MDP and physical fields are opt-in.
    """

    def __init__(
        self, config: EnvironmentConfig, mdp: MDP | None = None, *, nan_guard: bool = True
    ) -> None:
        super().__init__(config, mdp, nan_guard=nan_guard)
        self.mdp_state: TensorDict | None = None
        self._reset_graphs: dict[
            int, tuple[torch.cuda.CUDAGraph, torch.Tensor, TensorDict, TensorDict, TensorDict]
        ] = {}
        # Control steps the collector may run ahead of its checks. Zero checks each step at once.
        self.guard_delay = 0
        self._payment_guard = (
            PaymentGuard(self.mdp.rewards, self.num_envs, self.device) if nan_guard and self.mdp.rewards else None
        )

    @property
    def use_reset_graph(self) -> bool:
        return self.config.graph_capture and self.config.reset_graph and all(
            sensor.supports_reset_graph for sensor in self.scene.active_sensors.values()
        )

    @torch.no_grad()
    def reset_masked(self, mask: torch.Tensor) -> TensorDict:
        """Explicitly reset worlds selected by a device boolean vector, including none."""
        if not self.use_reset_graph or self.mdp_state is None:
            raise RuntimeError("Masked reset requires an initialized environment with reset graphs enabled")
        if mask.shape != (self.num_envs,) or mask.dtype != torch.bool or mask.device != self.device:
            raise ValueError("Expected a boolean vector on the environment device, one entry per world")
        # Odd substep counts alternate the live Newton state buffer.
        key = id(self.state)
        if key not in self._reset_graphs:
            with torch.cuda.device(self.device):
                graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream(device=self.device)
                selected = torch.empty_like(mask)
                memory = self.mdp_state.clone()
                # Switch Warp before capture so its stream wait is outside the graph.
                with wp.ScopedStream(wp.stream_from_torch(stream)), torch.cuda.graph(graph, stream=stream):
                    state, result = self._reset(None, memory, world_mask=selected)
            self._reset_graphs[key] = graph, selected, memory, state, result
        graph, selected, memory, state, result = self._reset_graphs[key]
        selected.copy_(mask)
        memory.copy_(self.mdp_state)
        graph.replay()
        if self.nan_guard:
            check_finite(result, "environment reset", pending=self.pending_checks)
        self.mdp_state = state.clone()
        return result.clone()

    def configure_playback(self, values: dict[str, str]) -> None:
        """Reconfigure the bound task before a full reset or timeline restore."""
        choices = self.mdp.playback_settings()
        if not choices or values.keys() != choices.keys() or any(
            values[key] not in choice.options for key, choice in choices.items()
        ):
            raise ValueError("Invalid task playback settings")
        self.mdp.apply_playback_settings(values)
        # Reset graphs capture Python choices. A fresh state also reruns spawn assignment.
        self._reset_graphs.clear()
        self.mdp_state = None

    @torch.no_grad()
    def reset(self, env_ids: torch.Tensor | None = None) -> TensorDict:
        with self._stream(), self._profile_stage("reset"):
            if env_ids is not None and self.use_reset_graph and self.mdp_state is not None:
                mask = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
                mask[env_ids.to(device=self.device, dtype=torch.long)] = True
                return self.reset_masked(mask)
            self.mdp_state, transition = self._reset(env_ids, self.mdp_state)
            return transition

    @torch.no_grad()
    def reset_to(
        self,
        sim_state: TensorDict,
        mdp_state: TensorDict,
        *,
        env_ids: torch.Tensor | None = None,
    ) -> TensorDict:
        """Restore decision states and return their observations.

        Checkpoints may describe the whole environment or only ``env_ids``.
        The latter is the fast path used by prior-state collection. The
        restored state is not passed through reset randomization.
        """
        if sim_state.batch_size != mdp_state.batch_size:
            raise ValueError("sim_state and mdp_state must have matching batches")
        if env_ids is None and sim_state.batch_size != torch.Size([self.num_envs]):
            raise ValueError("A full checkpoint must contain one state per world")
        if env_ids is not None and sim_state.batch_size not in (torch.Size([self.num_envs]), torch.Size([env_ids.numel()])):
            raise ValueError("A selective checkpoint must be full-batch or match env_ids")
        if self.mdp_state is None:
            raise RuntimeError("Call reset() before reset_to()")
        with self._stream(), self._profile_stage("checkpoint_reset"):
            sim_state, mdp_state = sim_state.to(self.device), mdp_state.to(self.device)
            if env_ids is None:
                self._restore(sim_state)
                self.mdp_state = mdp_state.clone()
            else:
                env_ids = env_ids.to(self.device, torch.long)
                if sim_state.batch_size == torch.Size([self.num_envs]):
                    sim_state, mdp_state = sim_state[env_ids], mdp_state[env_ids]
                self._restore(sim_state, env_ids)
                self.mdp_state = self.mdp_state.clone()
                for key, value in self.mdp_state.items(True, True):
                    value.index_copy_(0, env_ids, mdp_state[key])
            self._refit_camera_bvh()
            if self._payment_guard is not None:
                self._payment_guard.forget(slice(None) if env_ids is None else env_ids)
            physical = self.scene.read(self.state, self.observables)
            result = TensorDict(
                {"observation": self.mdp.compute_observation(physical, self.mdp_state)},
                batch_size=[self.num_envs], device=self.device,
            )
            result = self._transition(physical, self.mdp_state, result)
            if self.nan_guard:
                check_finite(result, "checkpoint reset", pending=self.pending_checks)
            return result

    @torch.no_grad()
    def step_(self, step_inputs: TensorDict) -> TensorDict:
        """Advance physics and attach the true successor to the input transition."""
        if self.mdp_state is None:
            raise RuntimeError("Call reset() before the first step")
        with self._stream():
            self.mdp_state, result = self._step(step_inputs, self.mdp_state)
            if self._payment_guard is not None:
                with self._profile_stage("reward_guard"):
                    self._payment_guard.check(result, pending=self.pending_checks)
            if "next" in step_inputs:
                successor = step_inputs["next"].copy()
                successor.update(result)
                result = successor
            step_inputs["next"] = result
            return step_inputs

    @torch.no_grad()
    def snapshot(self) -> tuple[TensorDict, TensorDict]:
        """Copy the current rigid simulator and MDP state at a decision boundary."""
        if self.model.particle_count:
            raise ValueError("Simulator checkpoints currently support rigid scenes")
        if self.mdp_state is None:
            raise RuntimeError("Call reset() before taking a checkpoint")
        with self._stream():
            return self._snapshot(), self.mdp_state.clone()

    @torch.no_grad()
    def restore(self, sim_state: TensorDict, mdp_state: TensorDict) -> None:
        """Restore a checkpoint from this environment into the live buffers."""
        if self.model.particle_count:
            raise ValueError("Simulator checkpoints currently support rigid scenes")
        if mdp_state.batch_size != torch.Size([self.num_envs]):
            raise ValueError("MDP checkpoint does not match the environment")
        with self._stream():
            next_mdp_state = mdp_state.clone()
            self._restore(sim_state)
            self.mdp_state = next_mdp_state
            if self._payment_guard is not None:
                self._payment_guard.forget()


class StatelessEnvironment(_EnvironmentCore):
    """Use explicit checkpoints and private Newton working buffers.

    A checkpoint is tied to the environment's scene and batch layout. It carries
    Newton's joint coordinates and persistent solver integration buffers. Body
    pose and twist are reconstructed by forward kinematics on restore.
    Steel checkpoints include any persistent friction anchors. Custom MDP
    terms must derive their results from the supplied physical snapshot and MDP state.

    Prefer ``rollout_policy`` and ``rollout_action_sequence`` to ``step``. Each
    ``step`` restores and repeats that kinematics pass.
    """

    def __init__(
        self, config: EnvironmentConfig, mdp: MDP | None = None, *, nan_guard: bool = True
    ) -> None:
        super().__init__(config, mdp, nan_guard=nan_guard)
        if self.model.particle_count:
            raise ValueError("Simulator checkpoints currently support rigid scenes")
        self._mdp_step_compiled = None

    @torch.no_grad()
    def reset(
        self,
        sim_state: TensorDict | None = None,
        mdp_state: TensorDict | None = None,
        *,
        env_ids: torch.Tensor | None = None,
    ) -> tuple[TensorDict, TensorDict, TensorDict]:
        if env_ids is not None and (sim_state is None or mdp_state is None):
            raise ValueError("A selective reset requires both input checkpoints")
        with self._stream():
            if env_ids is not None or (
                sim_state is not None
                and (self.scene.randomization is not None or self.perturbations)
            ):
                with self._profile_stage("checkpoint_restore"):
                    self._restore(sim_state)
            with self._profile_stage("reset"):
                next_mdp_state, transition = self._reset(
                    env_ids, mdp_state, restart_perturbations=sim_state is None,
                )
            with self._profile_stage("checkpoint_snapshot"):
                snapshot = self._snapshot()
            return snapshot, next_mdp_state, transition

    @torch.no_grad()
    def step(
        self, sim_state: TensorDict, mdp_state: TensorDict, sim_inputs: TensorDict
    ) -> tuple[TensorDict, TensorDict, TensorDict]:
        warnings.warn(
            "StatelessEnvironment.step restores the checkpoint and runs forward kinematics on every call. "
            "Use rollout_policy or rollout_action_sequence so a sequence of steps shares one FK pass.",
            UserWarning,
            stacklevel=2,
        )
        with self._stream():
            with self._profile_stage("checkpoint_restore"):
                self._restore(sim_state)
            next_mdp_state, transition = self._step(sim_inputs, mdp_state)
            with self._profile_stage("checkpoint_snapshot"):
                snapshot = self._snapshot()
            return snapshot, next_mdp_state, transition

    @torch.no_grad()
    def rollout_action_sequence(
        self,
        sim_state: TensorDict,
        mdp_state: TensorDict,
        action_sequence: torch.Tensor,
        *,
        initial_output: TensorDict,
        snapshot_final: bool = True,
    ) -> tuple[TensorDict | None, TensorDict, TensorDict]:
        """Run a fixed action sequence from a simulator checkpoint.

        Args:
            sim_state: Full simulator checkpoint for this scene and world layout.
            mdp_state: Full MDP checkpoint at the same instant, batch [num_envs].
            action_sequence: Actions shaped [num_envs, steps, action_dim], with
                at least one step; converted to float32 on the environment device.
            initial_output: Reset or step output corresponding to the checkpoints.
                It supplies the initial observation and optional exposed fields.
            snapshot_final: Whether to return a simulator checkpoint after the
                entire horizon. False avoids the final snapshot copy.

        Returns:
            (final_sim_state, final_mdp_state, transitions). The simulator state
            is None if snapshot_final is false. Transitions have batch size
            [num_envs, steps], with actions and starting fields at the root,
            successors under ``next``, and boolean ``valid`` [num_envs, steps, 1].
            The first ending transition is valid and all later rows are invalid.
            Worlds continue advancing after ending, without reset, so final states
            represent the entire horizon, not individual terminal states.

        Example::

            sim, mdp, output = env.reset()
            actions = torch.zeros(env.num_envs, 4, env.action_dim, device=env.device)
            final_sim, final_mdp, rows = env.rollout_action_sequence(
                sim, mdp, actions, initial_output=output)

        Inputs are not mutated. Calls on the same environment must be sequential.
        See ``rollout_policy`` for further checkpoint and output semantics.
        """
        if (action_sequence.ndim != 3 or action_sequence.shape[0] != self.num_envs
                or action_sequence.shape[2] != self.action_dim):
            raise ValueError("Expected action sequence [num_envs, steps, action_dim]")
        actions = action_sequence.to(device=self.device, dtype=torch.float32)

        def act(step: int, row: TensorDict) -> TensorDict:
            row["action"] = actions[:, step].clone()
            return row

        return self._rollout(sim_state, mdp_state, initial_output, actions.shape[1], act, snapshot_final)

    @torch.no_grad()
    def rollout_rewards(
        self,
        sim_state: TensorDict,
        mdp_state: TensorDict,
        action_sequence: torch.Tensor,
        *,
        compile_mdp: bool = False,
    ) -> TensorDict:
        """Score a fixed action sequence from a checkpoint: rewards and validity only.

        For sampling planners, which need each world's reward per step and
        nothing else. Steps match ``rollout_action_sequence`` but skip
        observations, output snapshots and per-step transition rows.

        Args:
            sim_state: Full simulator checkpoint for this scene and world layout.
            mdp_state: Full MDP checkpoint at the same instant, batch [num_envs].
            action_sequence: Actions shaped [num_envs, steps, action_dim].
            compile_mdp: Fuse the MDP step with ``torch.compile``. Reward terms
                launch many small kernels, which dominate when physics is cheap;
                fusing them can make the step several times faster. The first
                call compiles for a few seconds; results match the eager step to
                float rounding.

        Returns:
            A TensorDict with batch size [num_envs, steps]: reward groups under
            ``reward`` and boolean ``valid`` [num_envs, steps, 1], marking each
            world's rows up to and including its first ending, as in
            ``rollout_action_sequence``. Worlds keep simulating after ending.

        Inputs are not mutated. Calls on the same environment must be sequential.
        """
        if (action_sequence.ndim != 3 or action_sequence.shape[0] != self.num_envs
                or action_sequence.shape[2] != self.action_dim):
            raise ValueError("Expected action sequence [num_envs, steps, action_dim]")
        if mdp_state.batch_size != torch.Size([self.num_envs]):
            raise ValueError("MDP checkpoint does not match the environment")
        actions = action_sequence.to(device=self.device, dtype=torch.float32)
        steps = actions.shape[1]
        with self._stream():
            with self._profile_stage("checkpoint_restore"):
                self._restore(sim_state)
            current_mdp = mdp_state.clone()
            valid = torch.ones(self.num_envs, steps, 1, dtype=torch.bool, device=self.device)
            reward = None
            mdp_step = self._compiled_mdp_step() if compile_mdp else partial(self.mdp.step, observe=False)
            for step in range(steps):
                commanded, action, physical_state = self._physics_step(
                    TensorDict({"action": actions[:, step]}, [self.num_envs]), current_mdp
                )
                with self._profile_stage("mdp"):
                    current_mdp, result = mdp_step(physical_state, current_mdp, action, commanded)
                if self.nan_guard:
                    self._check_step(action, result)
                if reward is None:
                    reward = TensorDict(
                        {name: torch.empty(self.num_envs, steps, *value.shape[1:], dtype=value.dtype, device=self.device)
                         for name, value in result["reward"].items()},
                        batch_size=[self.num_envs, steps],
                    )
                for name, value in result["reward"].items():
                    reward[name][:, step] = value
                if step + 1 < steps:
                    valid[:, step + 1] = valid[:, step] & ~result["done"]
        return TensorDict({"reward": reward, "valid": valid}, batch_size=[self.num_envs, steps])

    def _compiled_mdp_step(self) -> Callable[[TensorDict, TensorDict, torch.Tensor], tuple[TensorDict, TensorDict]]:
        if self._mdp_step_compiled is None:
            self._mdp_step_compiled = torch.compile(partial(self.mdp.step, observe=False), dynamic=False)
        return self._mdp_step_compiled

    @torch.no_grad()
    def rollout_policy(
        self,
        sim_state: TensorDict,
        mdp_state: TensorDict,
        policy: Callable[[TensorDict], TensorDict],
        *,
        initial_output: TensorDict,
        steps: int,
        snapshot_final: bool = True,
    ) -> tuple[TensorDict | None, TensorDict, TensorDict]:
        """Run a policy from a simulator checkpoint without resetting.

        Args:
            sim_state: Full simulator checkpoint for this scene and world layout.
            mdp_state: Full MDP checkpoint at the same instant, batch [num_envs].
            policy: Callable receiving a fresh TensorDict with the current
                observation and exposed MDP/physical fields. It returns a
                TensorDict containing ``action`` [num_envs, action_dim] and may
                add learner fields. The caller owns policy RNG, recurrent state,
                and normalization mode. The learner's ``record`` is not called.
            initial_output: Reset or step output corresponding to the checkpoints;
                its observation supplies the first policy input. Passing the
                recorded output preserves sensor observations exactly.
            steps: Positive number of control steps to simulate.
            snapshot_final: Whether to copy the final simulator checkpoint.

        Returns:
            (final_sim_state, final_mdp_state, transitions). The simulator state
            is None when snapshot_final is false. Transitions have batch size
            [num_envs, steps], with policy inputs and action at the root and true
            successors under ``next``. Boolean ``valid`` [num_envs, steps, 1]
            includes each world's first terminated or truncated row; later rows
            are invalid. The learner chooses how to bootstrap at each ending.

        Example::

            sim, mdp, output = env.reset()
            final_sim, final_mdp, rows = env.rollout_policy(
                sim, mdp, policy.act, initial_output=output, steps=4,
                snapshot_final=False)

        All worlds continue simulating for the full horizon after ending, without
        reset. Final states describe that horizon, not the first ending; use the
        last valid successor observation for bootstrapping. Inputs are not mutated
        and retained outputs own their storage. Checkpoints must come from an
        environment with this config; their rows may be selected or repeated
        across different ``num_envs`` (see docs/simulation.md). Calls on the
        same instance must be sequential because working buffers are shared.
        Execution uses no gradients. Configured physics capture still applies,
        but the policy and full rollout loop are not captured here.
        """
        return self._rollout(sim_state, mdp_state, initial_output, steps,
                             lambda step, row: policy(row), snapshot_final)

    def _rollout(
        self,
        sim_state: TensorDict,
        mdp_state: TensorDict,
        initial_output: TensorDict,
        steps: int,
        act: Callable[[int, TensorDict], TensorDict],
        snapshot_final: bool,
    ) -> tuple[TensorDict | None, TensorDict, TensorDict]:
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("Rollout steps must be a positive integer")
        if mdp_state.batch_size != torch.Size([self.num_envs]):
            raise ValueError("MDP checkpoint does not match the environment")
        if initial_output.batch_size != torch.Size([self.num_envs]) or "observation" not in initial_output:
            raise ValueError("Expected an initial output with observations and batch size [num_envs]")
        fields = ("observation", "mdp_state", "physical_state")
        with self._stream():
            with self._profile_stage("checkpoint_restore"):
                self._restore(sim_state)
            current_output = initial_output.select(*fields, strict=False).clone()
            current_mdp = mdp_state.clone()
            valid = torch.ones(self.num_envs, 1, dtype=torch.bool, device=self.device)
            rows = []
            for step in range(steps):
                row = act(step, current_output.clone())
                if row.batch_size != torch.Size([self.num_envs]):
                    raise ValueError("Policy output must have batch size [num_envs]")
                current_mdp, successor = self._step(row, current_mdp)
                row["next"] = successor
                row["valid"] = valid.clone()
                # Callbacks may return views into reusable policy buffers.
                rows.append(row.clone())
                valid = valid & ~successor["done"]
                current_output = successor.select(*fields, strict=False)
            final_sim = None
            if snapshot_final:
                with self._profile_stage("checkpoint_snapshot"):
                    final_sim = self._snapshot()
            return final_sim, current_mdp.clone(), torch.stack(rows, dim=1)
