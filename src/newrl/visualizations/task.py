"""Renderer-independent task and sensor markers and the browser playback adapter."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, Self, TYPE_CHECKING

import torch

from .markers import Marker, RobotGhost
from newrl.sensors.contact import ContactSensor

if TYPE_CHECKING:
    from tensordict import TensorDict
    from torch import Tensor

    from newrl.env import StatefulEnvironment
    from newrl.scene import Scene
    from .browser import BrowserViewer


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


class TrajectoryHistory:
    """The latest positions of one trajectory marker per world, oldest first.

    Appending skips a position within ``min_step`` of the previous one, so a
    frame redrawn while paused, a second publish of the same decision, and a
    robot standing still all leave the trail unchanged. Non-finite positions
    are skipped. A full trail drops its oldest position.
    """

    def __init__(self, length: int, min_step: float = 1e-3) -> None:
        self.length = length
        self.min_step = min_step
        self.positions: Tensor | None = None
        self.counts: Tensor | None = None

    def clear(self) -> None:
        if self.counts is not None:
            self.counts.zero_()

    def append(self, position: Tensor, restart: Tensor) -> None:
        """Add ``position`` ``[num_worlds, 3]``, first emptying the ``restart`` worlds."""
        if self.positions is None:
            self.positions = position.new_zeros((position.shape[0], self.length, 3))
            self.counts = torch.zeros(position.shape[0], dtype=torch.long, device=position.device)
        positions, counts = self.positions, self.counts
        counts.masked_fill_(restart.reshape(-1), 0)
        rows = torch.arange(position.shape[0], device=position.device)
        last = positions[rows, (counts - 1).clamp_min(0)]
        moved = (position - last).norm(dim=-1) > self.min_step
        add = ((counts == 0) | moved) & position.isfinite().all(dim=-1)
        full = add & (counts == self.length)
        positions[full] = positions[full].roll(-1, dims=1)
        slots = counts.clamp_max(self.length - 1)
        positions[rows[add], slots[add]] = position[add].to(positions.dtype)
        counts.copy_(torch.where(add, (counts + 1).clamp_max(self.length), counts))


class TaskVisualizationPlayback:
    """Read task marker inputs only when publishing a viewport frame.

    Markers come from the task, its sensors, its perturbations, and the policy.
    Policy-side terms read the fields the learner published under
    ``visualization`` in its latest ``act``, which the play loop hands over with
    ``set_inputs``; the environment never stores them.
    """

    def __init__(
        self, env: StatefulEnvironment, viewer: BrowserViewer, policy: object | None = None
    ) -> None:
        self.env = env
        self.viewer = viewer
        self.perturbation_markers = tuple(
            overlay
            for name, source in env.perturbations.items()
            for overlay in source.visualizations(name)
        )
        labeled = [(term, "Task") for term in env.mdp.visualizations()]
        active_sensors = set(env.scene.physical_read_plan) | set(env.scene.cameras)
        with env._stream():
            for name, sensor in env.scene.sensors.items():
                visualize = getattr(sensor, "visualizations", None)
                if visualize is None:
                    continue
                sensor_components = visualize(name)
                if not sensor_components:
                    continue
                if name not in active_sensors:
                    if isinstance(sensor, ContactSensor):
                        raise ValueError(f"Contact visualization requires solver contact tracking for {name}")
                    sensor.initialize(env.scene)
                    active_sensors.add(name)
                labeled.extend((term, "Sensors") for term in sensor_components)
            visualize_policy = getattr(policy, "visualizations", None)
            if visualize_policy is not None:
                labeled.extend((term, "Estimators") for term in visualize_policy())
            self.components = tuple(
                (term._initialize(env.scene), getattr(term, "section", default))
                for term, default in labeled
            )
        self.input_keys = tuple(dict.fromkeys(
            key for term, _ in self.components for key in term.input_fields
        ))
        self.inputs: TensorDict | None = None
        self.field_plan = env.scene.resolve_physical_fields(
            set().union(*(term.physical_fields for term, _ in self.components))
        )
        for name, fields in self.field_plan.items():
            if name in env.scene.sensors and name not in active_sensors:
                raise ValueError(f"Task visualization requires an active sensor: {name}")
            if "joint_torque" in fields and not env.scene.needs_torque:
                raise ValueError("Task visualization requires joint torque in the environment read plan")
        self.ghosts = set()
        for term, section in self.components:
            for marker in term.markers:
                if isinstance(marker, RobotGhost):
                    body_ids = env.scene.entities[marker.entity].body_indices[0].tolist()
                    self.viewer.add_ghost(marker, body_ids, section=section)
                    self.ghosts.add(marker.name)
                else:
                    self.viewer.add_marker(marker, section=section)
        for marker, _ in self.perturbation_markers:
            self.viewer.add_marker(marker, section="Scene")
        self.trajectories = {
            marker.name: TrajectoryHistory(marker.length)
            for term, _ in self.components
            for marker in term.markers
            if isinstance(marker, Marker) and marker.kind == "trajectory"
        }
        self.curves = {
            marker.name
            for term, _ in self.components
            for marker in term.markers
            if isinstance(marker, Marker) and marker.kind == "bezier"
        }

    def set_inputs(self, decision: TensorDict) -> None:
        """Keep a copy of the marker inputs a learner published in the latest decision.

        The copy is taken because published values may share storage with the
        carry, which the play loop overwrites in place for the worlds it resets
        before the frame is drawn.
        """
        if not self.input_keys:
            return
        published = decision.get(VISUALIZATION_INPUTS, None)
        if published is None:
            raise KeyError(
                f"Policy markers need {list(self.input_keys)} under "
                f"{VISUALIZATION_INPUTS!r} in the output of act"
            )
        missing = [key for key in self.input_keys if key not in published.keys()]
        if missing:
            raise KeyError(f"Published visualization inputs are missing {missing}")
        self.inputs = published.select(*self.input_keys).clone()

    def update(self, *, jump: bool = False) -> None:
        """Sample every marker from the current state and hand it to the viewer.

        ``jump`` marks a discontinuity in playback time, such as restoring a
        timeline branch, and empties every trajectory before sampling.
        """
        if jump:
            for history in self.trajectories.values():
                history.clear()
        if not self.components and not self.perturbation_markers:
            return
        env = self.env
        with env._stream():
            if self.components:
                physical = env.scene.read(env.state, env.observables, field_plan=self.field_plan)
                for term, _ in self.components:
                    if term.input_fields and self.inputs is None:
                        continue
                    for name, sample in term.sample(
                        physical, env.mdp_state.select(*term.mdp_fields), self.inputs
                    ).items():
                        if name in self.trajectories:
                            history = self.trajectories[name]
                            history.append(*sample)
                            self.viewer.set_marker_trajectory(name, history.positions, history.counts)
                        elif name in self.curves:
                            self.viewer.set_marker_curves(name, *sample)
                        elif isinstance(sample, tuple):
                            self.viewer.set_marker_points(name, *sample)
                        elif name in self.ghosts:
                            self.viewer.set_ghost_poses(name, sample)
                        else:
                            self.viewer.set_marker_vectors(name, sample)
            for marker, sample in self.perturbation_markers:
                self.viewer.set_marker_vectors(marker.name, sample(env.state))
