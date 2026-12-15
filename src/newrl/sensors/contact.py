"""Reduce solved contacts to per-body sensor readings."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import newton
import torch
import warp as wp
from tensordict import TensorDict

from newrl.utils.string import resolve_scene_names

from newrl.core.sensors import Sensor, SensorConfig

if TYPE_CHECKING:
    from newrl.core.scene import Entity, Scene
    from newrl.core.visualization import TaskVisualization



@dataclass(frozen=True)
class ContactSensorConfig(SensorConfig):
    entity: str
    body_names: str | tuple[str, ...]
    load_threshold: float = 1.0  # N
    track_first_contact: bool = False  # first_contact + impact_force_w
    track_air_time: bool = False
    track_contact_pose: bool = False

    counterpart: str | None = None  # None selects terrain shapes.
    terrain_groups: tuple[str, ...] = ()  # Empty selects all terrain shapes.

    def __post_init__(self) -> None:
        if self.terrain_groups and self.counterpart is not None:
            raise ValueError("terrain_groups cannot be combined with an entity counterpart")
        if not 0.0 < self.load_threshold < float("inf"):
            raise ValueError("load_threshold must be positive and finite")

    @override
    def build(self, scene: "Scene") -> "ContactSensor":
        return ContactSensor(self, scene.entities[self.entity])


@wp.kernel
def _accumulate_forces(
    matrix: wp.array2d[wp.vec3],
    threshold: float,
    weight: float,
    substep_force: wp.array[wp.vec3],
    force: wp.array[wp.vec3],
    loaded: wp.array[wp.bool],
) -> None:
    """Sum one substep's solved force per body and fold it into the control-step readings."""
    row = wp.tid()
    total = wp.vec3(0.0)
    for column in range(matrix.shape[1]):
        total += matrix[row, column]
    substep_force[row] = total
    force[row] += weight * total
    if wp.length(total) > threshold:
        loaded[row] = True


@wp.kernel
def _update_contact_history(
    force: wp.array[wp.vec3],
    positions: wp.array2d[wp.vec3],
    weights: wp.array2d[wp.float32],
    threshold: float,
    dt: float,
    track_air: bool,
    track_pose: bool,
    body_q: wp.array[wp.transform],
    body_ids: wp.array[wp.int32],
    previous: wp.array[wp.bool],
    first: wp.array[wp.bool],
    impact_force: wp.array[wp.vec3],
    current_air: wp.array[wp.float32],
    last_air: wp.array[wp.float32],
    current_contact: wp.array[wp.float32],
    last_contact: wp.array[wp.float32],
    current_pose: wp.array[wp.transform],
    current_valid: wp.array[wp.bool],
    last_pose: wp.array[wp.transform],
    last_valid: wp.array[wp.bool],
) -> None:
    i = wp.tid()
    loaded = wp.length(force[i]) > threshold
    touchdown = loaded and not previous[i]
    liftoff = previous[i] and not loaded
    if touchdown:
        first[i] = True
        impact_force[i] += force[i]
        if track_air:
            last_air[i] = current_air[i]
    if liftoff and track_air:
        last_contact[i] = current_contact[i]
    if track_pose:
        if loaded:
            weighted = wp.vec3(0.0)
            total = float(0.0)  # noqa: UP018 - mutable Warp variable
            for j in range(positions.shape[1]):
                w = weights[i, j]
                weighted += positions[i, j] * w
                total += w
            if total > 0.0:
                current_pose[i] = wp.transform(
                    weighted / total, wp.transform_get_rotation(body_q[body_ids[i]])
                )
                current_valid[i] = True
        if liftoff:
            last_pose[i] = current_pose[i]
            last_valid[i] = current_valid[i]
    if track_air:
        if loaded:
            current_air[i] = 0.0
            current_contact[i] += dt
        else:
            current_air[i] += dt
            current_contact[i] = 0.0
    previous[i] = loaded


class ContactSensor(Sensor):
    """Per-body contact readings over one control step.

    Always published:

    * ``force_w``: world-frame force averaged over every physics substep
      (impulse per control period). Includes stance load.
    * ``loaded``: true if any substep exceeded ``load_threshold``.

    When contact history is enabled (first-contact, air-time, or contact-pose
    tracking), also published:

    * ``first_contact``: true if any substep was an unloaded-to-loaded
      transition. A boolean event flag, not a force.
    * ``impact_force_w``: unweighted sum of substep forces on those
      transitions only. Stance substeps are omitted, so this is the landing
      impulse rather than ``force_w`` gated by ``first_contact``.

    ``track_air_time`` publishes ``current_air_time`` and
    ``current_contact_time``, the time since the last transition, plus
    ``last_air_time`` and ``last_contact_time``, the duration of the most
    recently completed swing and stance. Each pair holds a single phase: the
    current time of the phase a foot is not in stays at zero.

    Contact pose (when ``track_contact_pose``): Isaac-style current vs last.
    ``current_contact_pose_w`` is the force-weighted midpoint of this stance
    (refreshed every loaded substep). ``last_contact_pose_w`` is that pose
    committed on lift-off, so during a stance it is the *previous* stance
    point. ``*_valid`` is false until the corresponding sample exists.

    History advances on every substep's own force. Reset clears selected rows.
    """

    @property
    @override
    def fields(self) -> tuple[str, ...]:
        result = ["force_w", "loaded"]
        if self.track_history:
            result.extend(("first_contact", "impact_force_w"))
        if self.config.track_air_time:
            result.extend((
                "current_air_time", "last_air_time",
                "current_contact_time", "last_contact_time",
            ))
        if self.config.track_contact_pose:
            result.extend((
                "current_contact_pose_w", "current_contact_pose_valid",
                "last_contact_pose_w", "last_contact_pose_valid",
            ))
        return tuple(result)

    @property
    def track_history(self) -> bool:
        return (
            self.config.track_first_contact
            or self.config.track_air_time
            or self.config.track_contact_pose
        )

    def __init__(self, config: ContactSensorConfig, entity: "Entity") -> None:
        self.config = config
        indices, names = entity.find_bodies(config.body_names)
        self.local_indices = tuple(indices)
        self.body_names = tuple(names)
        self.body_ids = entity.body_indices[:, indices]

    def find_bodies(
        self, names: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        """Return sensor-local body indices and labels matching the queries."""
        indices = resolve_scene_names(names, self.body_names, preserve_order)
        return indices, [self.body_names[index] for index in indices]

    def visualizations(self, name: str) -> tuple["TaskVisualization", ...]:
        from newrl.visualizations.contact import ContactPositions

        return (ContactPositions(name),) if self.config.track_contact_pose else ()

    @override
    def initialize(self, scene: "Scene") -> None:
        model = scene.model
        counterpart = self.config.counterpart
        if counterpart is None:
            shapes = scene.terrain_shapes
            if self.config.terrain_groups:
                groups = scene.terrain.shape_groups
                selected = set()
                for name in self.config.terrain_groups:
                    if not groups.get(name):
                        raise ValueError(f"Missing or empty terrain shape group {name!r}")
                    selected.update(groups[name])
                if not selected.issubset(shapes):
                    raise ValueError("Terrain group contains a non-terrain shape")
                shapes = sorted(selected)
            targets = {"counterpart_shapes": shapes}
        else:
            if counterpart not in scene.entities:
                raise ValueError(f"Unknown contact counterpart {counterpart!r}")
            targets = {"counterpart_bodies": scene.entities[counterpart].body_indices.flatten().tolist()}
        self.sensor = newton.sensors.SensorContact(
            model,
            sensing_bodies=self.body_ids.flatten().tolist(),
            **targets,
            measure_total=False,
        )
        count = self.body_ids.numel()
        self.substep_force = wp.zeros(count, dtype=wp.vec3, device=model.device)
        self.force = wp.zeros(count, dtype=wp.vec3, device=model.device)
        self.loaded = wp.zeros(count, dtype=wp.bool, device=model.device)
        self.history = {}
        self._sensing_bodies = (
            wp.from_torch(self.body_ids.reshape(-1).to(torch.int32), dtype=wp.int32)
            if self.track_history
            else None
        )
        if self.track_history:
            for name, dtype in (
                ("previous_loaded", wp.bool),
                ("first_contact", wp.bool),
                ("impact_force_w", wp.vec3),
                ("current_air_time", wp.float32),
                ("last_air_time", wp.float32),
                ("current_contact_time", wp.float32),
                ("last_contact_time", wp.float32),
                ("current_contact_pose_w", wp.transform),
                ("current_contact_pose_valid", wp.bool),
                ("last_contact_pose_w", wp.transform),
                ("last_contact_pose_valid", wp.bool),
            ):
                self.history[name] = wp.zeros(
                    self.body_ids.numel(), dtype=dtype, device=model.device
                )

    def force_view(self) -> torch.Tensor:
        return wp.to_torch(self.force).reshape(*self.body_ids.shape, 3)

    @override
    def checkpoint_views(self) -> dict[str, torch.Tensor]:
        views = {
            "force": self.force_view(),
            "loaded": wp.to_torch(self.loaded).reshape(*self.body_ids.shape, 1),
        }
        views.update(
            {
                name: wp.to_torch(value).reshape(*self.body_ids.shape, -1)
                for name, value in self.history.items()
            }
        )
        return views

    @override
    def reset(self, state: newton.State, mask: torch.Tensor) -> None:
        for view in self.checkpoint_views().values():
            view.masked_fill_(mask[:, None, None], 0)

    def begin_step(self) -> None:
        self.force.zero_()
        self.loaded.zero_()
        if self.track_history:
            self.history["first_contact"].zero_()
            self.history["impact_force_w"].zero_()

    def update(
        self,
        contacts: newton.Contacts | None,
        observables: newton.solvers.SolverMuJoCo.Observables | newton.solvers.SolverSteel.Observables | None,
        state: newton.State,
        dt: float,
        weight: float,
    ) -> None:
        """Read one substep's contacts; ``weight`` is this substep's share of the control step."""
        self.sensor.update(
            state if self.config.track_contact_pose else None,
            contacts,
            observables=observables,
        )
        wp.launch(
            _accumulate_forces,
            dim=self.force.size,
            inputs=[self.sensor.force_matrix, self.config.load_threshold, weight],
            outputs=[self.substep_force, self.force, self.loaded],
            device=self.force.device,
        )
        if self.track_history:
            wp.launch(
                _update_contact_history,
                dim=self.force.size,
                inputs=[
                    self.substep_force,
                    self.sensor.position_matrix,
                    self.sensor._position_weight,
                    self.config.load_threshold,
                    dt,
                    self.config.track_air_time,
                    self.config.track_contact_pose,
                    state.body_q,
                    self._sensing_bodies,
                    *self.history.values(),
                ],
                device=self.force.device,
            )

    @override
    def read(self, state: newton.State, fields: tuple[str, ...]) -> TensorDict:
        force = self.force_view()
        values = {}
        if "force_w" in fields:
            values["force_w"] = force.clone()
        if "loaded" in fields:
            values["loaded"] = wp.to_torch(self.loaded).reshape(self.body_ids.shape).clone()
        history_views = self.checkpoint_views() if self.history else {}
        for name in fields:
            if name in self.history and name != "previous_loaded":
                view = history_views[name]
                values[name] = (
                    view if name in (
                        "current_contact_pose_w", "last_contact_pose_w", "impact_force_w",
                    ) else view.squeeze(-1)
                ).clone()
        return TensorDict(
            values, batch_size=self.body_ids.shape[:1], device=force.device
        )
