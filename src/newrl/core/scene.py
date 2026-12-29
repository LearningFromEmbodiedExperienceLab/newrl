"""Build batched Newton worlds and expose named entity tensors."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from random import Random
from types import SimpleNamespace
from typing import TYPE_CHECKING

import newton
import torch
import warp as wp
from tensordict import TensorDict

from newrl.core.mdp import ActionLayout
from newrl.core.objects import ObjectVariants
from newrl.randomization import DomainRandomization
from newrl.core.robots import scalar_joints
from newrl.sensors import FrameCamera, HeightMap, ContactSensor
from newrl.core.sensors import Sensor
from newrl.core.terrain import TERRAIN_CONTACT_DAMPING, TERRAIN_CONTACT_STIFFNESS, Terrain, TerrainConfig
from newrl.collision import TerrainGridCollisionConfig
from newrl.terrains import GeneratedTerrainConfig, PlaneTerrainConfig, static_terrain_warp_mesh, warp_mesh
from newrl.core.mechanisms import Mechanism, apply_mechanisms
from newrl.utils.math import quat_mul, quat_rotate
from newrl.utils.symmetry import SymmetryTransform
from newrl.utils.string import resolve_scene_names

if TYPE_CHECKING:
    from newrl.core.configs import EnvironmentConfig
    from newrl.core.mdp import MDP

# Physical fields every entity supports, besides its model parameters.
_ENTITY_FIELDS = frozenset({
    "joint_pos", "joint_vel", "body_pose_w", "body_twist_w", "projected_gravity",
})


@dataclass(frozen=True)
class Sites:
    """Bound reference points, indexed by world and site, with XYZW rotations."""

    bodies: torch.Tensor
    local_pose: torch.Tensor
    body_com: torch.Tensor

    def pose(self, state: newton.State) -> torch.Tensor:
        body = wp.to_torch(state.body_q)[self.bodies]
        rotation = body[..., 3:]
        position = body[..., :3] + quat_rotate(rotation, self.local_pose[..., :3])
        return torch.cat((position, quat_mul(rotation, self.local_pose[..., 3:])), -1)

    def jacobian(self, model: newton.Model, state: newton.State) -> torch.Tensor:
        """World point Jacobians [world, site, 6, max_dofs] in articulation order.

        Angular rows are unchanged. Linear rows shift from the body COM to
        the site, with zero padding for shorter articulations.
        """
        joint = torch.full((model.body_count,), -1, device=self.bodies.device, dtype=torch.long)
        joint[wp.to_torch(model.joint_child).long()] = torch.arange(model.joint_count, device=joint.device)
        parent = joint[self.bodies]
        articulation = wp.to_torch(model.joint_articulation)[parent].long()
        link = parent - wp.to_torch(model.articulation_start)[articulation]
        matrix = wp.to_torch(newton.eval_jacobian(model, state)).unflatten(1, (-1, 6))
        linear, angular = matrix[articulation, link].chunk(2, -2)
        rotation = wp.to_torch(state.body_q)[self.bodies][..., 3:]
        arm = quat_rotate(rotation, self.local_pose[..., :3] - self.body_com)
        return torch.cat((linear + torch.linalg.cross(angular, arm.unsqueeze(-1), dim=-2), angular), -2)

    def twist(self, state: newton.State) -> torch.Tensor:
        """World velocity at the site origin, followed by angular velocity."""
        rotation = wp.to_torch(state.body_q)[self.bodies][..., 3:]
        arm = quat_rotate(rotation, self.local_pose[..., :3] - self.body_com)
        velocity = wp.to_torch(state.body_qd)[self.bodies]
        omega = velocity[..., 3:]
        return torch.cat((velocity[..., :3] + torch.linalg.cross(omega, arm), omega), -1)


@dataclass(kw_only=True)
class Entity:
    joint_names: tuple[str, ...]
    body_names: tuple[str, ...]
    joint_q_indices: torch.Tensor
    joint_qd_indices: torch.Tensor
    body_indices: torch.Tensor
    root_q_indices: torch.Tensor | None
    default_position: torch.Tensor
    joint_mirror: dict[str, tuple[str, int]] = field(default_factory=dict)
    body_mirror: dict[str, tuple[str, int]] = field(default_factory=dict)
    root_qd_indices: torch.Tensor | None = None
    model_parameters: dict[str, torch.Tensor] = field(default_factory=dict)

    site_names: tuple[str, ...] = ()
    site_indices: torch.Tensor | None = None

    def find_sites(self, names: str | Sequence[str], preserve_order: bool = False):
        """Resolve entity-local site indices and labels, like find_bodies."""
        indices = resolve_scene_names(names, self.site_names, preserve_order)
        return indices, [self.site_names[index] for index in indices]

    def bind_sites(self, model: newton.Model, names: str | Sequence[str]) -> Sites:
        """Resolve fixed site transforms once, preserving requested channel order."""
        indices, _ = self.find_sites(names, preserve_order=True)
        shapes = self.site_indices[:, indices]
        bodies = wp.to_torch(model.shape_body)[shapes].long()
        return Sites(bodies, wp.to_torch(model.shape_transform)[shapes], wp.to_torch(model.body_com)[bodies])

    def write_joint_state(
        self, state: newton.State, env_ids: torch.Tensor | slice, *,
        joint_pos: torch.Tensor | None = None, joint_vel: torch.Tensor | None = None,
    ) -> None:
        """Write selected worlds' scalar joint coordinates in entity order."""
        if joint_pos is not None:
            wp.to_torch(state.joint_q)[self.joint_q_indices[env_ids]] = joint_pos
        if joint_vel is not None:
            wp.to_torch(state.joint_qd)[self.joint_qd_indices[env_ids]] = joint_vel

    def write_root_state(
        self, state: newton.State, env_ids: torch.Tensor | slice, *,
        root_pose: torch.Tensor | None = None, root_twist: torch.Tensor | None = None,
    ) -> None:
        """Write world XYZ/XYZW pose and world COM linear/angular velocity."""
        if (root_pose is not None and self.root_q_indices is None) or (
            root_twist is not None and self.root_qd_indices is None
        ):
            raise ValueError("Writing root state requires an entity with one free root")
        if root_pose is not None:
            wp.to_torch(state.joint_q)[self.root_q_indices[env_ids]] = root_pose
        if root_twist is not None:
            wp.to_torch(state.joint_qd)[self.root_qd_indices[env_ids]] = root_twist

    def find_bodies(
        self, names: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        """Return entity-local body indices and labels matching the queries."""
        indices = resolve_scene_names(names, self.body_names, preserve_order)
        return indices, [self.body_names[index] for index in indices]

    def root_body_index(self, model: newton.Model) -> int:
        """Entity-local index of the free-root child body."""
        if self.root_q_indices is None:
            raise ValueError("Entity has no free root joint")
        root_start = self.root_q_indices[0, 0]
        starts = wp.to_torch(model.joint_q_start)[:model.joint_count]
        root_joint = (starts == root_start) & (
            wp.to_torch(model.joint_type) == int(newton.JointType.FREE)
        )
        (base,) = wp.to_torch(model.joint_child)[root_joint].tolist()
        (slot,) = (self.body_indices[0] == base).nonzero(as_tuple=True)[0].tolist()
        return slot

    def find_joints(
        self, names: str | Sequence[str], preserve_order: bool = False
    ) -> tuple[list[int], list[str]]:
        """Return entity-local scalar joint indices and labels matching the queries."""
        indices = resolve_scene_names(names, self.joint_names, preserve_order)
        return indices, [self.joint_names[index] for index in indices]

    def joint_symmetry_transform(self) -> SymmetryTransform:
        return SymmetryTransform.from_names(self.joint_names, self.joint_mirror)

    def body_symmetry_transform(
        self, indices: Sequence[int], component_signs: tuple[int, ...]
    ) -> SymmetryTransform:
        labels = [self.body_names[index] for index in indices]
        return SymmetryTransform.from_names(labels, self.body_mirror, component_signs)

    def read(
        self,
        state: newton.State,
        fields: Sequence[str],
        observables: newton.solvers.SolverMuJoCo.Observables | SimpleNamespace | None = None,
    ) -> TensorDict:
        # Advanced indexing produces snapshots, safe across state-buffer swaps.
        sources = {
            "joint_pos": (state.joint_q, self.joint_q_indices),
            "joint_vel": (state.joint_qd, self.joint_qd_indices),
            "body_pose_w": (state.body_q, self.body_indices),
            "body_twist_w": (state.body_qd, self.body_indices),
        }
        values = {
            name: self.model_parameters[name]
            for name in fields
            if name in self.model_parameters
        }
        if "projected_gravity" in fields:
            pose = wp.to_torch(state.body_q)[self.body_indices]
            axis = -pose[..., 3:6]
            gravity = torch.zeros_like(axis)
            gravity[..., 2] = -1.0
            cross = 2.0 * torch.linalg.cross(axis, gravity)
            values["projected_gravity"] = (
                gravity + pose[..., 6:7] * cross + torch.linalg.cross(axis, cross)
            )
            if "body_pose_w" in fields:
                values["body_pose_w"] = pose
        if "joint_torque" in fields:
            if observables is None or observables.qfrc_actuator is None:
                raise RuntimeError(
                    "Joint torque requires the solver actuator-force observable"
                )
            sources["joint_torque"] = (observables.qfrc_actuator, self.joint_qd_indices)
        return TensorDict(
            {
                name: values[name]
                if name in values
                else wp.to_torch(sources[name][0])[sources[name][1]]
                for name in fields
            },
            batch_size=[len(self.joint_q_indices)],
            device=self.joint_q_indices.device,
        )


@dataclass(kw_only=True)
class RobotEntity(Entity):
    joint_target_indices: torch.Tensor

    def write_joint_target(
        self, control: newton.Control, env_ids: torch.Tensor | slice, *,
        joint_pos: torch.Tensor | float | None = None,
        joint_vel: torch.Tensor | float | None = None,
    ) -> None:
        """Write position and/or velocity targets in entity order for the selected worlds."""
        if joint_pos is not None:
            wp.to_torch(control.joint_target_q)[self.joint_target_indices[env_ids]] = joint_pos
        if joint_vel is not None:
            wp.to_torch(control.joint_target_qd)[self.joint_qd_indices[env_ids]] = joint_vel


class PhysicalReadPlan(dict):
    """Per-entity fields to copy, and the MDP terms that consume each field.

    Compares equal to a plain dict of the same fields. ``dependencies`` maps
    ``(entity, field)`` to term labels such as ``observation/proprio/joint_pos``.
    ``undeclared`` lists terms that declare no fields and therefore keep every
    supported field in the plan.
    """

    def __init__(
        self,
        fields: dict[str, tuple[str, ...]],
        dependencies: dict[tuple[str, str], tuple[str, ...]],
        undeclared: tuple[str, ...] = (),
    ) -> None:
        super().__init__(fields)
        self.dependencies = dependencies
        self.undeclared = undeclared

    def __repr__(self) -> str:
        lines = ["read plan"]
        for name, fields in self.items():
            lines.append(f"  {name}: {', '.join(fields)}")
            for field_name in fields:
                terms = self.dependencies.get((name, field_name), ())
                if terms:
                    lines.append(f"    {field_name} <- {', '.join(terms)}")
        if self.undeclared:
            lines.append(f"  undeclared: {', '.join(self.undeclared)}")
        return "\n".join(lines)


class Scene:
    physical_read_plan: PhysicalReadPlan

    def __init__(self, config: "EnvironmentConfig", mdp: "MDP | None" = None) -> None:
        self.config = config
        self.sim_dt = config.sim_dt
        self.control_dt = config.sim_dt * config.substeps
        overlap = config.robots.keys() & config.objects.keys()
        if overlap:
            raise ValueError(f"Robot and object names overlap: {sorted(overlap)}")
        robots = {name: factory() for name, factory in config.robots.items()}
        components = {
            name: [cfg.build(wheel_mesh_segments=getattr(config.collision, "wheel_mesh_segments", None))]
            for name, cfg in robots.items()
        }
        robot_joints = {name: scalar_joints(parts[0]) for name, parts in components.items()}
        self.actions = ActionLayout(
            (config.mdp if mdp is None else mdp).actions,
            {name: (parts[0], robot_joints[name]) for name, parts in components.items()},
            self.sim_dt,
        )
        rng = Random(config.object_seed)
        self.object_variant_ids: dict[str, tuple[int, ...]] = {}
        for name, cfg in config.objects.items():
            if isinstance(cfg, ObjectVariants):
                options = [variant.build() for variant in cfg.variants]
                for index, option in enumerate(options[1:], 1):
                    for attr in ("body_label", "joint_label", "joint_type", "joint_parent",
                                 "joint_child", "joint_dof_dim", "articulation_start"):
                        if getattr(options[0], attr) != getattr(option, attr):
                            raise ValueError(f"Object {name!r} variant {index} differs in {attr}")
                self.object_variant_ids[name] = tuple(
                    rng.choices(range(len(options)), weights=cfg.weights, k=config.num_envs)
                )
            else:
                options = [cfg.build()]
            if any(not option.body_count for option in options):
                raise ValueError(f"Object {name!r} must have a rigid body")
            components[name] = options

        layouts = {}
        templates: dict[tuple[int, ...], newton.ModelBuilder] = {}

        def world_template(selection: tuple[int, ...]) -> newton.ModelBuilder:
            if selection in templates:
                return templates[selection]
            world = newton.ModelBuilder(up_axis=newton.Axis.Z)
            newton.solvers.SolverMuJoCo.register_custom_attributes(world)
            chosen = dict(zip(self.object_variant_ids, selection, strict=True))
            for name, options in components.items():
                part = options[chosen.get(name, 0)]
                if name not in layouts:
                    local_joints = robot_joints[name] if name in robot_joints else scalar_joints(part)
                    joints = [world.joint_count + j for j in local_joints]
                    bodies = range(world.body_count, world.body_count + part.body_count)
                    roots = [world.joint_count + j for j, kind in enumerate(part.joint_type)
                             if kind == newton.JointType.FREE and part.joint_parent[j] == -1]
                    layouts[name] = joints, bodies, roots
                world.add_builder(part, label_prefix=name)
            templates[selection] = world
            return world

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        if self.object_variant_ids:
            for selection in zip(*self.object_variant_ids.values(), strict=True):
                builder.add_world(world_template(selection))
        else:
            builder.replicate(world_template(()), copy_count=config.num_envs)
        template = next(iter(templates.values()))
        terrain = PlaneTerrainConfig() if config.terrain == "plane" else config.terrain
        # Terrain contact material; robots and objects are already in the builder.
        if isinstance(terrain, TerrainConfig):
            builder.default_shape_cfg.ke = terrain.contact_stiffness
            builder.default_shape_cfg.kd = terrain.contact_damping
        else:
            builder.default_shape_cfg.ke = TERRAIN_CONTACT_STIFFNESS
            builder.default_shape_cfg.kd = TERRAIN_CONTACT_DAMPING
        terrain_start = builder.shape_count
        self.terrain = Terrain()
        if isinstance(terrain, TerrainConfig):
            # The triangle grid indexes one mesh, so collide with the generated tiles' merged mesh.
            merge = isinstance(config.collision, TerrainGridCollisionConfig) and isinstance(terrain, GeneratedTerrainConfig)
            built = terrain.build(newton.ModelBuilder() if merge else builder)
            if merge:
                builder.add_shape_mesh(body=-1, mesh=built.mesh, label="ground_mesh")
            if isinstance(built, Terrain):
                self.terrain = built
            else:
                self.terrain = Terrain(
                    terrain.spawn_locations if built is None else built
                )
        elif callable(terrain):
            terrain(builder)
        else:
            raise ValueError(
                "terrain must be a TerrainConfig, 'plane', or a Newton builder callback"
            )
        self.terrain_shapes = list(range(terrain_start, builder.shape_count))
        model = self.model = builder.finalize(device=config.device)
        self.terrain_mesh = (
            warp_mesh(self.terrain.mesh, model.device)
            if self.terrain.mesh is not None
            else static_terrain_warp_mesh(model, self.terrain_shapes)
        )
        device = wp.device_to_torch(model.device)
        self.spawn_locations = torch.as_tensor(
            self.terrain.spawn_locations, dtype=torch.float32, device=device
        ).reshape(-1, 3)
        joint_offsets = wp.to_torch(model.joint_world_start)[:config.num_envs, None].long()
        body_offsets = wp.to_torch(model.body_world_start)[:config.num_envs, None].long()
        self.entities: dict[str, Entity] = {}
        self.robots: dict[str, RobotEntity] = {}
        # Shape counts can differ between object variants. Resolve sites once per
        # distinct world template, then gather offsets in replication order.
        shape_offsets = wp.to_torch(model.shape_world_start)[:config.num_envs, None].long()
        for name, (joints, bodies, roots) in layouts.items():
            joint_ids = joint_offsets + torch.tensor(joints, device=device, dtype=torch.long)
            body_ids = body_offsets + torch.tensor(list(bodies), device=device, dtype=torch.long)
            joint_q_indices = wp.to_torch(model.joint_q_start)[joint_ids].long()
            joint_qd_indices = wp.to_torch(model.joint_qd_start)[joint_ids].long()
            root_q_indices = None
            root_qd_indices = None
            if len(roots) == 1:
                root_joint_ids = joint_offsets + roots[0]
                root_start = wp.to_torch(model.joint_q_start)[root_joint_ids].long()
                root_q_indices = root_start + torch.arange(7, device=device)
                root_dof = wp.to_torch(model.joint_qd_start)[root_joint_ids].long()
                root_qd_indices = root_dof + torch.arange(6, device=device)
            labels = tuple(template.joint_label[j] for j in joints)
            fields = dict(
                joint_names=labels,
                body_names=tuple(template.body_label[b] for b in bodies),
                joint_q_indices=joint_q_indices,
                joint_qd_indices=joint_qd_indices,
                body_indices=body_ids,
                root_q_indices=root_q_indices,
                root_qd_indices=root_qd_indices,
                default_position=wp.to_torch(model.joint_q)[joint_q_indices],
            )
            site_rows = {}
            for selection, world in templates.items():
                sites = [i for i, b in enumerate(world.shape_body)
                         if b in bodies and world.shape_flags[i] & newton.ShapeFlags.SITE]
                names = tuple(world.shape_label[i] for i in sites)
                if site_rows and names != fields["site_names"]:
                    raise ValueError(f"Object variants must have matching site labels for {name!r}")
                fields["site_names"] = names
                site_rows[selection] = sites
            if fields["site_names"]:
                rows = ([site_rows[key] for key in zip(*self.object_variant_ids.values(), strict=True)]
                        if self.object_variant_ids else [site_rows[()]])
                fields["site_indices"] = shape_offsets + torch.tensor(rows, device=device)
            if name in robots:
                robot = robots[name]
                self.robots[name] = RobotEntity(
                    **fields,
                    joint_target_indices=wp.to_torch(model.joint_target_q_start)[joint_ids].long(),
                    joint_mirror=robot.joint_mirror, body_mirror=robot.body_mirror,
                )
                self.entities[name] = self.robots[name]
            else:
                self.entities[name] = Entity(**fields)

        self.mechanisms: dict[str, Mechanism] = {}
        self._mechanism_fields: dict[tuple[str, str], Mechanism] = {}
        owned_dofs = [torch.empty(0, dtype=torch.long, device=device)]
        unknown = config.object_mechanisms.keys() - config.objects.keys()
        if unknown:
            raise ValueError(f"Unknown mechanism objects: {sorted(unknown)}")
        bindings = {name: robot.mechanisms for name, robot in robots.items()}
        for name, configs in (bindings | config.object_mechanisms).items():
            for mechanism_config in configs:
                if f"{name}.{mechanism_config.name}" in self.mechanisms:
                    raise ValueError(f"Duplicate mechanism {name}.{mechanism_config.name}")
                mechanism = mechanism_config.bind(self, name)
                for field_name in mechanism.fields:
                    if field_name in _ENTITY_FIELDS or (name, field_name) in self._mechanism_fields:
                        raise ValueError(f"Mechanism field {name}/{field_name} is already defined")
                    self._mechanism_fields[name, field_name] = mechanism
                self.mechanisms[f"{name}.{mechanism_config.name}"] = mechanism
                if (dofs := mechanism.dofs) is not None:
                    owned_dofs.append(dofs.flatten())
        # Mechanisms on a shared joint add their forces to one cleared entry.
        self._mechanism_dofs = wp.from_torch(torch.cat(owned_dofs).unique().int())

        self.actions._initialize(self)
        self.randomization: DomainRandomization | None = None
        self.sensors: dict[str, Sensor] = {}
        for name, sensor in config.sensors.items():
            if name in self.entities:
                raise ValueError(f"Sensor name conflicts with entity {name!r}")
            self.sensors[name] = sensor.build(self)

    def _initialize(self, mdp: "MDP") -> "MDP":
        """Bind the MDP and initialize the scene reads it and the caller need."""
        if (config := self.config.randomization) is not None:
            self.randomization = DomainRandomization(self, config)

        mdp = mdp._initialize(self)
        outputs = frozenset(self.config.output_physical_fields)
        self.resolve_physical_fields(outputs)
        self.output_physical_fields = tuple(sorted(outputs))
        consumers, undeclared = mdp.physical_field_consumers()
        for pair in self.output_physical_fields:
            labels = consumers.get(pair, ())
            if "output" not in labels:
                consumers[pair] = (*labels, "output")
        required = mdp.physical_fields
        self.physical_read_plan = self.resolve_physical_fields(
            None if required is None else required | outputs,
            consumers=consumers,
            undeclared=undeclared,
        )
        self.needs_torque = any(
            "joint_torque" in self.physical_read_plan.get(name, ())
            for name in self.entities
        )
        self.active_sensors: dict[str, Sensor] = {}
        self.contact_sensors: dict[str, ContactSensor] = {}
        self.cameras: dict[str, FrameCamera] = {}
        self.height_maps: dict[str, HeightMap] = {}
        for name, sensor in self.sensors.items():
            if name in self.physical_read_plan:
                sensor.initialize(self)
                self.active_sensors[name] = sensor
                if isinstance(sensor, ContactSensor):
                    self.contact_sensors[name] = sensor
                if isinstance(sensor, FrameCamera):
                    self.cameras[name] = sensor
                if isinstance(sensor, HeightMap):
                    self.height_maps[name] = sensor
        self.camera_bvh_refit = any(camera.requires_bvh_refit for camera in self.cameras.values())
        return mdp

    def apply_mechanisms(self, state: newton.State, control: newton.Control) -> None:
        """Accumulate mechanism joint forces and body wrenches. Graph safe."""
        apply_mechanisms(tuple(self.mechanisms.values()), self._mechanism_dofs, state, control)

    def enable_camera_previews(self) -> None:
        """Activate configured frame cameras for playback before the first reset."""
        for name, sensor in self.sensors.items():
            if name not in self.cameras and isinstance(sensor, FrameCamera):
                sensor.initialize(self)
                self.active_sensors[name] = sensor
                self.cameras[name] = sensor
                self.camera_bvh_refit |= sensor.requires_bvh_refit

    def checkpoint_views(self) -> dict[str, torch.Tensor]:
        """Live buffers that replay must restore for initialized sensors."""
        views = {}
        for name, sensor in self.active_sensors.items():
            for field, view in sensor.checkpoint_views().items():
                views[f"{name}:{field}"] = view
        for name, mechanism in self.mechanisms.items():
            for field, view in mechanism.checkpoint_views().items():
                views[f"mechanism:{name}:{field}"] = view
        return views

    def action_symmetry_transform(self) -> SymmetryTransform:
        """Build a CPU transform in flattened policy channel order."""
        return self.actions.symmetry_transform()

    def resolve_physical_fields(
        self,
        requested: Iterable[tuple[str, str]] | None,
        *,
        consumers: dict[tuple[str, str], tuple[str, ...]] | None = None,
        undeclared: tuple[str, ...] = (),
    ) -> PhysicalReadPlan:
        """Validate entity fields and group them into a stable per-entity read plan.

        ``consumers`` maps a field to the MDP terms that read it. Only fields
        that remain in the plan keep those labels.
        """
        mechanism_fields: dict[str, set[str]] = {}
        for name, field_name in self._mechanism_fields:
            mechanism_fields.setdefault(name, set()).add(field_name)
        fields_by_name = {
            name: tuple(sorted(
                _ENTITY_FIELDS | entity.model_parameters.keys()
                | ({"joint_torque"} if name in self.robots else set())
                | mechanism_fields.get(name, set())
            ))
            for name, entity in self.entities.items()
        }
        fields_by_name.update(
            {name: sensor.fields for name, sensor in self.sensors.items()}
        )
        if requested is None:
            plan = fields_by_name
        else:
            plan = {}
            for entity, field_name in sorted(requested):
                if entity not in fields_by_name:
                    raise ValueError(f"Unknown physical entity {entity!r}")
                if field_name not in fields_by_name[entity]:
                    raise ValueError(
                        f"Unknown physical field {field_name!r} for entity {entity!r}"
                    )
                plan.setdefault(entity, []).append(field_name)
            plan = {name: tuple(fields) for name, fields in plan.items()}
        selected = {(name, field_name) for name, fields in plan.items() for field_name in fields}
        dependencies = {
            field: labels
            for field, labels in (consumers or {}).items()
            if field in selected and labels
        }
        return PhysicalReadPlan(dict(plan), dependencies, undeclared)

    def read(
        self,
        state: newton.State,
        observables: newton.solvers.SolverMuJoCo.Observables | SimpleNamespace | None,
        *,
        field_plan: dict[str, tuple[str, ...]] | None = None,
    ) -> TensorDict:
        values = {}
        plan = self.physical_read_plan if field_plan is None else field_plan
        for name, fields in plan.items():
            if name in self.entities:
                mechanisms = {
                    field_name: self._mechanism_fields[name, field_name]
                    for field_name in fields
                    if (name, field_name) in self._mechanism_fields
                }
                reading = self.entities[name].read(
                    state, tuple(f for f in fields if f not in mechanisms), observables
                )
                for field_name, mechanism in mechanisms.items():
                    reading[field_name] = mechanism.read(field_name).clone()
                values[name] = reading
            else:
                values[name] = self.sensors[name].read(state, fields)
        return TensorDict(
            values,
            batch_size=[self.model.world_count],
            device=wp.device_to_torch(self.model.device),
        )
