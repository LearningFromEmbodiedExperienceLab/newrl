from tensordict import TensorDict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
import math
from typing import override, ClassVar, Literal, Self, TYPE_CHECKING

import torch

from newrl.utils.config import runtime_field
from newrl.utils.hashing import hashed_normal
from newrl.utils.math import quat_rotate_inverse, quat_yaw, yaw_rotate
from newrl.utils.string import resolve_matching_names_values
from newrl.utils.symmetry import SymmetryTransform
from .anchor import vectors_to_anchor
from .terms import ObservationTerm

if TYPE_CHECKING:
    from newrl.scene import Scene


_POLAR_SIGNS = (1, -1, 1)
_AXIAL_SIGNS = (-1, 1, -1)
_POSE_SIGNS = (1, -1, 1, 1, -1, 1, -1)


@dataclass(frozen=True)
class History:
    """Last ``steps`` control-step samples, oldest first and current last.

    Wrap a physical observation reader, e.g. History(JointPosition("robot"),
    steps=4). Shape is [steps, *term.shape]; observation groups flatten it in
    time-major order. Reset fills every slot with the spawned sample. The MDP
    owns the explicit buffer; evaluation never shifts it. Each sample sees the
    successor ``episode_step``, so a noisy joint reader's stored samples equal
    its direct observations. Other MDP-dependent readers, nested History
    wrappers and spatial (grid or image) terms are unsupported.
    """

    term: "ObservationTerm"
    steps: int
    _key: str | None = runtime_field()

    def __post_init__(self) -> None:
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError("History steps must be a positive integer")
        if isinstance(self.term, History) or getattr(self.term, "state_history", {}):
            raise ValueError("History requires a physical reader without task history")
        if getattr(self.term, "spatial", False):
            raise ValueError("History of spatial (grid or image) observations is unsupported")
        if not getattr(self.term, "physical_fields", None):
            raise ValueError("History requires a reader declaring physical fields")

    @property
    def physical_fields(self):
        return self.term.physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        initialize = getattr(self.term, "_initialize", None)
        return replace(self, term=self.term if initialize is None else initialize(scene))

    @property
    def shape(self) -> torch.Size:
        return torch.Size((self.steps, *self.term.shape))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        if self._key is None:
            raise RuntimeError("Bind History through an MDP before evaluating it")
        return mdp_state[self._key]

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        transform = self.term.symmetry_transform(scene)
        return SymmetryTransform.cat([transform] * self.steps)


@dataclass(frozen=True)
class _EntityReader:
    """Read one physical field of an entity, optionally a selection of its joints or bodies."""

    entity: str = "robot"
    preserve_order: bool = field(default=False, kw_only=True)
    _indices: torch.Tensor | None = runtime_field()
    _shape: torch.Size | None = runtime_field()
    field_name: ClassVar[str]

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, self.field_name)})

    @property
    def shape(self) -> torch.Size:
        """Shape of one world's observation, excluding the batch dimension."""
        if self._shape is None:
            raise RuntimeError("Initialize the observation against a scene before reading its shape")
        return self._shape


@dataclass(frozen=True)
class _JointReader(_EntityReader):
    """Scalar joint field in entity joint order, or for the joints matching ``joint_names``.

    ``noise_std`` adds per-joint Gaussian noise, clamped to three standard
    deviations: one value for every joint, or a pattern mapping (unmatched joints
    get none). The noise is a pure function of the world's ``noise_key``, its
    ``episode_step``, ``noise_seed`` and the joint, so observations stay pure and
    replay exactly; it changes with every step and episode.
    """

    joint_names: str | Sequence[str] | None = field(default=None, kw_only=True)
    noise_std: float | dict[str, float] = field(default=0.0, kw_only=True)
    noise_seed: int = field(default=0, kw_only=True)
    _joint_ids: torch.Tensor | None = runtime_field()
    _noise_std: torch.Tensor | None = runtime_field()
    stream: ClassVar[int]

    def __post_init__(self) -> None:
        values = self.noise_std.values() if isinstance(self.noise_std, dict) else (self.noise_std,)
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("noise_std must be finite and nonnegative")

    @property
    def noisy(self) -> bool:
        values = self.noise_std.values() if isinstance(self.noise_std, dict) else (self.noise_std,)
        return any(value > 0 for value in values)

    def _initialize(self, scene: "Scene") -> Self:
        entity = scene.entities[self.entity]
        device = entity.joint_q_indices.device
        if self.joint_names is None:
            selected = list(range(entity.joint_q_indices.shape[1]))
            indices = None
        else:
            selected, _ = entity.find_joints(self.joint_names, self.preserve_order)
            indices = torch.tensor(selected, device=device, dtype=torch.long)
        std = None
        if self.noisy:
            labels = [entity.joint_names[index] for index in selected]
            if isinstance(self.noise_std, dict):
                values = [0.0] * len(selected)
                ids, _, stds = resolve_matching_names_values(self.noise_std, labels)
                for index, value in zip(ids, stds, strict=True):
                    values[index] = float(value)
            else:
                values = [float(self.noise_std)] * len(selected)
            std = torch.tensor(values, device=device)
        return replace(self, _shape=torch.Size((len(selected),)), _indices=indices,
                       _joint_ids=torch.tensor(selected, device=device, dtype=torch.long), _noise_std=std)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        values = physical_state[self.entity, self.field_name]
        if self._indices is not None:
            values = values.index_select(-1, self._indices)
        if self._noise_std is None:
            return values
        normal = hashed_normal(mdp_state["noise_key"], mdp_state["episode_step"],
                               self.stream + 1009 * self.noise_seed, self._joint_ids)
        return values + self._noise_std * normal.clamp(-3.0, 3.0)

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        entity = scene.entities[self.entity]
        if self._indices is None:
            return entity.joint_symmetry_transform()
        labels = [entity.joint_names[index] for index in self._indices.tolist()]
        return SymmetryTransform.from_names(labels, entity.joint_mirror)


@dataclass(frozen=True)
class JointPosition(_JointReader):
    """Joint positions (``joint_pos``)."""

    field_name: ClassVar[str] = "joint_pos"
    stream: ClassVar[int] = 1


@dataclass(frozen=True)
class JointVelocity(_JointReader):
    """Joint velocities (``joint_vel``)."""

    field_name: ClassVar[str] = "joint_vel"
    stream: ClassVar[int] = 2


@dataclass(frozen=True)
class JointTorque(_JointReader):
    """Actuator joint torques (``joint_torque``)."""

    field_name: ClassVar[str] = "joint_torque"
    stream: ClassVar[int] = 3


@dataclass(frozen=True)
class _BodyReader(_EntityReader):
    """Per-body world field in entity body order, or for the bodies matching ``body_names``."""

    body_names: str | Sequence[str] | None = field(default=None, kw_only=True)
    width: ClassVar[int]

    def _initialize(self, scene: "Scene") -> Self:
        entity = scene.entities[self.entity]
        if self.body_names is None:
            return replace(self, _shape=torch.Size((len(entity.body_names), self.width)))
        selected, _ = entity.find_bodies(self.body_names, self.preserve_order)
        indices = torch.tensor(selected, device=entity.body_indices.device, dtype=torch.long)
        return replace(self, _shape=torch.Size((len(selected), self.width)), _indices=indices)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        values = physical_state[self.entity, self.field_name]
        return values if self._indices is None else values.index_select(-2, self._indices)


@dataclass(frozen=True)
class BodyPose(_BodyReader):
    """World body poses, XYZ and XYZW (``body_pose_w``).

    For velocities use ``BodyLinearVelocity``/``BodyAngularVelocity``; for
    positions relative to a root body, ``BodyPosition``.
    """

    field_name: ClassVar[str] = "body_pose_w"
    width: ClassVar[int] = 7


@dataclass(frozen=True)
class ModelParameter:
    """A randomized model parameter of an entity, e.g. ``body_mass_scale``."""

    entity: str
    name: str
    _shape: torch.Size | None = runtime_field()

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, self.name)})

    def _initialize(self, scene: "Scene") -> Self:
        parameters = scene.entities[self.entity].model_parameters
        if self.name not in parameters:
            raise ValueError(f"{self.entity!r} has no randomized parameter {self.name!r}")
        return replace(self, _shape=parameters[self.name].shape[1:])

    @property
    def shape(self) -> torch.Size:
        if self._shape is None:
            raise RuntimeError("Initialize the observation against a scene before reading its shape")
        return self._shape

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return physical_state[self.entity, self.name]


@dataclass(frozen=True)
class PreviousAction:
    """The last ``steps`` applied actions, oldest first: shape ``[steps, action_dim]``.

    Read from ``mdp_state["action_history"]``, which the MDP sizes for the
    largest request; actions before the episode's first step are zero.
    """

    physical_fields: ClassVar[frozenset] = frozenset()
    steps: int = 1
    _size: int | None = runtime_field()

    def __post_init__(self) -> None:
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError("PreviousAction steps must be a positive integer")

    @property
    def action_history_steps(self) -> int:
        return self.steps

    def _initialize(self, scene: "Scene") -> Self:
        return replace(self, _size=scene.actions.dim)

    @property
    def shape(self) -> torch.Size:
        if self._size is None:
            raise RuntimeError(
                "Initialize the observation against a scene before reading its shape"
            )
        return torch.Size((self.steps, self._size))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return mdp_state["action_history"][..., -self.steps:, :]

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        return SymmetryTransform.cat([scene.action_symmetry_transform()] * self.steps)


previous_action = PreviousAction()


@dataclass(frozen=True)
class _BodyObservation:
    """Resolve body selectors on construction of the environment.

    Patterns full-match a Newton body label or its final path component.
    The selection follows scene body order, with each body appearing once.
    """

    entity: str
    body_names: str | Sequence[str]
    preserve_order: bool = field(default=False, kw_only=True)
    _indices: torch.Tensor | None = runtime_field()
    _body_indices: tuple[int, ...] = runtime_field(())
    _components: ClassVar[tuple[int, ...]] = (3,)
    _mirror_signs: ClassVar[tuple[int, ...] | None] = None

    @property
    def shape(self) -> torch.Size:
        if self._indices is None:
            raise RuntimeError(
                "Initialize the observation against a scene before reading its shape"
            )
        return torch.Size((self._indices.numel(), *self._components))

    def _initialize(self, scene: "Scene") -> Self:
        entity = scene.entities[self.entity]
        names = (
            (self.body_names,) if isinstance(self.body_names, str) else self.body_names
        )
        if not names:
            raise ValueError(f"Empty body selection for {self.entity!r}")
        try:
            selected, _ = entity.find_bodies(names, self.preserve_order)
        except ValueError as exc:
            raise ValueError(f"Invalid body selection {names!r} on {self.entity!r}: {exc}") from exc

        body_indices = tuple(selected)
        indices = torch.tensor(
            body_indices, device=entity.body_indices.device, dtype=torch.long
        )
        return replace(self, _body_indices=body_indices, _indices=indices)

    def _read(self, physical_state: TensorDict, field_name: str) -> torch.Tensor:
        if self._indices is None:
            raise RuntimeError(
                "Initialize body observations against a scene before evaluation"
            )
        return physical_state[self.entity, field_name].index_select(
            physical_state.ndim, self._indices
        )

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        if self._mirror_signs is None:
            raise ValueError(f"No reflection defined for {type(self).__name__}")
        return scene.entities[self.entity].body_symmetry_transform(
            self._body_indices, self._mirror_signs
        )


@dataclass(frozen=True)
class _BodyVelocity(_BodyObservation):
    """``body_twist_w`` components in ``frame``.

    ``world`` leaves the stored twist unchanged. ``body`` and ``yaw`` rotate
    every selected body by the entity's free-root orientation, so foot
    velocities share the base frame. ``anchor`` rotates by the heading of the
    anchor an anchoring MDP keeps in ``mdp_state`` (see ``newrl.mdp.anchor``).
    The mirror signs then match the sagittal plane of the chosen frame.
    """

    frame: Literal["world", "body", "yaw", "anchor"] = "world"
    _root: int | None = runtime_field()

    def __post_init__(self) -> None:
        if self.frame not in ("world", "body", "yaw", "anchor"):
            raise ValueError(f"Unknown velocity frame {self.frame!r}")

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        fields = {(self.entity, "body_twist_w")}
        if self.frame in ("body", "yaw"):
            fields.add((self.entity, "body_pose_w"))
        return frozenset(fields)

    @override
    def _initialize(self, scene: "Scene") -> Self:
        bound = super()._initialize(scene)
        if self.frame not in ("body", "yaw"):
            return bound
        root = scene.entities[self.entity].root_body_index(scene.model)
        return replace(bound, _root=root)

    def _velocity(
        self, physical_state: TensorDict, mdp_state: TensorDict, components: slice,
    ) -> torch.Tensor:
        vector = self._read(physical_state, "body_twist_w")[..., components]
        if self.frame == "world":
            return vector
        if self.frame == "anchor":
            return vectors_to_anchor(vector, mdp_state)
        if self._root is None:
            raise RuntimeError("Initialize body velocity against a scene before evaluation")
        quat = physical_state[self.entity, "body_pose_w"][..., self._root, 3:7].unsqueeze(-2)
        if self.frame == "body":
            return quat_rotate_inverse(quat, vector)
        return yaw_rotate(-quat_yaw(quat).expand(vector.shape[:-1]), vector)


class BodyLinearVelocity(_BodyVelocity):
    _mirror_signs = _POLAR_SIGNS

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return self._velocity(physical_state, mdp_state, slice(0, 3))


class BodyAngularVelocity(_BodyVelocity):
    _mirror_signs = _AXIAL_SIGNS

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return self._velocity(physical_state, mdp_state, slice(3, 6))


@dataclass(frozen=True)
class ProjectedGravity(_BodyObservation):
    """Gravity direction in each selected body's frame.

    ``noise_std`` adds per-axis Gaussian noise clamped to three standard
    deviations, a pure function of the world's ``noise_key``, ``episode_step``,
    ``noise_seed`` and the body axis, as for the joint observations. The noisy
    vector is renormalized, so the observation stays a unit direction.
    """

    noise_std: float = field(default=0.0, kw_only=True)
    noise_seed: int = field(default=0, kw_only=True)
    _mirror_signs = _POLAR_SIGNS
    stream: ClassVar[int] = 4

    def __post_init__(self) -> None:
        if not math.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError("noise_std must be finite and nonnegative")

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "projected_gravity")})

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        gravity = self._read(physical_state, "projected_gravity")
        if self.noise_std == 0:
            return gravity
        channels = (3 * self._indices[:, None] + torch.arange(3, device=self._indices.device)).flatten()
        normal = hashed_normal(mdp_state["noise_key"], mdp_state["episode_step"],
                               self.stream + 1009 * self.noise_seed, channels)
        noisy = gravity + self.noise_std * normal.clamp(-3.0, 3.0).unflatten(-1, gravity.shape[-2:])
        return noisy / noisy.norm(dim=-1, keepdim=True)


class BodyHeight(_BodyObservation):
    _components = ()
    _mirror_signs = (1,)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "body_pose_w")})

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return self._read(physical_state, "body_pose_w")[..., 2]


@dataclass(frozen=True)
class BodyPosition(_BodyObservation):
    """Selected body origins expressed relative to a root in its full frame."""

    root_body: str = "pelvis"
    _root: int | None = runtime_field()
    _mirror_signs = _POLAR_SIGNS

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "body_pose_w")})

    @override
    def _initialize(self, scene: "Scene") -> Self:
        bound = super()._initialize(scene)
        (root,), _ = scene.entities[self.entity].find_bodies(self.root_body)
        return replace(bound, _root=root)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        pose = self._read(physical_state, "body_pose_w")
        root = physical_state[self.entity, 'body_pose_w'][..., self._root, :]
        return quat_rotate_inverse(
            root[..., None, 3:].expand_as(pose[..., 3:]),
            pose[..., :3] - root[..., None, :3],
        )


@dataclass(frozen=True)
class VelocityCommandObservation:
    physical_fields: ClassVar[frozenset] = frozenset()

    @property
    def shape(self) -> torch.Size:
        return torch.Size((3,))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return mdp_state["velocity_command"]

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        return SymmetryTransform((0, 1, 2), (1, -1, -1))


velocity_command = VelocityCommandObservation()


@dataclass(frozen=True)
class ContactObservation:
    """Read a configured contact sensor field as floating-point features.

    ``force_w`` is the control-step mean force, including stance.
    ``first_contact`` is the touchdown flag; ``impact_force_w`` is the force
    on those touchdown substeps only.
    """

    sensor: str
    _shape: torch.Size | None = runtime_field()
    field: Literal[
        "loaded",
        "force_w",
        "first_contact",
        "impact_force_w",
        "current_air_time",
        "last_air_time",
        "current_contact_time",
        "last_contact_time",
        "current_contact_pose_w",
        "current_contact_pose_valid",
        "last_contact_pose_w",
        "last_contact_pose_valid",
    ] = "loaded"

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.sensor, self.field)})

    @property
    def shape(self) -> torch.Size:
        if self._shape is None:
            raise RuntimeError(
                "Bind the contact observation to a scene before reading its shape"
            )
        return self._shape

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        count = scene.sensors[self.sensor].body_ids.shape[1]
        widths = {
            "force_w": 3, "impact_force_w": 3,
            "current_contact_pose_w": 7, "last_contact_pose_w": 7,
        }
        shape = (count, widths[self.field]) if self.field in widths else (count,)
        return replace(self, _shape=torch.Size(shape))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return physical_state[self.sensor, self.field].float()

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        sensor = scene.sensors[self.sensor]
        entity = scene.entities[sensor.config.entity]
        indices = list(sensor.local_indices)
        if self.field in ("current_contact_pose_w", "last_contact_pose_w"):
            signs = _POSE_SIGNS
        elif self.field in ("force_w", "impact_force_w"):
            signs = _POLAR_SIGNS
        else:
            signs = (1,)
        return entity.body_symmetry_transform(indices, signs)


def _width_reflection(scene: "Scene", config, width: int) -> SymmetryTransform:
    """Flip a body-mounted grid or image along its last (width) dimension."""
    entity = scene.entities[config.entity]
    indices, _ = entity.find_bodies(config.body)
    # Validates that the mounting body is its own mirror partner.
    entity.body_symmetry_transform(indices, (1,))
    return SymmetryTransform(list(reversed(range(width))), (1,) * width)


@dataclass(frozen=True)
class _GridObservation:
    """Sensor grid and optional validity channel in [C, H, W] order, as ``dtype``."""

    sensor: str
    include_valid: bool = True
    _grid_shape: torch.Size | None = runtime_field()
    value_field: ClassVar[str]
    dtype: ClassVar[torch.dtype]
    spatial: ClassVar[bool] = True

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        fields = {(self.sensor, self.value_field)}
        if self.include_valid:
            fields.add((self.sensor, "valid"))
        return frozenset(fields)

    @property
    def shape(self) -> torch.Size:
        if self._grid_shape is None:
            raise RuntimeError("Bind the grid observation to a scene before reading its shape")
        return torch.Size((2 if self.include_valid else 1, *self._grid_shape))

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        return replace(self, _grid_shape=scene.sensors[self.sensor].shape)

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        values = physical_state[self.sensor, self.value_field].to(self.dtype)
        if self.include_valid:
            valid = physical_state[self.sensor, "valid"].to(self.dtype)
            return torch.stack((values, valid), dim=-3)
        return values.unsqueeze(-3)

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        return _width_reflection(scene, scene.sensors[self.sensor].config, self.shape[-1])


@dataclass(frozen=True)
class DepthCameraObservation(_GridObservation):
    """Camera depth in meters (zero when invalid) and optional validity channel, CHW, FP16."""

    value_field: ClassVar[str] = "depth"
    dtype: ClassVar[torch.dtype] = torch.float16

    @override
    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        config = scene.sensors[self.sensor].config
        roll, _, yaw = config.rpy
        if any(abs(value) > 1e-7 for value in (config.pos[1], roll, yaw)):
            raise ValueError("Depth mirroring requires a centered camera with zero roll and yaw")
        return super().symmetry_transform(scene)


@dataclass(frozen=True)
class RGBCameraObservation:
    """Camera RGB in uint8 CHW order."""

    sensor: str
    _shape: torch.Size | None = runtime_field()
    spatial: ClassVar[bool] = True

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.sensor, "rgb")})

    @property
    def shape(self) -> torch.Size:
        if self._shape is None:
            raise RuntimeError("Bind the RGB observation to a scene before reading its shape")
        return self._shape

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        return replace(self, _shape=torch.Size((3, *scene.sensors[self.sensor].shape)))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        return physical_state[self.sensor, "rgb"].movedim(-1, -3)

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        sensor = scene.sensors[self.sensor]
        config = sensor.config
        roll, _, yaw = config.rpy
        if any(abs(value) > 1e-7 for value in (config.pos[1], roll, yaw)):
            raise ValueError("RGB mirroring requires a centered camera with zero roll and yaw")
        return _width_reflection(scene, config, self.shape[-1])


@dataclass(frozen=True)
class HeightMapObservation(_GridObservation):
    """Body-relative terrain height in meters, clipped, CHW, FP16.

    Values are terrain Z minus the mounting body's Z, then clamped to ``clip``.
    The optional validity channel is not clipped.
    """

    clip: tuple[float, float] = (-1.5, 1.5)
    value_field: ClassVar[str] = "height"
    dtype: ClassVar[torch.dtype] = torch.float16

    def __post_init__(self) -> None:
        low, high = self.clip
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError("Height map clip must be a finite ordered (low, high) pair")

    @override
    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        low, high = self.clip
        values = physical_state[self.sensor, self.value_field].clamp(low, high).to(self.dtype)
        if self.include_valid:
            valid = physical_state[self.sensor, "valid"].to(self.dtype)
            return torch.stack((values, valid), dim=-3)
        return values.unsqueeze(-3)


@dataclass(frozen=True)
class ReferenceMotion:
    """Current reference root and future root/joints in the robot root frame."""

    entity: str = "robot"
    root_body: str = "pelvis"
    goal_frames: int = 10
    _root: int | None = runtime_field()
    _joints: int | None = runtime_field()

    def __post_init__(self) -> None:
        if self.goal_frames < 1:
            raise ValueError("goal_frames must be positive")

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.entity, "body_pose_w")})

    @property
    def shape(self) -> torch.Size:
        if self._joints is None:
            raise RuntimeError("Bind ReferenceMotion before reading its shape")
        return torch.Size((9 + self.goal_frames * (9 + self._joints),))

    def _initialize(self, scene: "Scene") -> Self:
        robot = scene.entities[self.entity]
        (root,), _ = robot.find_bodies(self.root_body)
        return replace(self, _root=root, _joints=robot.joint_q_indices.shape[-1])

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        from newrl.utils.math import quat_conjugate, quat_mul, quat_to_6d

        if self._root is None:
            raise RuntimeError("Bind ReferenceMotion before evaluating it")
        root = physical_state[self.entity, "body_pose_w"][..., self._root, :]
        reference = mdp_state["reference", "root_pose"]
        current = torch.cat((
            quat_rotate_inverse(root[..., 3:], reference[..., :3] - root[..., :3]),
            quat_to_6d(quat_mul(quat_conjugate(root[..., 3:]), reference[..., 3:])),
        ), -1)
        future = mdp_state["future_reference"]
        if future.batch_size[-1] != self.goal_frames:
            raise ValueError("ReferenceMotion goal_frames differs from MotionTrackingMDP")
        q = root[..., None, 3:].expand_as(future["root_pose"][..., 3:])
        goals = torch.cat((
            quat_rotate_inverse(q, future["root_pose"][..., :3] - root[..., None, :3]),
            quat_to_6d(quat_mul(quat_conjugate(q), future["root_pose"][..., 3:])),
            future["joint_pos"],
        ), -1).flatten(-2)
        return torch.cat((current, goals), -1)


@dataclass(frozen=True)
class LastContactPosition:
    """Completed last-stance positions from a contact sensor, in ``frame``.

    This is ``last_contact_pose_w`` (committed on lift-off). While a foot is
    down it is the previous stance point; the stance in progress is
    ``current_contact_pose_w``. World coordinates are the stored contact midpoints. ``body`` and ``yaw``
    subtract the entity's free-root origin and rotate into that root's full
    frame or yaw frame. ``body_names`` selects a subset of the sensor's bodies;
    ``None`` keeps all of them. Requires ``track_contact_pose`` on the named sensor.
    """

    sensor: str
    entity: str = "robot"
    body_names: str | Sequence[str] | None = None
    frame: Literal["world", "body", "yaw"] = "world"
    _root: int | None = runtime_field()
    _indices: torch.Tensor | None = runtime_field()
    _shape: torch.Size | None = runtime_field()

    def __post_init__(self) -> None:
        if self.frame not in ("world", "body", "yaw"):
            raise ValueError(f"Unknown contact position frame {self.frame!r}")

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        fields = {(self.sensor, "last_contact_pose_w")}
        if self.frame != "world":
            fields.add((self.entity, "body_pose_w"))
        return frozenset(fields)

    @property
    def shape(self) -> torch.Size:
        if self._shape is None:
            raise RuntimeError(
                "Bind LastContactPosition to a scene before reading its shape"
            )
        return self._shape

    def _initialize(self, scene: "Scene") -> Self:
        from newrl.sensors.contact import ContactSensor

        scene.resolve_physical_fields(self.physical_fields)
        sensor = scene.sensors[self.sensor]
        if not isinstance(sensor, ContactSensor) or not sensor.config.track_contact_pose:
            raise ValueError(
                f"{self.sensor!r} must be a ContactSensor with track_contact_pose"
            )
        if self.body_names is None:
            slots = list(range(len(sensor.body_names)))
        else:
            slots, _ = sensor.find_bodies(self.body_names)
        device = sensor.body_ids.device
        indices = torch.tensor(slots, device=device, dtype=torch.long)
        root = None
        if self.frame != "world":
            root = scene.entities[self.entity].root_body_index(scene.model)
        return replace(
            self, _root=root, _indices=indices, _shape=torch.Size((len(slots), 3)),
        )

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        pos_w = physical_state[self.sensor, "last_contact_pose_w"][..., :3]
        pos_w = pos_w.index_select(-2, self._indices)
        if self.frame == "world":
            return pos_w
        root = physical_state[self.entity, "body_pose_w"][..., self._root, :]
        delta = pos_w - root[..., None, :3]
        if self.frame == "body":
            return quat_rotate_inverse(root[..., None, 3:], delta)
        x, y, z, w = root[..., 3:7].unbind(dim=-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
        return yaw_rotate(-yaw.unsqueeze(-1).expand(delta.shape[:-1]), delta)

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        sensor = scene.sensors[self.sensor]
        entity = scene.entities[sensor.config.entity]
        selected = [sensor.local_indices[i] for i in self._indices.tolist()]
        return entity.body_symmetry_transform(selected, _POLAR_SIGNS)
