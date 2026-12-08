"""Checkpointed disturbances applied during physics substeps."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import blake2b
from itertools import product
from math import isfinite, pi
from typing import TYPE_CHECKING, override

import newton
import torch
import warp as wp

from .utils.math import quat_rotate, yaw_quat
from .visualizations.markers import Marker

if TYPE_CHECKING:
    from .scene import Scene


class PerturbationConfig(ABC):
    @abstractmethod
    def bind(self, scene: "Scene", name: str) -> "Perturbation":
        """Resolve targets and create runtime buffers for a named source."""


class Perturbation(ABC):
    @abstractmethod
    def reset(self, ids: torch.Tensor | slice, *, restart: bool) -> None:
        """Reset selected worlds. Restart from the seed without a prior checkpoint."""

    @abstractmethod
    def begin_step(self, state: newton.State) -> None:
        """Prepare the disturbance once per control step, outside graph capture."""

    @abstractmethod
    def apply_substep(self, state: newton.State) -> None:
        """Apply the disturbance after forces are cleared. Must be graph safe."""

    @abstractmethod
    def checkpoint_views(self) -> dict[str, torch.Tensor]:
        """Return stable per-world buffer views for snapshot and in-place restore."""

    def visualizations(
        self, name: str,
    ) -> tuple[tuple[Marker, Callable[[newton.State], torch.Tensor]], ...]:
        """Optionally publish world-space arrow rows to the browser viewer."""
        return ()


@dataclass(frozen=True, kw_only=True)
class RandomForcePulse(PerturbationConfig):
    """Horizontal force at a link-local contact point, scaled by nominal entity mass.

    ``collision_contacts`` samples eight points on the link's collision bounds.
    Set it to false to apply at the link center of mass (no torque, no shapes).
    """

    entity: str = "robot"
    body: str = "base"
    wait_s: tuple[float, float] = (2.0, 5.0)
    duration_s: tuple[float, float] = (0.5, 1.0)
    acceleration: tuple[float, float] = (1.0, 3.0)
    contact_points: tuple[tuple[float, float, float], ...] | None = None
    collision_contacts: bool = True
    direction_spread_deg: float = 30.0
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("wait_s", "duration_s", "acceleration"):
            low, high = getattr(self, name)
            if not (0 < low <= high and isfinite(high)):
                raise ValueError(f"{name} must have positive, finite, ordered bounds")
        if not 0 <= self.seed < 2**64:
            raise ValueError("Perturbation seed must be in [0, 2**64)")
        if not 0 <= self.direction_spread_deg < 90:
            raise ValueError("direction_spread_deg must be in [0, 90)")
        if self.contact_points is not None:
            if not self.collision_contacts:
                raise ValueError("contact_points requires collision_contacts")
            if not self.contact_points or any(
                len(point) != 3 or not all(isfinite(x) for x in point)
                for point in self.contact_points
            ):
                raise ValueError("contact_points must contain finite link-local XYZ coordinates")

    @override
    def bind(self, scene: "Scene", name: str) -> Perturbation:
        entity = scene.entities[self.entity]
        indices, _ = entity.find_bodies(self.body)
        if len(indices) != 1:
            raise ValueError(f"Force pulse body {self.body!r} must match exactly one body")
        body_ids = entity.body_indices[:, indices[0]].contiguous()
        masses = wp.to_torch(scene.model.body_mass)
        flags = wp.to_torch(scene.model.body_flags)
        kinematic = (flags[body_ids] & int(newton.BodyFlags.KINEMATIC)) != 0
        if ((masses[body_ids] <= 0) | kinematic).any():
            raise ValueError(f"Force pulse body {self.body!r} must be dynamic")
        nominal_mass = masses[entity.body_indices].sum(dim=-1)
        model = scene.model
        com = wp.to_torch(model.body_com)[body_ids]
        if not self.collision_contacts:
            points, angles = com, None
        else:
            points = (
                _collision_contact_points(model, int(body_ids[0]))
                if self.contact_points is None else nominal_mass.new_tensor(self.contact_points)
            )
            inward = com[:, None, :2] - points[:, :2]
            if (inward.norm(dim=-1) <= 1e-6).any():
                raise ValueError("Force pulse points need a horizontal offset from the link COM")
            angles = torch.atan2(inward[..., 1], inward[..., 0])
        return _ForcePulse(
            self, name, body_ids, nominal_mass, scene.control_dt, points, angles, model.body_com,
        )


def _collision_contact_points(model: newton.Model, body: int) -> torch.Tensor:
    """Estimate points on four sides of the replicated link's collision bounds."""
    attached = model.body_shapes.get(body)
    if not attached:
        raise ValueError("Force pulse target has no collision shapes; set contact_points explicitly")
    transforms = wp.to_torch(model.shape_transform)
    shapes = torch.tensor(attached, device=transforms.device, dtype=torch.long)
    flags = wp.to_torch(model.shape_flags)
    shapes = shapes[(flags[shapes] & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0]
    if not shapes.numel():
        raise ValueError("Force pulse target has no collision shapes; set contact_points explicitly")
    lo = wp.to_torch(model.shape_collision_aabb_lower)[shapes]
    hi = wp.to_torch(model.shape_collision_aabb_upper)[shapes]
    pose = transforms[shapes]
    corners = torch.lerp(lo[:, None], hi[:, None], lo.new_tensor(list(product((0, 1), repeat=3))))
    corners = pose[:, None, :3] + quat_rotate(pose[:, None, 3:].expand(-1, 8, -1), corners)
    lo = corners.amin(dim=(0, 1))
    hi = corners.amax(dim=(0, 1))
    # Two points on each vertical face, in the upper half of the bounds.
    fractions = lo.new_tensor([
        (0, 0.25, 0.75), (0, 0.75, 0.75), (1, 0.25, 0.75), (1, 0.75, 0.75),
        (0.25, 0, 0.75), (0.75, 0, 0.75), (0.25, 1, 0.75), (0.75, 1, 0.75),
    ])
    return torch.lerp(lo, hi, fractions)


@wp.kernel
def _add_wrench(
    body_ids: wp.array[wp.int64],
    force: wp.array[wp.vec3],
    point: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_f: wp.array[wp.spatial_vector],
):
    world = wp.tid()
    body = body_ids[world]
    lever = wp.transform_vector(body_q[body], point[world] - body_com[body])
    body_f[body] += wp.spatial_vector(force[world], wp.cross(lever, force[world]))


class _ForcePulse(Perturbation):
    def __init__(self, config, name, body_ids, nominal_mass, control_dt, points, angles, body_com):
        self.config = config
        self._body_ids = body_ids
        self._warp_body_ids = wp.from_torch(body_ids)
        self._mass = nominal_mass
        self._dt = control_dt
        self._points = points
        self._angles = angles
        self._body_com = body_com
        # Stable across processes and independent of mapping order.
        key = blake2b(name.encode(), digest_size=8, key=config.seed.to_bytes(8, "little"))
        seed = int.from_bytes(key.digest(), "little") % 2147483646
        worlds = torch.arange(len(body_ids), device=body_ids.device, dtype=torch.long)
        self._initial_rng = ((seed + worlds * 104729) % 2147483646 + 1)[:, None]
        self._rng = self._initial_rng.clone()
        self._wait = torch.zeros_like(self._rng)
        self._remaining = torch.zeros_like(self._rng)
        self._force = nominal_mass.new_zeros((len(body_ids), 3))
        self._warp_force = wp.from_torch(self._force, dtype=wp.vec3)
        self._point = torch.zeros_like(self._force)
        self._warp_point = wp.from_torch(self._point, dtype=wp.vec3)

    @staticmethod
    def _uniform(rng: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rng = (rng * 48271) % 2147483647
        return rng, (rng >> 7).float() * (1.0 / (1 << 24))

    def _steps(self, sample: torch.Tensor, bounds: tuple[float, float]) -> torch.Tensor:
        low, high = bounds
        steps = (low + (high - low) * sample.double()) / self._dt
        # Avoid an extra step when an exact multiple rounds one ULP above an integer.
        return torch.nextafter(steps, torch.zeros_like(steps)).ceil().long().clamp_min(1)

    @override
    def reset(self, ids: torch.Tensor | slice, *, restart: bool) -> None:
        rng, sample = self._uniform((self._initial_rng if restart else self._rng)[ids])
        self._rng[ids] = rng
        self._wait[ids] = self._steps(sample, self.config.wait_s)
        self._remaining[ids] = 0
        self._force[ids] = 0
        self._point[ids] = 0

    @override
    def begin_step(self, state: newton.State) -> None:
        active = self._remaining > 0
        start = ~active & (self._wait == 0)
        rng, duration = self._uniform(self._rng)
        rng, wait = self._uniform(rng)
        rng, direction = self._uniform(rng)
        rng, strength = self._uniform(rng)
        rng, contact = self._uniform(rng)
        self._rng.copy_(torch.where(start, rng, self._rng))
        self._wait.copy_(torch.where(
            start, self._steps(wait, self.config.wait_s),
            torch.where(active, self._wait, (self._wait - 1).clamp_min(0)),
        ))
        self._remaining.copy_(torch.where(
            start, self._steps(duration, self.config.duration_s), self._remaining,
        ).sub(1).clamp_min(0))
        if self._angles is None:
            point = self._points
            angle = direction * (2 * pi)
        else:
            index = (contact * len(self._points)).long()
            point = self._points[index.squeeze(-1)]
            inward = self._angles.gather(1, index)
            angle = inward + (2 * direction - 1) * (self.config.direction_spread_deg * torch.pi / 180)
        low, high = self.config.acceleration
        magnitude = (low + (high - low) * strength) * self._mass[:, None]
        local_direction = torch.cat((angle.cos(), angle.sin(), torch.zeros_like(angle)), dim=-1)
        rotation = wp.to_torch(state.body_q)[self._body_ids, 3:]
        force = magnitude * quat_rotate(yaw_quat(rotation), local_direction)
        self._force.copy_(torch.where(start, force, torch.where(active, self._force, 0.0)))
        self._point.copy_(torch.where(start, point, torch.where(active, self._point, 0.0)))

    @override
    def apply_substep(self, state: newton.State) -> None:
        wp.launch(
            _add_wrench, dim=len(self._force), device=state.body_f.device,
            inputs=[
                self._warp_body_ids, self._warp_force, self._warp_point,
                state.body_q, self._body_com, state.body_f,
            ],
        )

    @override
    def checkpoint_views(self) -> dict[str, torch.Tensor]:
        return {
            "rng": self._rng, "wait": self._wait, "remaining": self._remaining,
            "force": self._force, "point": self._point,
        }

    @override
    def visualizations(
        self, name: str,
    ) -> tuple[tuple[Marker, Callable[[newton.State], torch.Tensor]], ...]:
        return ((Marker(
            name=f"perturbation/{name}/force", kind="arrow", size=1.0,
            color=0xFF4477, group=f"Applied force ({name})",
        ), self._force_arrow),)

    def _force_arrow(self, state: newton.State) -> torch.Tensor:
        pose = wp.to_torch(state.body_q)[self._body_ids]
        contact = pose[:, :3] + quat_rotate(pose[:, 3:], self._point)
        # Put the tip at the contact and the tail outside the robot. Scale
        # length by equivalent acceleration so it reads across robot sizes.
        vector = 0.22 * self._force / self._mass[:, None]
        return torch.cat((contact - vector, vector), dim=-1)
