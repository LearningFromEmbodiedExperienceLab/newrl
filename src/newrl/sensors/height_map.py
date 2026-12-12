"""Batched downward raycasts against the shared terrain mesh."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, override

import newton
import torch
import warp as wp
from tensordict import TensorDict

from newrl.core.sensors import Sensor, SensorConfig
from .camera import camera_refresh_mask

if TYPE_CHECKING:
    from newrl.core.scene import Scene
    from newrl.core.scene import Entity
    from newrl.core.visualization import TaskVisualization


@dataclass(frozen=True)
class HeightMapConfig(SensorConfig):
    """Yaw-aligned height grid with forward rows and lateral columns.

    Heights are terrain Z minus the mounting body's Z. All lengths are
    in meters. The center offset moves the grid forward from the body.
    Each world samples on reset and holds the grid for ``update_every``
    control steps between refreshes.
    """

    entity: str = "robot"
    body: str = "base_link"
    rows: int = 21
    cols: int = 15
    spacing: float = 0.1
    forward_offset: float = 0.7
    ray_start_height: float = 0.5
    ray_length: float = 3.0
    update_every: int = 1  # Control steps between grids.

    def __post_init__(self) -> None:
        if min(self.rows, self.cols) < 1:
            raise ValueError("Height map dimensions must be positive")
        distances = (self.spacing, self.forward_offset, self.ray_start_height, self.ray_length)
        if not all(map(isfinite, distances)):
            raise ValueError("Height map distances must be finite")
        if self.spacing <= 0 or self.ray_start_height < 0 or self.ray_length <= 0:
            raise ValueError("Height map spacing and ray length must be positive and ray start nonnegative")
        if type(self.update_every) is not int or self.update_every < 1:
            raise ValueError("Height map update_every must be a positive integer")

    @override
    def build(self, scene: "Scene") -> "HeightMap":
        return HeightMap(self, scene.entities[self.entity], scene.model)


@wp.kernel(enable_backward=False)
def _sample_height_map(
    body_q: wp.array[wp.transform],
    bodies: wp.array[wp.int32],
    active: wp.array[wp.bool],
    rows: int,
    cols: int,
    spacing: float,
    forward_offset: float,
    ray_start_height: float,
    ray_length: float,
    mesh: wp.uint64,
    height: wp.array3d[wp.float32],
    valid: wp.array3d[wp.bool],
    hit_pos: wp.array3d[wp.vec3],
) -> None:
    world, row, col = wp.tid()
    if not active[world]:
        return
    pose = body_q[bodies[world]]
    q = wp.transform_get_rotation(pose)
    yaw = wp.atan2(
        2.0 * (q[3] * q[2] + q[0] * q[1]),
        1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]),
    )
    x = forward_offset + (0.5 * float(rows - 1) - float(row)) * spacing
    y = (0.5 * float(cols - 1) - float(col)) * spacing
    c = wp.cos(yaw)
    s = wp.sin(yaw)
    body = wp.transform_get_translation(pose)
    origin = body + wp.vec3(c * x - s * y, s * x + c * y, ray_start_height)
    hit = wp.mesh_query_ray(mesh, origin, wp.vec3(0.0, 0.0, -1.0), ray_length)
    if hit.result:
        hit_z = origin[2] - hit.t
        height[world, row, col] = hit_z - body[2]
        valid[world, row, col] = True
        hit_pos[world, row, col] = wp.vec3(origin[0], origin[1], hit_z)
    else:
        height[world, row, col] = 0.0
        valid[world, row, col] = False
        hit_pos[world, row, col] = wp.vec3(0.0, 0.0, 0.0)


class HeightMap(Sensor):
    def __init__(self, config: HeightMapConfig, entity: "Entity", model: newton.Model) -> None:
        self.config = config
        self.model = model
        (body,), _ = entity.find_bodies(config.body)
        self._bodies = wp.from_torch(entity.body_indices[:, body].to(torch.int32), dtype=wp.int32)
        self.shape = torch.Size((config.rows, config.cols))

    @property
    @override
    def fields(self) -> tuple[str, ...]:
        return ("height", "valid", "hit_pos_w")

    def visualizations(self, name: str) -> tuple["TaskVisualization", ...]:
        from newrl.visualizations.height_map import HeightScan

        return (HeightScan(name, min(0.025, self.config.spacing * 0.25)),)

    @override
    def initialize(self, scene: "Scene") -> None:
        if scene.terrain_mesh is None:
            raise ValueError("HeightMap requires a static terrain triangle mesh")
        device = self.model.device
        worlds = self.model.world_count
        self._mesh = scene.terrain_mesh
        self._height = wp.zeros((worlds, *self.shape), dtype=wp.float32, device=device)
        self._valid = wp.zeros((worlds, *self.shape), dtype=wp.bool, device=device)
        self._hit_pos = wp.zeros((worlds, *self.shape), dtype=wp.vec3, device=device)
        self._height_view = wp.to_torch(self._height)
        self._valid_view = wp.to_torch(self._valid)
        self._hit_pos_view = wp.to_torch(self._hit_pos)
        self._active_all = wp.full(worlds, True, dtype=wp.bool, device=device)
        self._steps_until_refresh = (
            torch.full((worlds,), self.config.update_every, dtype=torch.int64,
                       device=torch.device(wp.device_to_torch(device)))
            if self.config.update_every > 1
            else None
        )

    def sample(
        self,
        state: newton.State,
        *,
        reset: bool = False,
        reset_mask: torch.Tensor | None = None,
    ) -> None:
        """Refresh due worlds or the worlds selected for an immediate reset scan."""
        due = camera_refresh_mask(
            self._steps_until_refresh, self.config.update_every,
            reset=reset, reset_mask=reset_mask,
        )
        config = self.config
        wp.launch(
            _sample_height_map, dim=(self.model.world_count, *self.shape),
            inputs=[
                state.body_q, self._bodies,
                self._active_all if due is None else wp.from_torch(due, dtype=wp.bool),
                config.rows, config.cols, config.spacing, config.forward_offset,
                config.ray_start_height, config.ray_length, wp.uint64(self._mesh.id),
                self._height, self._valid, self._hit_pos,
            ],
            device=self.model.device,
        )

    @override
    def reset(self, state: newton.State, mask: torch.Tensor) -> None:
        self.sample(state, reset=True, reset_mask=mask)

    @override
    def checkpoint_views(self) -> dict[str, torch.Tensor]:
        views = {
            "height": self._height_view,
            "valid": self._valid_view,
            "hit_pos_w": self._hit_pos_view,
        }
        if self._steps_until_refresh is not None:
            views["steps_until_refresh"] = self._steps_until_refresh.unsqueeze(-1)
        return views

    @override
    def read(self, state: newton.State, fields: tuple[str, ...]) -> TensorDict:
        values = {
            "height": self._height_view,
            "valid": self._valid_view,
            "hit_pos_w": self._hit_pos_view,
        }
        return TensorDict(
            {name: values[name].clone() for name in fields},
            batch_size=[self.model.world_count],
        )
