"""Vertical and perspective grid raycasts against the shared terrain mesh."""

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
    from newrl.core.scene import Entity, Scene
    from newrl.core.visualization import TaskVisualization


@dataclass(frozen=True)
class _HeightGridConfig(SensorConfig):
    entity: str = "robot"
    body: str = "base_link"
    rows: int = 21
    cols: int = 15
    spacing: float = 0.1
    forward_offset: float = 0.7

    def __post_init__(self) -> None:
        if min(self.rows, self.cols) < 1:
            raise ValueError("Height map dimensions must be positive")
        if not all(map(isfinite, (self.spacing, self.forward_offset, self.ray_length))):
            raise ValueError("Height map distances must be finite")
        if self.spacing <= 0 or self.ray_length <= 0:
            raise ValueError("Height map spacing and ray length must be positive")
        if type(self.update_every) is not int or self.update_every < 1:
            raise ValueError("Height map update_every must be a positive integer")

    @override
    def build(self, scene: "Scene") -> "HeightMap":
        return HeightMap(self, scene.entities[self.entity], scene.model)


@dataclass(frozen=True)
class HeightMapConfig(_HeightGridConfig):
    """Vertical rays from a grid above the body, reporting body-relative height."""

    ray_start_height: float = 0.5
    ray_length: float = 3.0
    update_every: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isfinite(self.ray_start_height) or self.ray_start_height < 0:
            raise ValueError("Height map ray start must be finite and nonnegative")


@dataclass(frozen=True)
class PerspectiveHeightMapConfig(_HeightGridConfig):
    """Cast from the body through a yaw-aligned grid nominal_height metres below it."""

    rows: int = 31
    cols: int = 21
    spacing: float = 0.1
    forward_offset: float = 0.8
    nominal_height: float = 0.5
    ray_length: float = 4.0
    update_every: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isfinite(self.nominal_height) or self.nominal_height <= 0:
            raise ValueError("Perspective grid nominal height must be finite and positive")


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
    nominal_height: float,
    ray_length: float,
    mesh: wp.uint64,
    height: wp.array3d[wp.float32],
    valid: wp.array3d[wp.bool],
    hit_pos: wp.array3d[wp.vec3],
    hit_yaw: wp.array3d[wp.vec3],
    mount: wp.array[wp.vec3],
    mount_yaw: wp.array[wp.float32],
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
    local = wp.vec3(0.0, 0.0, -1.0)
    if nominal_height > 0.0:
        origin = body
        local = wp.normalize(wp.vec3(x, y, -nominal_height))
        if row == 0 and col == 0:
            mount[world] = body
            mount_yaw[world] = yaw
    direction = wp.vec3(c * local[0] - s * local[1], s * local[0] + c * local[1], local[2])
    hit = wp.mesh_query_ray(mesh, origin, direction, ray_length)
    valid[world, row, col] = hit.result
    point = wp.vec3(0.0, 0.0, 0.0)
    if hit.result:
        point = origin + direction * hit.t
    hit_pos[world, row, col] = point
    if nominal_height > 0.0:
        hit_yaw[world, row, col] = local * hit.t if hit.result else wp.vec3(0.0, 0.0, 0.0)
    else:
        height[world, row, col] = point[2] - body[2] if hit.result else 0.0


class HeightMap(Sensor):
    def __init__(self, config: _HeightGridConfig, entity: "Entity", model: newton.Model) -> None:
        self.config = config
        self.model = model
        (body,), _ = entity.find_bodies(config.body)
        self._bodies = wp.from_torch(entity.body_indices[:, body].to(torch.int32), dtype=wp.int32)
        self.shape = torch.Size((config.rows, config.cols))

    @property
    @override
    def fields(self) -> tuple[str, ...]:
        if isinstance(self.config, PerspectiveHeightMapConfig):
            return ("hit_pos_yaw", "mount_pos_w", "mount_yaw", "valid", "hit_pos_w")
        return ("height", "valid", "hit_pos_w")

    def visualizations(self, name: str) -> tuple["TaskVisualization", ...]:
        from newrl.visualizations.height_map import HeightScan

        return (HeightScan(name, min(0.025, self.config.spacing * 0.25),
                           perspective=isinstance(self.config, PerspectiveHeightMapConfig)),)

    @override
    def initialize(self, scene: "Scene") -> None:
        if scene.terrain_mesh is None:
            raise ValueError("HeightMap requires a static terrain triangle mesh")
        device = self.model.device
        worlds = self.model.world_count
        self._mesh = scene.terrain_mesh
        grid = (worlds, *self.shape)
        self._valid = wp.zeros(grid, dtype=wp.bool, device=device)
        self._hit_pos = wp.zeros(grid, dtype=wp.vec3, device=device)
        self._views = {"valid": wp.to_torch(self._valid), "hit_pos_w": wp.to_torch(self._hit_pos)}
        self._height = self._hit_yaw = self._mount = self._mount_yaw = None
        if isinstance(self.config, PerspectiveHeightMapConfig):
            self._hit_yaw = wp.zeros(grid, dtype=wp.vec3, device=device)
            self._mount = wp.zeros(worlds, dtype=wp.vec3, device=device)
            self._views["hit_pos_yaw"] = wp.to_torch(self._hit_yaw)
            self._views["mount_pos_w"] = wp.to_torch(self._mount)
            # Keep the orientation at capture time for scans held across control steps.
            self._mount_yaw = wp.zeros(worlds, dtype=wp.float32, device=device)
            self._views["mount_yaw"] = wp.to_torch(self._mount_yaw).unsqueeze(-1)
        else:
            self._height = wp.zeros(grid, dtype=wp.float32, device=device)
            self._views["height"] = wp.to_torch(self._height)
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
                config.ray_start_height if isinstance(config, HeightMapConfig) else 0.0,
                config.nominal_height if isinstance(config, PerspectiveHeightMapConfig) else 0.0,
                config.ray_length, wp.uint64(self._mesh.id),
                self._height, self._valid, self._hit_pos, self._hit_yaw, self._mount, self._mount_yaw,
            ],
            device=self.model.device,
        )

    @override
    def reset(self, state: newton.State, mask: torch.Tensor) -> None:
        self.sample(state, reset=True, reset_mask=mask)

    @override
    def checkpoint_views(self) -> dict[str, torch.Tensor]:
        views = self._views.copy()
        if self._steps_until_refresh is not None:
            views["steps_until_refresh"] = self._steps_until_refresh.unsqueeze(-1)
        return views

    @override
    def read(self, state: newton.State, fields: tuple[str, ...]) -> TensorDict:
        return TensorDict(
            {name: self._views[name].clone() for name in fields},
            batch_size=[self.model.world_count],
        )
