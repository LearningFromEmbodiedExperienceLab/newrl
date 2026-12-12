"""Body-mounted camera that renders the simulated scene."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import isfinite, pi
from typing import TYPE_CHECKING, override

import newton
import torch
import warp as wp
from newton.sensors import SensorCamera
from tensordict import TensorDict

from newrl.core.sensors import Sensor, SensorConfig

if TYPE_CHECKING:
    from newrl.core.scene import Entity, Scene

_MIN_FP16_DEPTH = wp.constant(2.0 ** -24)


class FrameCamera(Sensor, ABC):
    """Body-mounted camera sampled after the control step."""

    requires_bvh_refit: bool

    @abstractmethod
    def sample(
        self,
        state: newton.State,
        *,
        reset: bool = False,
        reset_mask: torch.Tensor | None = None,
    ) -> None:
        """Refresh due worlds or the worlds selected for an immediate reset frame."""

    @override
    def reset(self, state: newton.State, mask: torch.Tensor) -> None:
        self.sample(state, reset=True, reset_mask=mask)


def camera_refresh_mask(
    remaining: torch.Tensor | None,
    interval: int,
    *,
    reset: bool,
    reset_mask: torch.Tensor | None,
    tick: int = 1,
) -> torch.Tensor | None:
    """Advance per-world capture clocks, or restart clocks selected for reset."""
    if remaining is None:
        return reset_mask
    if reset:
        if reset_mask is None:
            remaining.fill_(interval)
        else:
            remaining.masked_fill_(reset_mask, interval)
        return reset_mask
    remaining.sub_(tick)
    due = remaining <= 0
    remaining.add_(due, alpha=interval)
    return due


@dataclass(frozen=True)
class CameraConfig(SensorConfig):
    """Pinhole camera with a body-relative mount in the forward-left-up frame.

    Position is in meters and roll, pitch, yaw are in radians about X, Y, Z.
    The camera looks along the mount's +X axis, with +Z up, so a positive
    pitch looks down. Each world samples on reset and holds its frame for
    ``update_every`` control steps between captures.

    ``outputs`` selects the images one ray trace produces: ``"rgb"`` as uint8
    RGB and ``"depth"`` as FP16 meters, with zero for invalid pixels. Both
    come from the same trace, which costs about as much as either alone, so
    ask for both rather than mounting two cameras.
    """

    entity: str = "robot"
    body: str = "base_link"
    pos: tuple[float, float, float] = (0.3, 0.0, 0.1)
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)
    width: int = 64
    height: int = 48
    fov_y: float = pi / 3
    max_depth: float = 8.0
    update_every: int = 1  # Control steps between frames.
    outputs: tuple[str, ...] = ("rgb",)

    def __post_init__(self) -> None:
        if not all(
            len(offset) == 3 and all(map(isfinite, offset))
            for offset in (self.pos, self.rpy)
        ):
            raise ValueError("Camera pos and rpy must be finite XYZ triples")
        if min(self.width, self.height) < 1 or not 0 < self.fov_y < pi:
            raise ValueError("Camera dimensions must be positive and fov_y must be in (0, pi)")
        if not 0 < self.max_depth <= 65504.0:
            raise ValueError("Camera max_depth must be positive and fit in FP16")
        if type(self.update_every) is not int or self.update_every < 1:
            raise ValueError("Camera update_every must be a positive integer")
        if not self.outputs or set(self.outputs) - {"rgb", "depth"}:
            raise ValueError("Camera outputs must be a non-empty subset of ('rgb', 'depth')")

    @override
    def build(self, scene: "Scene") -> "Camera":
        return Camera(self, scene.entities[self.entity], scene.model)


@wp.kernel(enable_backward=False)
def _camera_poses(
    body_q: wp.array[wp.transform],
    bodies: wp.array[wp.int32],
    mount: wp.transform,
    poses: wp.array[wp.transform],
) -> None:
    world = wp.tid()
    poses[world] = body_q[bodies[world]] * mount


@wp.kernel(enable_backward=False)
def _store_depth(
    rendered: wp.array3d[wp.float32],
    world_indices: wp.array[wp.int32],
    max_depth: float,
    depth: wp.array3d[wp.float16],
) -> None:
    world, row, col = wp.tid()
    if world_indices[world] < 0:
        return
    value = rendered[world, row, col]
    if value > 0.0 and value <= max_depth:
        # Reserve zero for invalid pixels even when a positive hit rounds down.
        depth[world, row, col] = wp.float16(wp.max(value, _MIN_FP16_DEPTH))
    else:
        depth[world, row, col] = wp.float16(0.0)


class Camera(FrameCamera):
    """One ray trace per capture, writing the configured images in place.

    Worlds that are not due keep their last frame: Newton preserves their
    pixels and the depth conversion skips them, so a camera slower than the
    control rate costs nothing on the steps between its captures.
    ``frame_index`` counts captures per world, so a reader stores one copy of
    each frame and points the steps between captures at it.
    """

    requires_bvh_refit = True

    def __init__(
        self,
        config: CameraConfig,
        entity: "Entity",
        model: newton.Model,
    ) -> None:
        self.config = config
        self.model = model
        (body,), _ = entity.find_bodies(config.body)
        self.body_ids = entity.body_indices[:, body]
        self._bodies = wp.from_torch(self.body_ids.to(torch.int32), dtype=wp.int32)
        self.shape = torch.Size((config.height, config.width))
        # Convert Newton's camera axes to the mount's forward-left-up axes.
        optical = wp.quat(0.5, -0.5, -0.5, 0.5)
        rotation = wp.quat_rpy(*map(float, config.rpy))
        self.mount_transform = wp.transform(config.pos, rotation * optical)

    @property
    @override
    def fields(self) -> tuple[str, ...]:
        rgb = ("rgb",) if "rgb" in self.config.outputs else ()
        depth = ("depth", "valid") if "depth" in self.config.outputs else ()
        return (*rgb, *depth, "frame_index")

    @override
    def initialize(self, scene: "Scene") -> None:
        config = self.config
        device = self.model.device
        worlds = self.model.world_count
        self._camera = SensorCamera(self.model, load_textures="rgb" in config.outputs)
        if "rgb" in config.outputs:
            self._camera.create_default_light()
        self._poses = wp.empty(worlds, dtype=wp.transform, device=device)
        self._rays = self._camera.compute_camera_rays_pinhole(
            config.width, config.height, fov=config.fov_y, device=device
        )
        self._color = (
            self._camera.allocate_image_color(worlds, config.width, config.height)
            if "rgb" in config.outputs else None
        )
        self._depth = (
            self._camera.allocate_image(worlds, config.width, config.height, wp.float16)
            if "depth" in config.outputs else None
        )
        # Newton renders depth in FP32; the conversion to FP16 meters reads this.
        self._rendered = (
            self._camera.allocate_image(worlds, config.width, config.height, wp.float32)
            if self._depth is not None else None
        )
        reference = self._color if self._color is not None else self._depth
        torch_device = wp.to_torch(reference).device
        # RGBA bytes of each pixel; the alpha channel is dropped on read.
        self._color_view = (
            wp.to_torch(self._color).view(torch.uint8).reshape(worlds, config.height, config.width, 4)
            if self._color is not None else None
        )
        self._depth_view = wp.to_torch(self._depth) if self._depth is not None else None
        self._world_indices = torch.arange(worlds, dtype=torch.int32, device=torch_device)
        self._frame_index = torch.zeros(worlds, dtype=torch.int64, device=torch_device)
        self._steps_until_refresh = (
            self._world_indices.new_full((worlds,), config.update_every, dtype=torch.int64)
            if config.update_every > 1
            else None
        )

    @override
    def sample(
        self,
        state: newton.State,
        *,
        reset: bool = False,
        reset_mask: torch.Tensor | None = None,
    ) -> None:
        """Refresh due worlds or the worlds selected for an immediate reset frame."""
        due = camera_refresh_mask(
            self._steps_until_refresh, self.config.update_every,
            reset=reset, reset_mask=reset_mask,
        )

        world_indices = None
        if due is not None:
            selected = torch.where(
                due, self._world_indices, int(SensorCamera.WorldRenderFlag.DISABLE_PRESERVE)
            )
            world_indices = wp.from_torch(selected, dtype=wp.int32)
        wp.launch(
            _camera_poses, dim=self.model.world_count,
            inputs=[state.body_q, self._bodies, self.mount_transform, self._poses],
            device=self.model.device,
        )
        self._camera.update(
            state, self._poses, self._rays,
            color_image=self._color, forward_depth_image=self._rendered,
            world_indices=world_indices,
        )
        if self._depth is not None:
            wp.launch(
                _store_depth, dim=self._depth.shape,
                inputs=[
                    self._rendered,
                    wp.from_torch(self._world_indices) if world_indices is None else world_indices,
                    self.config.max_depth,
                    self._depth,
                ],
                device=self.model.device,
            )
        self._frame_index.add_(1 if due is None else due)

    @override
    def checkpoint_views(self) -> dict[str, torch.Tensor]:
        views = {"frame_index": self._frame_index.unsqueeze(-1)}
        if self._color_view is not None:
            views["rgb"] = self._color_view
        if self._depth_view is not None:
            views["depth"] = self._depth_view
        if self._steps_until_refresh is not None:
            views["steps_until_refresh"] = self._steps_until_refresh.unsqueeze(-1)
        return views

    def rgb_frame(self, world: int) -> torch.Tensor:
        """Return one world's latest cached RGB image, ``[H, W, 3]`` uint8."""
        return self._color_view[world, ..., :3]

    def depth_frame(self, world: int) -> torch.Tensor:
        """Return a view of one world's latest cached depth in meters."""
        return self._depth_view[world]

    @override
    def read(self, state: newton.State, fields: tuple[str, ...]) -> TensorDict:
        values = {}
        if "rgb" in fields:
            values["rgb"] = self._color_view[..., :3].clone()
        if "depth" in fields:
            values["depth"] = self._depth_view.clone()
        if "valid" in fields:
            values["valid"] = self._depth_view > 0
        if "frame_index" in fields:
            values["frame_index"] = self._frame_index.unsqueeze(-1).clone()
        return TensorDict(values, batch_size=[self.model.world_count])
