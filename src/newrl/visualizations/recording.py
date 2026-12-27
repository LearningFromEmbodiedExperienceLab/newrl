"""Headless mp4 rendering, live during playback or from recorded body poses."""

from math import atan2, cos, degrees, radians, sin
from pathlib import Path
from typing import TYPE_CHECKING, override

import newton
import torch
import warp as wp

if TYPE_CHECKING:
    from newrl.core.env import StatefulEnvironment
    from .configs import Mp4ViewerConfig


class Mp4Renderer(newton.viewer.ViewerGL):
    """Headless ViewerGL that encodes finished frames of one world into an mp4.

    Playback logs the live state every frame and opens one clip with ``start``.
    ``newrl eval`` renders several clips from recorded poses with the same object.
    The camera either follows a body or, for a task with goal points, stays put
    and frames the start and the goal.
    """

    def __init__(self, cfg: "Mp4ViewerConfig", env: "StatefulEnvironment", *, fps: int) -> None:
        import pyglet

        # pyglet picks its display backend when it first opens one, so EGL has
        # to be requested before the window exists or it looks for an X server.
        pyglet.options["headless"] = True
        super().__init__(width=cfg.width, height=cfg.height, headless=True)
        self._cfg = cfg
        self._env = env
        self._fps = fps
        self._follow = _follow_bodies(env, cfg.follow)
        self._writer = None
        self._world = 0
        self._goal: torch.Tensor | None = None
        self._anchor: torch.Tensor | None = None
        self._target: torch.Tensor | None = None
        # Playback draws the goal of the live state; recorded clips pass their own.
        self.live = False

    def start(self, path: Path, *, world: int = 0) -> None:
        import imageio

        self.stop()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = imageio.get_writer(
            str(path), fps=self._fps, quality=self._cfg.quality, macro_block_size=None
        )
        self._world, self._anchor, self._target = world, None, None

    def stop(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def set_goal(self, points: torch.Tensor | None) -> None:
        """World-space goal points ``[num_points, 3]`` of the rendered world."""
        self._goal = None if points is None else points.detach().cpu().float()

    @override
    def begin_frame(self, time: float, *, jump: bool = False) -> None:
        super().begin_frame(time)

    @override
    def log_state(self, state: newton.State) -> None:
        super().log_state(state)
        if self.live:
            points = self._env.mdp.goal_points(self._env.mdp_state)
            self.set_goal(None if points is None else points[self._world])
        if self._follow is not None:
            body = wp.to_torch(state.body_q)[int(self._follow[self._world]), :3]
            self._target = body.detach().cpu().float() + self._offset()

    @override
    def end_frame(self) -> None:
        if self._goal is not None:
            points = (self._goal + self._offset()).numpy()
            colors = wp.array([(1.0, 0.55, 0.1)] * len(points), dtype=wp.vec3)
            self.log_points("goal", wp.array(points, dtype=wp.vec3), radii=0.018, colors=colors)
        if self._target is not None:
            self._aim(self._target)
        super().end_frame()
        if self._writer is not None:
            self._writer.append_data(self.get_frame().numpy())

    def _offset(self) -> torch.Tensor:
        if self.world_offsets is None:
            return torch.zeros(3)
        return torch.as_tensor(self.world_offsets.numpy()[self._world], dtype=torch.float32)

    def _aim(self, target: torch.Tensor) -> None:
        cfg = self._cfg
        distance, rise = cfg.distance, cfg.rise
        if cfg.camera == "fixed" or (cfg.camera == "auto" and self._goal is not None):
            if self._anchor is None:
                # Frame the whole path from where the body starts to the goal.
                goal = target if self._goal is None else self._goal.mean(0) + self._offset()
                self._anchor = torch.cat(((target[:2] + goal[:2]) / 2, target[2:]))
                self._span = float((target[:2] - goal[:2]).norm())
            target = self._anchor
            scale = 1 + .4 * self._span / distance
            distance, rise = distance * scale, rise * scale
        angle = radians(cfg.azimuth)
        offset = torch.tensor((-distance * cos(angle), -distance * sin(angle), rise))
        self.set_camera(
            wp.vec3(*(target + offset).tolist()),
            pitch=-degrees(atan2(rise, distance)),
            yaw=cfg.azimuth,
        )

    @override
    def close(self) -> None:
        self.stop()
        super().close()


def _follow_bodies(env: "StatefulEnvironment", follow: str | None) -> torch.Tensor | None:
    """Model body index of the tracked body in every world."""
    entity, _, body = (follow or "").rpartition("/")
    if not body:
        body = getattr(env.mdp, "root_body", None)
        if body is None:
            return None
    robot = env.scene.entities[entity or "robot"]
    (index,), _ = robot.find_bodies(body)
    return robot.body_indices[:, index].cpu()
