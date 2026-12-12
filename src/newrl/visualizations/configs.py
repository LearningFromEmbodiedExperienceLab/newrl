"""Viewer presets and setup shared by the playback commands."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees, radians, sin
from pathlib import Path
from socket import socket
from typing import TYPE_CHECKING

import newton

from newrl.terrains import PlaneTerrainConfig
from newrl.core.terrain import Terrain
from newrl.utils.config import cs

if TYPE_CHECKING:
    from .browser import BrowserViewer
    from newrl.core.env import StatefulEnvironment
    from .timeline import Timeline


def validate_playback_speed(speed: float) -> None:
    if isinstance(speed, bool) or speed not in (0.25, 0.5, 1.0):
        raise ValueError("Playback speed must be 0.25, 0.5 or 1")


def viewer_world_offsets(terrain: Terrain | None, num_envs: int) -> tuple[float, float, float]:
    """Viewing offset applied on top of each world's simulated pose.

    Every world shares one static terrain in world coordinates. ``set_model``
    also spreads worlds by their own size. Either offset draws a robot over a
    different point on that terrain than the one it contacts, so it appears to
    float or sink wherever the ground height changes. An infinite plane is the
    same height everywhere, so multiple worlds can be separated visually.
    """
    if num_envs > 1 and (terrain == "plane" or isinstance(terrain, PlaneTerrainConfig)):
        return (2.0, 2.0, 0.0)
    return (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class GLViewerConfig:
    def build(self, env: StatefulEnvironment) -> newton.viewer.ViewerGL:
        return newton.viewer.ViewerGL()


@dataclass(frozen=True)
class UsdViewerConfig:
    """Record playback to a USD animation, with no display and no client.

    The file is the whole artifact: open it in usdview, Blender or Omniverse and
    scrub. This is the viewer for a script, a batch job or an SSH session, where
    the GL, viser and browser viewers all need a live client to render anything.
    ``path`` takes ``{task}``, and ``fps`` defaults to the control rate so one
    recorded frame is one control step.
    """

    path: str = "recordings/{task}.usd"
    fps: int | None = None
    scaling: float = 1.0

    def __post_init__(self) -> None:
        if self.fps is not None and self.fps < 1:
            raise ValueError("viewer.fps must be positive")
        if self.scaling <= 0:
            raise ValueError("viewer.scaling must be positive")

    def build(self, env: StatefulEnvironment) -> "_UsdPlaybackViewer":
        path = Path(self.path.format(task=env.config.name))
        path.parent.mkdir(parents=True, exist_ok=True)
        fps = round(1.0 / env.control_dt) if self.fps is None else self.fps
        print(f"Recording to {path}", flush=True)
        return _UsdPlaybackViewer(
            str(path), fps=fps, num_frames=None, scaling=self.scaling
        )


class _UsdPlaybackViewer(newton.viewer.ViewerUSD):
    """ViewerUSD taking the extra frame argument the playback loops pass."""

    def begin_frame(self, time: float, *, jump: bool = False) -> None:
        # A viewer-requested reset is a cut for an interactive camera; a
        # recording just keeps writing frames.
        super().begin_frame(time)


@dataclass(frozen=True)
class Mp4ViewerConfig:
    """Render playback straight to an mp4, with no display and no client.

    Needs the ``video`` extra for the encoder, and renders through EGL, so this
    is the viewer for a script, a batch job or an SSH session when the artifact
    has to be a video rather than a scene file. ``path`` takes ``{task}`` and
    ``fps`` defaults to the control rate, so one encoded frame is one control
    step and the video runs at wall-clock speed.

    The camera follows ``follow`` ("body" or "entity/body"), defaulting to the
    MDP's root body, from ``distance`` away and ``rise`` above it at
    ``azimuth`` degrees. A fixed camera loses a robot that walks several metres.
    """

    path: str = "recordings/{task}.mp4"
    width: int = 960
    height: int = 540
    fps: int | None = None
    follow: str | None = None
    distance: float = 3.5
    rise: float = 1.5
    azimuth: float = 135.0
    quality: int = 7

    def __post_init__(self) -> None:
        if min(self.width, self.height) < 16:
            raise ValueError("viewer.width and viewer.height must be at least 16")
        if self.fps is not None and self.fps < 1:
            raise ValueError("viewer.fps must be positive")
        if self.distance <= 0:
            raise ValueError("viewer.distance must be positive")
        if not 1 <= self.quality <= 10:
            raise ValueError("viewer.quality must be between 1 and 10")

    def build(self, env: StatefulEnvironment) -> "_Mp4PlaybackViewer":
        path = Path(self.path.format(task=env.config.name))
        path.parent.mkdir(parents=True, exist_ok=True)
        fps = round(1.0 / env.control_dt) if self.fps is None else self.fps
        print(f"Recording to {path}", flush=True)
        return _Mp4PlaybackViewer(
            path, self, fps=fps, follow=_follow_body(env, self.follow)
        )


def _follow_body(env: StatefulEnvironment, follow: str | None) -> int | None:
    """Model body index in world 0 for the camera to track, if any."""
    entity, _, body = (follow or "").rpartition("/")
    if not body:
        body = getattr(env.mdp, "root_body", None)
        if body is None:
            return None
    robot = env.scene.entities[entity or "robot"]
    (index,), _ = robot.find_bodies(body)
    return int(robot.body_indices[0][index])


class _Mp4PlaybackViewer(newton.viewer.ViewerGL):
    """Headless ViewerGL that encodes every finished frame into an mp4."""

    def __init__(
        self, path: Path, cfg: Mp4ViewerConfig, *, fps: int, follow: int | None
    ) -> None:
        import pyglet

        # pyglet picks its display backend when it first opens one, so EGL has
        # to be requested before the window exists or it looks for an X server.
        pyglet.options["headless"] = True
        super().__init__(width=cfg.width, height=cfg.height, headless=True)
        import imageio

        self._writer = imageio.get_writer(
            str(path), fps=fps, quality=cfg.quality, macro_block_size=None
        )
        self._cfg = cfg
        self._follow = follow
        self._target: tuple[float, float, float] | None = None

    def begin_frame(self, time: float, *, jump: bool = False) -> None:
        super().begin_frame(time)

    def log_state(self, state: newton.State) -> None:
        super().log_state(state)
        if self._follow is not None:
            import warp as wp

            self._target = tuple(
                float(v) for v in wp.to_torch(state.body_q)[self._follow, :3]
            )

    def end_frame(self) -> None:
        if self._target is not None:
            self._aim(self._target)
        super().end_frame()
        self._writer.append_data(self.get_frame().numpy())

    def _aim(self, target: tuple[float, float, float]) -> None:
        import warp as wp

        cfg = self._cfg
        angle = radians(cfg.azimuth)
        offset = (-cfg.distance * cos(angle), -cfg.distance * sin(angle), cfg.rise)
        position = tuple(t + o for t, o in zip(target, offset))
        self.set_camera(
            wp.vec3(*position),
            pitch=-degrees(atan2(cfg.rise, cfg.distance)),
            yaw=cfg.azimuth,
        )

    def close(self) -> None:
        self._writer.close()
        super().close()


@dataclass(frozen=True)
class ViserViewerConfig:
    host: str = "127.0.0.1"
    port: int = 8081

    def __post_init__(self) -> None:
        if not 0 <= self.port <= 65535:
            raise ValueError("viewer.port must be between 0 and 65535")

    def build(self, env: StatefulEnvironment) -> newton.viewer.ViewerViser:
        port = viewer_port_or_ephemeral(self.host, self.port)
        return newton.viewer.ViewerViser(host=self.host, port=port)


@dataclass(frozen=True)
class BrowserViewerConfig:
    port: int = 8081
    splat_path: str | None = None
    recording_dir: str = "recordings"
    terrain_origin_frames: bool = True
    terrain_scan_mesh: bool = True
    camera_preview: bool = False
    task_visualizations: bool = True
    paused: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.port <= 65535:
            raise ValueError("viewer.port must be between 0 and 65535")

    def build(self, env: StatefulEnvironment, *, timeline: Timeline | None = None) -> BrowserViewer:
        from .browser import BrowserViewer

        if self.camera_preview:
            with env._stream():
                env.scene.enable_camera_previews()
        return BrowserViewer(
            env.scene, self.port, self.splat_path,
            recording_dir=self.recording_dir, task_name=env.config.name,
            timeline=timeline,
            terrain_origin_frames=self.terrain_origin_frames,
            terrain_scan_mesh=self.terrain_scan_mesh,
            paused=self.paused,
        )


cs.store("gl", GLViewerConfig(), group="viewer")
cs.store("usd", UsdViewerConfig(), group="viewer")
cs.store("mp4", Mp4ViewerConfig(), group="viewer")
cs.store("viser", ViserViewerConfig(), group="viewer")
cs.store("browser", BrowserViewerConfig(), group="viewer")


def viewer_port_or_ephemeral(host: str, port: int) -> int:
    """Use the requested port when free, otherwise ask the OS for a free one."""
    if port == 0:
        return 0
    try:
        with socket() as probe:
            probe.bind((host, port))
    except OSError:
        print(
            f"Viewer port {port} is unavailable. Requesting an available port.",
            flush=True,
        )
        return 0
    return port


