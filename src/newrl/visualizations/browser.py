"""Local Three.js playback for Newton meshes and static Gaussian scenes."""

import base64
import gzip
import hashlib
import json
import re
import shutil
import socket
import struct
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from functools import cached_property
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from subprocess import SubprocessError, run
from threading import Condition, Event, Lock, Thread
from time import monotonic, sleep
from typing import override, TYPE_CHECKING
from urllib.parse import urlsplit
from uuid import uuid4

import newton
import numpy as np
import torch
from newton._src.viewer.utils import prepare_viewer_texture

from newrl.sensors import Camera, GaussianCamera
from newrl.utils.gaussian_scene import resolve_gaussian_scene
from .camera_preview import CameraPreviews
from .indoor import indoor_mesh, navigation_lines
from .configs import validate_playback_speed
from newrl.core.markers import Marker, Pose, RobotGhost, check_pose

if TYPE_CHECKING:
    from torch import Tensor


PROTOCOL = 19
FRAME_MAGIC = b"NRF2"
# Unacknowledged live-frame bytes and frames per client. Over a slow link or a
# busy browser these bound the stale data queued in TCP and SSH buffers; the
# client then skips to the newest frame instead of replaying a backlog. Twelve
# frames sustain 50 Hz up to a 240 ms round trip.
STREAM_BUDGET = 256 * 1024
STREAM_FRAMES = 12
# Meshes at least this large get their own cacheable geometry bundle so a
# change elsewhere in the scene does not invalidate them.
LARGE_MESH_BYTES = 1 << 20
_WEBSOCKET_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _raw(values, dtype):
    return np.ascontiguousarray(values, dtype=dtype).tobytes()


def _ragged(keep, values):
    """Pack per-world uint32 counts of kept rows, then the kept rows as float32 in world order."""
    return _raw(keep.sum(axis=1), "<u4") + _raw(values[keep], "<f4")


def _shuffle(raw: bytes) -> bytes:
    """Group the bytes of 4-byte words by significance so gzip finds their redundancy."""
    return np.frombuffer(raw, np.uint8).reshape(-1, 4).T.tobytes()


def _quat_multiply(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack((
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ), axis=-1)


def _quat_rotate(q, v):
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _transform_multiply(a, b):
    """Compose ``[px, py, pz, qx, qy, qz, qw]`` transforms like ``wp.transform_multiply``."""
    return np.concatenate(
        (a[..., :3] + _quat_rotate(a[..., 3:], b[..., :3]), _quat_multiply(a[..., 3:], b[..., 3:])),
        axis=-1,
    )


class _Asset:
    """Immutable response body, gzip-compressed once on first use."""

    def __init__(self, raw: bytes, level: int = 6):
        self.raw = raw
        self.level = level
        self._lock = Lock()

    @cached_property
    def etag(self) -> str:
        return '"' + hashlib.sha256(self.raw).hexdigest()[:32] + '"'

    @property
    def compressed(self) -> bytes:
        with self._lock:
            return self._compressed

    @cached_property
    def _compressed(self) -> bytes:
        return gzip.compress(self.raw, compresslevel=self.level)


@dataclass(frozen=True)
class _Frame:
    """A published snapshot. Chunks are immutable and versioned by the frame that last changed them."""

    id: int
    meta: dict
    chunks: dict[str, bytes]
    versions: dict[str, int]

    def encode(self, meta: dict, keys) -> bytes:
        """Encode ``keys`` as little-endian arrays after a JSON header padded to 4-byte alignment."""
        layout = {}
        payload = []
        offset = 0
        for key in keys:
            raw = self.chunks[key]
            layout[key] = (offset, len(raw))
            payload.append(raw)
            offset += len(raw)
        header = json.dumps({**self.meta, **meta, "chunks": layout}, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 4)
        return FRAME_MAGIC + struct.pack("<I", len(header)) + header + b"".join(payload)

    def keyframe(self) -> bytes:
        return self.encode({}, self.chunks)


@dataclass
class _StreamClient:
    """Per-connection delivery state guarded by the viewer's frame condition."""

    sent: dict[str, int] = field(default_factory=dict)
    hidden: frozenset[str] = frozenset()
    inflight: deque = field(default_factory=deque)
    inflight_bytes: int = 0
    frame_sent: int | None = None
    state_sent: dict | None = None
    resend: bool = False
    closed: bool = False

    def deliverable(self, frame: _Frame | None) -> bool:
        return frame is not None and (self.resend or frame.id != self.frame_sent) and (
            not self.inflight
            or (self.inflight_bytes < STREAM_BUDGET and len(self.inflight) < STREAM_FRAMES)
        )

    def acknowledge(self, frame_id: int) -> None:
        while self.inflight and self.inflight[0][0] <= frame_id:
            self.inflight_bytes -= self.inflight.popleft()[1]

    def hide(self, keys: frozenset[str]) -> None:
        for key in self.hidden - keys:
            # Shown again: send its current value even if it has not changed.
            self.sent.pop(key, None)
            self.resend = True
        self.hidden = keys


def _websocket_send(stream, payload: bytes, opcode: int = 2) -> None:
    size = len(payload)
    if size < 126:
        header = struct.pack("!BB", 0x80 | opcode, size)
    elif size < 1 << 16:
        header = struct.pack("!BBH", 0x80 | opcode, 126, size)
    else:
        header = struct.pack("!BBQ", 0x80 | opcode, 127, size)
    stream.write(header + payload)
    stream.flush()


def _websocket_receive(stream, limit: int = 1 << 20):
    """Return ``(opcode, payload)`` for one masked client frame, or ``None`` at end of stream."""
    head = stream.read(2)
    if len(head) < 2:
        return None
    opcode, size = head[0] & 0x0F, head[1] & 0x7F
    if not head[1] & 0x80 or not head[0] & 0x80:
        raise ValueError("Clients must send masked, unfragmented WebSocket frames")
    if size == 126:
        size = struct.unpack("!H", stream.read(2))[0]
    elif size == 127:
        size = struct.unpack("!Q", stream.read(8))[0]
    if size > limit:
        raise ValueError("WebSocket message is too large")
    mask = stream.read(4)
    data = stream.read(size)
    if len(mask) < 4 or len(data) < size:
        return None
    unmasked = (np.frombuffer(data, np.uint8) ^ np.resize(np.frombuffer(mask, np.uint8), size)).tobytes()
    return opcode, unmasked


class ViewportRecordings:
    """Keep recordings private to this viewer until the client finalizes them."""

    def __init__(self, directory, task_name):
        self.directory = Path(directory).expanduser()
        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", task_name).strip("_")
        self.task_name = safe_name[:80] or "viewport"
        self.active = {}
        self.lock = Lock()
        self.closed = False

    def start(self, extension):
        with self.lock:
            if self.closed:
                raise ValueError("Viewer is shutting down")
            self.directory.mkdir(parents=True, exist_ok=True)
            recording_id = uuid4().hex
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            final = self.directory / f"{self.task_name}_{timestamp}_{recording_id[:12]}.{extension}"
            partial = final.with_suffix(final.suffix + ".part")
            partial.touch(exist_ok=False)
            self.active[recording_id] = (partial, final)
            return {"id": recording_id}

    def update(self, recording_id, action, chunk):
        with self.lock:
            if action == "cancel":
                paths = self.active.pop(recording_id, None)
                if paths is not None:
                    paths[0].unlink(missing_ok=True)
                return {}
            partial, final = self.active[recording_id]
            if action == "chunk":
                with partial.open("ab") as stream:
                    stream.write(chunk)
                return {}
            if not partial.stat().st_size:
                raise ValueError("The browser captured no video frames")
            partial.rename(final)
            del self.active[recording_id]
            return {"path": str(final)}

    def close(self):
        with self.lock:
            self.closed = True
            for partial, _ in self.active.values():
                partial.unlink(missing_ok=True)
            self.active.clear()


class _ViewerServer(ThreadingHTTPServer):
    """Drop open connections on close.

    Handler threads outlive ``shutdown`` while a browser keeps its connection
    alive, and would answer for the closed viewer after another takes the port.
    """

    def __init__(self, address, handler) -> None:
        self._connections = set()
        self._connections_lock = Lock()
        super().__init__(address, handler)

    @override
    def process_request(self, request, client_address):
        with self._connections_lock:
            self._connections.add(request)
        super().process_request(request, client_address)

    @override
    def shutdown_request(self, request):
        with self._connections_lock:
            self._connections.discard(request)
        super().shutdown_request(request)

    @override
    def server_close(self):
        super().server_close()
        with self._connections_lock:
            for connection in self._connections:
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass


class BrowserViewer(newton.viewer.ViewerNull):
    """Publish the latest pose snapshot and serve local viewer assets."""

    def __init__(
        self, scene, port, splat_path=None, *, recording_dir="recordings",
        task_name="viewport", timeline=None, terrain_origin_frames=True,
        terrain_scan_mesh=True, paused=False,
    ):
        assets = Path(__file__).with_name("browser_assets")
        if not (assets / "index.html").is_file():
            raise RuntimeError(
                "Build the browser viewer with npm --prefix viewer ci and npm --prefix viewer run build"
            )
        protocol = assets / "protocol.txt"
        if not protocol.is_file() or protocol.read_text().strip() != str(PROTOCOL):
            raise RuntimeError(
                "Browser viewer assets are out of date. "
                "Run npm --prefix viewer run build in the NewRL checkout."
            )
        super().__init__()
        self.meshes: dict[str, dict] = {}
        # Content-addressed mesh bundles and textures, cached by the browser across sessions.
        self._assets: dict[str, _Asset] = {}
        self.instances = {}
        self.poses: dict[str, bytes] = {}
        self.manifest: _Asset | None = None
        self._frame: _Frame | None = None
        self._dynamic_poses = None
        self.frame_id = 0
        self.frame_epoch = 0
        self._frame_condition = Condition()
        self._speed = 1.0
        self._deterministic = None
        self._task_settings = {}
        self._pending_settings = None
        self._selection = None
        self._pending_selection = None
        self._deadline = 0.0
        self._last_frame_time = None
        self._paused = Event()
        if paused:
            self._paused.set()
        self._reset_lock = Lock()
        self._reset_all = False
        self._reset_worlds = set()
        self._history_viewing = False
        self.running = True
        self.timeline = timeline
        self.monitor = None
        self.num_worlds = scene.model.world_count
        self.recordings = ViewportRecordings(recording_dir, task_name)
        self.clouds = []
        self.cloud_paths = {}
        self._markers = {}
        self._ghosts = {}
        self._ghost_poses = {}
        self._marker_poses = {}
        self._marker_vectors = {}
        self._marker_points = {}
        self._scans = {}
        self._scan_chunks = {}
        self._marker_trajectories = {}
        self._marker_curves = {}
        self._marker_bodies = {}
        self._body_world = scene.model.body_world.numpy()
        self.camera_previews = CameraPreviews(scene.cameras, scene.model.world_count)
        for i, (x, y, z) in enumerate(scene.terrain.tile_origins):
            self.add_marker(Marker(
                name=f"Tile {i + 1}", kind="frame", pose=(x, y, z, 0, 0, 0, 1),
                size=0.4, group="Terrain origins", section="Scene",
                visible=terrain_origin_frames,
            ))
        self.gpu_stats = b"null"
        self._stop_stats = Event()
        self._surface = scene.terrain.meta.get("surface")
        self._navigation = scene.terrain.meta.get("navigation")
        self._office = scene.terrain.meta.get("office")
        self._terrain_shapes = set(scene.terrain_shapes)
        self._scan_mesh = scene.terrain.mesh if terrain_scan_mesh else None
        self._body_names = {
            body: name
            for name, entity in scene.entities.items()
            for body in entity.body_indices.flatten().tolist()
        }
        self._shape_bodies = scene.model.shape_body.numpy()
        self.targets = [
            (world, name, int(entity.body_indices[world, 0].item()))
            for world in range(scene.model.world_count)
            for name, entity in scene.entities.items()
        ]
        sources = []
        self.cameras = []
        camera_bodies = []
        if splat_path is not None:
            source, pose = resolve_gaussian_scene(splat_path, browser=True)
            sources.append(("Gaussian scene", source, pose))
        for name, sensor in scene.sensors.items():
            if isinstance(sensor, (Camera, GaussianCamera)):
                config = sensor.config
                self.cameras.append({
                    "name": name,
                    "mount": list(sensor.mount_transform),
                    "fovY": config.fov_y,
                    "aspect": config.width / config.height,
                    "width": config.width,
                    "height": config.height,
                    "previewFields": [
                        field for field in sensor.fields if field in ("rgb", "depth")
                    ] if name in scene.cameras else [],
                })
                camera_bodies.append(sensor.body_ids.tolist())
            if isinstance(sensor, GaussianCamera):
                sources.append(
                    (name, sensor.source, sensor.world_from_cloud)
                )
        self._camera_bodies = np.asarray(camera_bodies, dtype=np.intp).reshape(
            len(self.cameras), scene.model.world_count
        )
        for name, source, transform in sources:
            path = Path(source).expanduser().resolve()
            if not path.is_file():
                raise ValueError(f"Gaussian scene file does not exist: {path}")
            route = f"/cloud/{len(self.clouds)}{path.suffix.lower()}"
            self.cloud_paths[route] = path
            self.clouds.append(
                {"name": name, "url": route, "transform": list(transform)}
            )

        viewer = self

        class Handler(BaseHTTPRequestHandler):
            # Keep the SSH-forwarded TCP connection alive so asset and control
            # requests reuse connections instead of paying a handshake each.
            protocol_version = "HTTP/1.1"

            def _same_origin(self):
                """Accept only pages served by this viewer, under any forwarded loopback port."""
                host = self.headers.get("Host", "")
                hostname = host.rsplit(":", 1)[0] if not host.endswith("]") else host
                return hostname in ("127.0.0.1", "localhost", "[::1]") and (
                    self.headers.get("Origin") == f"http://{host}"
                )

            def do_POST(self):
                if not self._same_origin():
                    self.send_error(403)
                    return
                parts = urlsplit(self.path).path.strip("/").split("/")
                result = {}
                status = 200
                try:
                    if parts in (["playback", "pause"], ["playback", "resume"]):
                        viewer.set_paused(parts[1] == "pause")
                        result = {"paused": viewer.is_paused()}
                    elif parts == ["playback", "speed"]:
                        speed = self._json_body().get("speed")
                        validate_playback_speed(speed)
                        viewer.speed = float(speed)
                        result = {"speed": viewer.speed}
                    elif parts == ["playback", "deterministic"]:
                        value = self._json_body().get("deterministic")
                        if type(value) is not bool or viewer.deterministic is None:
                            raise ValueError("A policy and a boolean action mode are required")
                        viewer.deterministic = value
                        result = {"deterministic": viewer.deterministic}
                    elif parts == ["playback", "settings"]:
                        viewer.request_settings(self._json_body())
                        result = {"queued": True}
                    elif parts == ["playback", "selection"]:
                        viewer.request_selection(self._json_body())
                        result = {"queued": True}
                    elif parts == ["playback", "reset"]:
                        result = viewer._apply_reset_request(self._json_body())
                    elif parts == ["playback", "view"]:
                        result = viewer._apply_view_request(self._json_body())
                    elif viewer.monitor is not None and len(parts) == 2 and parts[0] == "training":
                        viewer.monitor.control(parts[1], self._json_body())
                        result = viewer.monitor.status()
                    elif timeline is not None and len(parts) == 3 and parts[:2] == ["timeline", "branch"]:
                        timeline.request_branch(int(parts[2]))
                    else:
                        result = self._recording_request(parts)
                except KeyError:
                    status, result = 404, {"error": "Recording or timeline frame not found"}
                except (ValueError, TimeoutError, json.JSONDecodeError) as error:
                    status, result = 400, {"error": str(error)}
                except OSError as error:
                    status, result = 500, {"error": str(error)}
                payload = json.dumps(result).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _json_body(self):
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 <= size <= 4096:
                    raise ValueError("Invalid request body size")
                if size == 0:
                    return {}
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Request body must be a JSON object")
                return payload

            def _recording_request(self, parts):
                if len(parts) != 3 or parts[0] != "recordings":
                    raise KeyError
                _, recording_id, action = parts
                if recording_id == "start" and action in ("mp4", "webm"):
                    return viewer.recordings.start(action)
                if action not in ("chunk", "finish", "cancel"):
                    raise KeyError
                chunk = None
                if action == "chunk":
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 4 * 1024 * 1024:
                        raise ValueError("Invalid video chunk size")
                    self.connection.settimeout(10)
                    chunk = self.rfile.read(size)
                    if len(chunk) != size:
                        raise ValueError("Incomplete video chunk")
                return viewer.recordings.update(recording_id, action, chunk)

            def do_GET(self):
                request = urlsplit(self.path)
                route = request.path
                if route == "/stream":
                    self._stream()
                    return
                if route in viewer._assets:
                    # Content-addressed: the URL changes whenever the bytes do.
                    self._send_asset(viewer._assets[route], "public, max-age=31536000, immutable")
                    return
                if route == "/scene.json":
                    with viewer._frame_condition:
                        viewer._frame_condition.wait_for(
                            lambda: viewer.manifest is not None or not viewer.running, timeout=1.0
                        )
                    if viewer.manifest is None:
                        self._send_payload(None)
                    else:
                        # Revalidate: the same port can serve another scene on a later run.
                        self._send_asset(viewer.manifest, "no-cache", "application/json")
                    return
                if route.startswith("/camera/"):
                    try:
                        _, camera, world, field = route.lstrip("/").split("/")
                        camera = int(camera)
                        if not 0 <= camera < len(viewer.cameras):
                            raise ValueError
                        name = viewer.cameras[camera]["name"]
                        cached = viewer.camera_previews.request(name, int(world), field)
                    except (KeyError, ValueError):
                        self.send_error(404, "Camera preview unavailable")
                        return
                    if cached is None:
                        self.send_response(204)
                        self.end_headers()
                    elif self.headers.get("If-None-Match") == cached[0]:
                        self.send_response(304)
                        self.end_headers()
                    else:
                        tag, payload = cached
                        self.send_response(200)
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(len(payload)))
                        self.send_header("ETag", tag)
                        self.end_headers()
                        self.wfile.write(payload)
                    return
                if viewer.monitor is not None and route == "/training.json":
                    self._send_payload(json.dumps(viewer.monitor.status()).encode())
                    return
                if timeline is not None and route == "/timeline.json":
                    self._send_payload(json.dumps(timeline.index()).encode())
                    return
                if timeline is not None and route.startswith("/timeline/frame/"):
                    try:
                        frame = timeline.frame(int(route.removeprefix("/timeline/frame/")))
                    except (ValueError, KeyError):
                        self.send_error(404, "Timeline frame is no longer available")
                        return
                    self._send_payload(frame.poses, content_type="application/octet-stream", headers={
                        "X-Timeline-Branchable": str(int(frame.checkpoint is not None)),
                    })
                    return
                if route == "/gpu.json":
                    self._send_payload(viewer.gpu_stats)
                    return
                path = viewer.cloud_paths.get(route)
                if route == "/":
                    path = assets / "index.html"
                elif route.startswith("/assets/"):
                    candidate = (assets / route.lstrip("/")).resolve()
                    if candidate.is_relative_to(assets.resolve()):
                        path = candidate
                if path is None or not path.is_file():
                    self.send_error(404)
                    return
                types = {
                    ".html": "text/html",
                    ".css": "text/css",
                    ".js": "text/javascript",
                    ".wasm": "application/wasm",
                }
                compressed = path.with_name(path.name + ".gz")
                use_gzip = route.startswith("/assets/") and compressed.is_file() and self._accepts_gzip()
                source = compressed if use_gzip else path
                with source.open("rb") as stream:
                    self.send_response(200)
                    self.send_header(
                        "Content-Type",
                        types.get(path.suffix, "application/octet-stream"),
                    )
                    self.send_header("Content-Length", str(source.stat().st_size))
                    self.send_header("Vary", "Accept-Encoding")
                    if use_gzip:
                        self.send_header("Content-Encoding", "gzip")
                    if route == "/":
                        self.send_header("Cache-Control", "no-cache")
                    elif re.fullmatch(r"/assets/[^/]+-[\w-]+\.(js|css)", route):
                        self.send_header("Cache-Control", "public, max-age=31536000, immutable")
                    self.end_headers()
                    shutil.copyfileobj(stream, self.wfile)

            def _send_asset(self, asset, cache_control, content_type="application/octet-stream"):
                if self.headers.get("If-None-Match") == asset.etag:
                    self.send_response(304)
                    self.send_header("ETag", asset.etag)
                    self.send_header("Cache-Control", cache_control)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                use_gzip = self._accepts_gzip()
                self._send_payload(
                    asset.compressed if use_gzip else asset.raw, content_type=content_type,
                    headers={
                        "Cache-Control": cache_control, "ETag": asset.etag,
                        **({"Content-Encoding": "gzip"} if use_gzip else {}),
                    },
                )

            def _stream(self):
                """Push live frames over a WebSocket with acknowledgement-based flow control.

                Each client receives only the chunks that changed since it last
                received them and that it has not hidden. A frame is sent only
                while the unacknowledged bytes and frames stay within
                ``STREAM_BUDGET`` and ``STREAM_FRAMES``, so a slow link or client
                skips intermediate frames instead of queueing them.
                """
                key = self.headers.get("Sec-WebSocket-Key")
                if (
                    not self._same_origin() or key is None
                    or self.headers.get("Upgrade", "").lower() != "websocket"
                ):
                    self.send_error(400, "Expected a same-origin WebSocket upgrade")
                    return
                accept = base64.b64encode(hashlib.sha1(key.encode() + _WEBSOCKET_GUID).digest()).decode()
                self.send_response(101)
                self.send_header("Upgrade", "websocket")
                self.send_header("Connection", "Upgrade")
                self.send_header("Sec-WebSocket-Accept", accept)
                self.end_headers()
                self.wfile.flush()
                self.close_connection = True
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                client = _StreamClient()
                condition = viewer._frame_condition

                def receive():
                    try:
                        while (message := _websocket_receive(self.rfile)) is not None:
                            opcode, data = message
                            if opcode == 8:
                                break
                            if opcode != 1:
                                continue
                            payload = json.loads(data)
                            with condition:
                                if "ack" in payload:
                                    client.acknowledge(int(payload["ack"]))
                                if "hidden" in payload:
                                    client.hide(frozenset(map(str, payload["hidden"])))
                                condition.notify_all()
                    except (OSError, ValueError):
                        pass
                    finally:
                        with condition:
                            client.closed = True
                            condition.notify_all()

                reader = Thread(target=receive, daemon=True)
                reader.start()

                def wanted():
                    return (
                        client.closed or not viewer.running or client.deliverable(viewer._frame)
                        or viewer._playback_state() != client.state_sent
                    )

                try:
                    while True:
                        with condition:
                            condition.wait_for(wanted, timeout=5.0)
                            if client.closed or not viewer.running:
                                break
                            frame = viewer._frame
                            state = viewer._playback_state()
                            if client.deliverable(frame):
                                keys = [
                                    key for key, version in frame.versions.items()
                                    if key not in client.hidden and client.sent.get(key, -1) < version
                                ]
                                # Send the choice list only on connection or a settings change.
                                header = state if client.state_sent is None or (
                                    state["settings"] != client.state_sent["settings"]
                                ) else {k: v for k, v in state.items() if k != "settings"}
                                message = frame.encode(header, keys)
                                client.sent.update((key, frame.versions[key]) for key in keys)
                                client.inflight.append((frame.id, len(message)))
                                client.inflight_bytes += len(message)
                                client.resend = False
                                client.frame_sent = frame.id
                            elif state != client.state_sent:
                                header = json.dumps(state).encode()
                                header += b" " * (-len(header) % 4)
                                message = FRAME_MAGIC + struct.pack("<I", len(header)) + header
                            else:
                                continue
                            client.state_sent = state
                        _websocket_send(self.wfile, message)
                except OSError:
                    pass
                finally:
                    with condition:
                        client.closed = True
                    try:
                        self.connection.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    reader.join(timeout=1.0)

            def _accepts_gzip(self):
                for item in self.headers.get("Accept-Encoding", "").split(","):
                    encoding, *parameters = item.strip().lower().split(";")
                    if encoding == "gzip":
                        try:
                            return all(float(p.split("=", 1)[1]) > 0 for p in parameters if p.strip().startswith("q="))
                        except ValueError:
                            return False
                return False

            def _send_payload(self, payload, *, content_type="application/json", headers=()):
                headers = dict(headers)
                self.send_response(200 if payload is not None else 204)
                self.send_header("Cache-Control", headers.pop("Cache-Control", "no-store"))
                self.send_header("Vary", "Accept-Encoding")
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload or b"")))
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                if payload is not None:
                    self.wfile.write(payload)

            def log_message(self, *args):
                pass

        try:
            self.server = _ViewerServer(("127.0.0.1", port), Handler)
        except OSError:
            if port == 0:
                raise
            print(
                f"Viewer port {port} is unavailable. Requesting an available port.",
                flush=True,
            )
            self.server = _ViewerServer(("127.0.0.1", 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self._stats_thread = None
        if scene.model.device.uuid and (smi := shutil.which("nvidia-smi")):
            self._stats_thread = Thread(
                target=self._sample_gpu, args=(smi, scene.model.device.uuid), daemon=True
            )
            self._stats_thread.start()
        print(
            f"NewRL browser viewer running at: http://127.0.0.1:{self.server.server_port}",
            flush=True,
        )

    def _sample_gpu(self, smi, device_uuid):
        command = [
            smi, "-i", device_uuid,
            "--query-gpu=utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop_stats.is_set():
            try:
                sample = run(command, check=True, capture_output=True, text=True, timeout=1)
                utilization, used, total = (
                    int(value.strip()) if value.strip().isdigit() else None
                    for value in sample.stdout.strip().split(",")
                )
                self.gpu_stats = json.dumps({
                    "utilization": utilization, "usedMiB": used, "totalMiB": total,
                }).encode()
            except (OSError, SubprocessError, ValueError):
                self.gpu_stats = b"null"
            self._stop_stats.wait(1)

    def set_model(self, model):
        super().set_model(model)
        self._batches_by_name = {batch.name: batch for batch in self._shape_instances.values()}
        self._publish_scan_mesh()

    def _publish_scan_mesh(self) -> None:
        """Publish Terrain.mesh as a separate overlay from collision ground."""
        mesh = self._scan_mesh
        if mesh is None or not len(mesh.indices):
            return
        name = "terrain_scan_mesh"
        self.meshes[name] = {
            "points": _raw(np.asarray(mesh.vertices).reshape(-1, 3), "<f4"),
            "indices": _raw(np.asarray(mesh.indices).ravel(), "<u4"),
        }
        self.poses[name] = _raw([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], "<f4")
        self.instances[name] = {
            "mesh": name,
            "count": 1,
            "layers": [["Scan mesh"]],
            "meshGeometry": True,
            "scales": [[1.0, 1.0, 1.0]],
            "colors": [[0.333, 0.867, 0.933]],
            "opacities": [0.45],
        }

    def add_marker(self, marker: Marker, *, section: str | None = None) -> None:
        """Register a marker before publishing the first viewport frame."""
        if section is not None:
            marker = replace(marker, section=section)
        if self.manifest is not None or marker.name in self._markers or marker.name in self._ghosts:
            raise ValueError("Register each marker once before the first frame")
        if marker.body is not None and not 0 <= marker.body < len(self._body_world):
            raise ValueError("Marker body index is out of range")
        self._markers[marker.name] = marker

    def add_ghost(self, ghost: RobotGhost, body_ids: list[int], *, section: str | None = None) -> None:
        """Reuse world zero's visual meshes as a template for each world's reference."""
        if section is not None:
            ghost = replace(ghost, section=section)
        if self.manifest is not None or ghost.name in self._ghosts or ghost.name in self._markers:
            raise ValueError("Register each marker once before the first frame")
        self._ghosts[ghost.name] = ghost, dict(zip(body_ids, range(len(body_ids)), strict=True))

    def set_ghost_poses(self, name: str, poses: "Tensor") -> None:
        _, slots = self._ghosts[name]
        if poses.shape != (self.num_worlds, len(slots), 7):
            raise ValueError("Ghost poses require shape [num_worlds, num_bodies, 7]")
        values = poses.detach().cpu().numpy()
        # An empty chunk hides the ghost until its poses are finite again.
        self._ghost_poses[name] = _raw(values, "<f4") if np.isfinite(values).all() else b""

    def _ghost_manifest(self):
        specs = []
        for ghost, slots in self._ghosts.values():
            shapes = []
            for batch in self._batches_by_name.values():
                if batch.mesh not in self.meshes or not batch.flags & int(newton.ShapeFlags.VISIBLE):
                    continue
                matching = [
                    (i, slots[parent])
                    for i, shape in enumerate(batch.model_shapes)
                    if (parent := self._shape_bodies[shape]) in slots
                ]
                if not matching:
                    continue
                indices, bodies = zip(*matching, strict=True)
                indices = list(indices)
                poses = batch.xforms.numpy()[indices].tolist()
                scales = batch.scales.numpy()[indices].tolist()
                shapes.extend(
                    {"mesh": batch.mesh, "body": body, "pose": pose, "scale": scale}
                    for body, pose, scale in zip(bodies, poses, scales, strict=True)
                )
            specs.append({**asdict(ghost), "bodyCount": len(slots), "shapes": shapes})
        return specs

    def set_marker_pose(self, name: str, pose: Pose) -> None:
        """Update a marker in its original coordinate space for subsequent frames."""
        if name not in self._markers:
            raise KeyError(name)
        check_pose(pose)
        self._marker_poses[name] = pose

    def set_marker_vectors(self, name: str, vectors: "Tensor") -> None:
        """Supply XYZ origin and vector, or origin, axis and signed value for meters."""
        marker = self._markers[name]
        if marker.kind != "arrow" or marker.body is not None:
            raise ValueError("Batched vectors require a world-space arrow marker")
        width = 7 if marker.signed_limit is not None else 6
        if vectors.shape != (self.num_worlds, width):
            raise ValueError(f"Marker vectors require shape [num_worlds, {width}]")
        values = vectors.detach().cpu().numpy()
        self._marker_vectors[name] = _raw(
            np.where(np.isfinite(values).all(axis=1, keepdims=True), values, 0), "<f4"
        )

    def add_scan(self, name, config):
        self._scans[name] = {
            "rows": config.rows, "cols": config.cols, "spacing": config.spacing,
            "forward": config.forward_offset, "height": config.nominal_height,
        }

    def set_scan(self, name, sample):
        """Pack one XYZ/yaw mount and a dense half-precision range grid per world."""
        distances = sample["hit_pos_yaw"].norm(dim=-1).masked_fill(~sample["valid"], -1)
        mount = torch.cat((sample["mount_pos_w"], sample["mount_yaw"]), dim=-1)
        # Align the next chunk to four bytes even for odd grid sizes.
        values = distances.flatten(1).half().view(torch.uint8)
        packed = torch.cat((mount.contiguous().view(torch.uint8), values), dim=1).cpu().numpy()
        padding = bytes(-packed.shape[1] % 4)
        for world, row in enumerate(packed):
            self._scan_chunks[f"scan/{world}/{name}"] = row.tobytes() + padding

    def set_marker_points(self, name: str, positions: "Tensor", valid: "Tensor") -> None:
        """Supply world-space point positions and a validity mask for each world."""
        marker = self._markers[name]
        if marker.kind != "points":
            raise ValueError("Batched positions require a points marker")
        if positions.ndim != 3 or positions.shape[0] != self.num_worlds or positions.shape[-1] != 3:
            raise ValueError("Marker points require shape [num_worlds, num_points, 3]")
        if valid.shape != positions.shape[:2]:
            raise ValueError("Marker validity requires shape [num_worlds, num_points]")
        values = positions.detach().cpu().numpy()
        mask = valid.detach().cpu().numpy().astype(bool) & np.isfinite(values).all(axis=-1)
        self._marker_points[name] = _ragged(mask, values)

    def set_marker_trajectory(self, name: str, positions: "Tensor", counts: "Tensor") -> None:
        """Supply each world's trajectory: the first ``counts`` rows of ``positions``, oldest first.

        ``positions`` is ``[num_worlds, length, 3]`` in world coordinates. Each
        world's kept points travel as packed float32 after a per-world count, so
        the frame size grows with the points actually kept rather than with the
        marker's capacity.
        """
        marker = self._markers[name]
        if marker.kind != "trajectory":
            raise ValueError("Trajectories require a trajectory marker")
        if positions.shape != (self.num_worlds, marker.length, 3) or counts.shape != (self.num_worlds,):
            raise ValueError("Trajectories require positions [num_worlds, length, 3] and counts [num_worlds]")
        values = positions.detach().cpu().numpy()
        kept = np.arange(marker.length) < counts.detach().cpu().numpy()[:, None]
        self._marker_trajectories[name] = _ragged(kept, values)

    def set_marker_curves(self, name: str, control_points: "Tensor", valid: "Tensor") -> None:
        """Supply each world's Bézier curves as world-space control points.

        ``control_points`` is ``[num_worlds, curves, degree + 1, 3]`` and
        ``valid`` ``[num_worlds, curves]``. Only the valid curves travel, as
        the degree, per-world curve counts and packed float32 control points;
        the client evaluates them.
        """
        marker = self._markers[name]
        if marker.kind != "bezier":
            raise ValueError("Curves require a Bézier marker")
        if (
            control_points.ndim != 4 or control_points.shape[0] != self.num_worlds
            or control_points.shape[2] < 2 or control_points.shape[3] != 3
            or valid.shape != control_points.shape[:2]
        ):
            raise ValueError(
                "Curves require control points [num_worlds, curves, degree + 1, 3] and validity [num_worlds, curves]"
            )
        values = control_points.detach().cpu().numpy()
        keep = valid.detach().cpu().numpy().astype(bool) & np.isfinite(values).all(axis=(-2, -1))
        self._marker_curves[name] = _raw([values.shape[2] - 1], "<u4") + _ragged(keep, values)

    def _should_show_shape(self, flags, is_static, geo_type=None, *, layer=None):
        # Publish collision poses for client-side visibility without enabling
        # Newton's extra collision debugging geometry.
        return bool(flags & int(newton.ShapeFlags.COLLIDE_SHAPES)) or super()._should_show_shape(
            flags, is_static, geo_type, layer=layer
        )

    def _instance_layers(self, name, count):
        batch = self._batches_by_name.get(name)
        if batch is None:
            return [["Scene geometry"]] * count
        layers = []
        for shape in batch.model_shapes:
            if shape in self._terrain_shapes:
                layers.append(["Ground"])
                continue
            entity = self._body_names.get(self._shape_bodies[shape], "Scene geometry")
            categories = []
            if batch.flags & int(newton.ShapeFlags.VISIBLE):
                categories.append(f"{entity} visuals")
            if batch.flags & int(newton.ShapeFlags.COLLIDE_SHAPES):
                categories.append(f"{entity} collision")
            layers.append(categories)
        return layers

    @override
    def log_mesh(self, name, points, indices, normals=None, uvs=None, *, texture=None, **kwargs):
        mesh = {
            "points": _raw(points.numpy(), "<f4"),
            "indices": _raw(indices.numpy(), "<u4"),
        }
        if normals is not None:
            mesh["normals"] = _raw(normals.numpy(), "<f4")
        if texture is not None and uvs is not None and len(uvs) == len(points):
            image = prepare_viewer_texture(texture)
            if image is not None:
                height, width, channels = image.shape
                has_alpha = channels == 4 and bool(np.any(image[..., 3] < 255))
                if channels == 3:
                    image = np.pad(image, ((0, 0), (0, 0), (0, 1)), constant_values=255)
                # Newton UVs start at the bottom of the image.
                rgba = image[::-1].tobytes()
                digest = hashlib.sha256(f"{width}x{height}:".encode())
                digest.update(rgba)
                url = f"/textures/{digest.hexdigest()}.rgba"
                if url not in self._assets:
                    self._assets[url] = _Asset(rgba, level=1)
                mesh["uvs"] = _raw(uvs.numpy(), "<f4")
                mesh["texture"] = {
                    "width": width,
                    "height": height,
                    "url": url,
                    "hasAlpha": has_alpha,
                }
        self.meshes[name] = mesh

    @override
    def log_instances(
        self,
        name,
        mesh,
        xforms,
        scales,
        colors,
        materials,
        hidden=False,
        opacities=None,
    ):
        if hidden or xforms is None:
            return
        self.poses[name] = _raw(xforms.numpy(), "<f4")
        if self.manifest is None:
            batch = self._batches_by_name.get(name)
            self.instances[name] = {
                "mesh": mesh,
                "count": len(xforms),
                "layers": self._instance_layers(name, len(xforms)),
                "meshGeometry": batch is not None and batch.geo_type in (
                    newton.GeoType.MESH, newton.GeoType.CONVEX_MESH,
                ),
                "scales": scales.numpy().tolist() if scales is not None else None,
                "colors": colors.numpy().tolist() if colors is not None else None,
                "opacities": opacities.numpy().tolist()
                if opacities is not None
                else None,
            }

    @override
    def log_state(self, state):
        if self.time == self._last_frame_time:
            return
        if self.manifest is None:
            # Newton's per-batch path also records meshes, colors and scales once.
            super().log_state(state)
        body_poses = state.body_q.numpy()
        if self.manifest is not None:
            self._update_dynamic_poses(body_poses)
        self.body_positions = body_poses[[body for _, _, body in self.targets], :3]
        self.camera_body_poses = body_poses[self._camera_bodies]
        self._marker_bodies = {
            marker.body: body_poses[marker.body].tolist()
            for marker in self._markers.values()
            if marker.body is not None
        }

    def _prepare_dynamic_poses(self):
        """Gather every published batch with a body-attached shape into one pose update.

        Newton's viewer launches a kernel and copies each batch to the host
        separately, which costs a device synchronization per batch. Static
        batches keep their published poses; the rest are recomputed on the host
        from one ``body_q`` copy.
        """
        names, xforms, parents, worlds, sizes = [], [], [], [], []
        for name in self.poses:
            batch = self._batches_by_name.get(name)
            if batch is None:
                continue
            batch_parents = batch.parents.numpy()
            if (batch_parents < 0).all():
                continue
            names.append(name)
            xforms.append(batch.xforms.numpy())
            parents.append(batch_parents)
            worlds.append(batch.worlds.numpy())
            sizes.append(len(batch_parents))
        if not names:
            return
        parents = np.concatenate(parents)
        worlds = np.concatenate(worlds)
        offsets = np.zeros((len(worlds), 3), dtype=np.float32)
        shifted = (worlds >= 0) & (worlds < len(self._offsets))
        offsets[shifted] = self._offsets[worlds[shifted]]
        self._dynamic_poses = (
            names, np.cumsum(sizes)[:-1], np.concatenate(xforms), parents, offsets,
            np.asarray(self.layer.xform, dtype=np.float32),
        )

    def _update_dynamic_poses(self, body_poses):
        if self._dynamic_poses is None:
            return
        names, splits, xforms, parents, offsets, layer = self._dynamic_poses
        attached = parents >= 0
        poses = xforms.copy()
        poses[attached] = _transform_multiply(body_poses[parents[attached]], xforms[attached])
        poses[:, :3] += offsets
        poses = _transform_multiply(layer, poses)
        for name, values in zip(names, np.split(poses, splits), strict=True):
            self.poses[name] = _raw(values, "<f4")

    @override
    def begin_frame(self, time, *, jump=False):
        self.time = time
        if jump:
            self.frame_epoch += 1
            self._last_frame_time = None

    @override
    def end_frame(self, *, pace=True):
        self.camera_previews.sample()
        if self.time == self._last_frame_time:
            sleep(0.02)
            # Keep playback paced after a pause instead of catching up to wall time.
            self._deadline = monotonic()
            return
        # Scale only the next interval so speed changes never retime earlier frames.
        if self._last_frame_time is None:
            self._deadline = monotonic()
        else:
            self._deadline += (self.time - self._last_frame_time) / self.speed
        self._last_frame_time = self.time
        if self.manifest is None:
            self._offsets = self.world_offsets.numpy()
            self._publish_manifest()
            self._prepare_dynamic_poses()
        offsets = self._offsets
        targets = self.body_positions + offsets[[world for world, _, _ in self.targets]]
        chunks = {f"pose/{name}": raw for name, raw in self.poses.items()}
        chunks.update((f"ghost/{name}", raw) for name, raw in self._ghost_poses.items())
        chunks.update(self._scan_chunks)
        chunks["cameraBodies"] = _raw(self.camera_body_poses, "<f4")
        chunks["targets"] = _raw(targets, "<f4")
        chunks.update((f"vectors/{name}", raw) for name, raw in self._marker_vectors.items())
        chunks.update((f"points/{name}", raw) for name, raw in self._marker_points.items())
        chunks.update((f"trajectory/{name}", raw) for name, raw in self._marker_trajectories.items())
        chunks.update((f"curves/{name}", raw) for name, raw in self._marker_curves.items())
        frame_id = self.frame_id + 1
        previous = self._frame
        versions = {
            key: previous.versions[key]
            if previous is not None and key in previous.chunks and (
                previous.chunks[key] is raw or previous.chunks[key] == raw
            )
            else frame_id
            for key, raw in chunks.items()
        }
        frame = _Frame(frame_id, {
            "id": frame_id,
            "epoch": self.frame_epoch,
            "time": self.time,
            "markerPoses": self._marker_poses,
            "markerBodies": self._marker_bodies,
        }, chunks, versions)
        with self._frame_condition:
            self._frame = frame
            self.frame_id = frame_id
            self._frame_condition.notify_all()
        if pace:
            now = monotonic()
            if self._deadline > now:
                sleep(self._deadline - now)
            else:
                self._deadline = now

    def keyframe(self) -> bytes:
        """Encode the latest frame with every chunk, as stored for timeline playback."""
        return self._frame.keyframe()

    def _publish_manifest(self):
        """Publish scene metadata and split geometry into content-addressed bundles.

        Small meshes share one bundle and large meshes get their own, so a run
        that changes the terrain still reuses cached robot geometry. Arrays are
        byte-shuffled before gzip, which compresses float data noticeably better.
        """
        indoor = None
        if self._surface is not None:
            points, uv, atlas = indoor_mesh(self._surface)
            height, width, _ = atlas.shape
            texture = _Asset(atlas.tobytes(), level=1)
            url = f"/textures/{width}x{height}-{texture.etag[1:-1]}.rgba"
            self._assets[url] = texture
            self.meshes["indoor"] = {
                "points": _raw(points, "<f4"),
                "indices": _raw(np.arange(points.size // 3), "<u4"),
                "uvs": _raw(uv, "<f4"),
                "texture": {"width": width, "height": height, "url": url, "hasAlpha": False},
                "edges": _raw(navigation_lines(self._navigation), "<f4"),
            }
            indoor = "indoor"
        large, small = [], []
        for name, mesh in self.meshes.items():
            size = sum(len(value) for value in mesh.values() if isinstance(value, bytes))
            (large if size >= LARGE_MESH_BYTES else small).append(name)
        meshes = {}
        for group in [small] * bool(small) + [[name] for name in large]:
            parts = []
            offset = 0
            for name in group:
                entry = {}
                for key, value in self.meshes[name].items():
                    if isinstance(value, bytes):
                        entry[key] = (offset, len(value))
                        parts.append(_shuffle(value))
                        offset += len(value)
                    else:
                        entry[key] = value
                meshes[name] = entry
            bundle = _Asset(b"".join(parts))
            url = f"/geometry/{bundle.etag.strip(chr(34))}.bin"
            self._assets.setdefault(url, bundle)
            for name in group:
                meshes[name]["bundle"] = url
        offsets = self._offsets
        manifest = _Asset(json.dumps(
            {
                "protocol": PROTOCOL,
                "scans": self._scans,
                "indoor": indoor,
                "office": asdict(self._office) if self._office else None,
                "meshes": meshes,
                "instances": self.instances,
                "clouds": self.clouds,
                "cameras": self.cameras,
                "ghosts": self._ghost_manifest(),
                "markers": [
                    {
                        **asdict(marker),
                        "offset": offsets[self._body_world[marker.body]].tolist()
                        if marker.body is not None and self._body_world[marker.body] >= 0
                        else [0, 0, 0],
                    }
                    for marker in self._markers.values()
                ],
                "timeline": self.timeline is not None,
                "selection": self._selection,
                "training": self.monitor is not None,
                "numWorlds": self.num_worlds,
                "targets": [
                    {
                        "world": world,
                        "name": name,
                        "offset": offsets[world].tolist(),
                    }
                    for world, name, _ in self.targets
                ],
            },
            separators=(",", ":"),
        ).encode())
        with self._frame_condition:
            self.manifest = manifest
            self._frame_condition.notify_all()
        # Compress off the simulation thread before the browser asks.
        Thread(
            target=lambda: [asset.compressed for asset in (manifest, *self._assets.values())],
            daemon=True,
        ).start()

    @property
    def speed(self):
        return self._speed

    @speed.setter
    def speed(self, value):
        with self._frame_condition:
            self._speed = value
            self._frame_condition.notify_all()

    def _playback_state(self):
        return {"paused": self.is_paused(), "speed": self._speed,
                "deterministic": self._deterministic, "settings": self._task_settings}

    def publish_settings(self, choices):
        with self._frame_condition:
            self._task_settings = {key: asdict(choice) for key, choice in choices.items()}
            self._frame_condition.notify_all()

    def set_selection(self, options, value):
        """Offer a dropdown whose choice asks the caller to restart the viewer on another option."""
        options = list(options)
        if not options or len(set(options)) != len(options) or value not in options:
            raise ValueError("Selection needs unique options and a selected option")
        with self._frame_condition:
            self._selection = {"options": options, "value": value}
            self._frame_condition.notify_all()

    def request_selection(self, body):
        value = body.get("value")
        with self._reset_lock:
            if self._selection is None or value not in self._selection["options"]:
                raise ValueError("Invalid selection")
            self._pending_selection = value

    def take_selection(self):
        """Return and clear the option the browser asked for, or None."""
        with self._reset_lock:
            value, self._pending_selection = self._pending_selection, None
            return value

    def request_settings(self, values):
        with self._reset_lock:
            if self._history_viewing:
                raise ValueError("Task settings require live playback")
            settings = self._task_settings
            if not settings or values.keys() != settings.keys() or any(
                values[key] not in choice["options"] for key, choice in settings.items()
            ):
                raise ValueError("Invalid task playback settings")
            self._pending_settings = values

    def take_settings(self):
        with self._reset_lock:
            values, self._pending_settings = self._pending_settings, None
            if values is not None:
                self._reset_all = False
                self._reset_worlds.clear()
            return values

    @property
    def deterministic(self):
        return self._deterministic

    @deterministic.setter
    def deterministic(self, value):
        if value is not None and type(value) is not bool:
            raise ValueError("Deterministic mode must be a boolean")
        with self._frame_condition:
            self._deterministic = value
            self._frame_condition.notify_all()

    def is_running(self):
        return self.running

    def is_paused(self):
        return self._paused.is_set()

    def set_paused(self, paused):
        with self._frame_condition:
            if paused:
                self._paused.set()
            else:
                self._paused.clear()
            self._frame_condition.notify_all()

    def _apply_view_request(self, payload):
        history = payload.get("history")
        if history is not True and history is not False:
            raise ValueError("View mode must set history to true or false")
        self.set_history_viewing(history)
        return {"history": self._history_viewing}

    def set_history_viewing(self, viewing):
        """Record whether the client is scrubbing timeline history."""
        with self._reset_lock:
            self._history_viewing = bool(viewing)
            if self._history_viewing:
                self._pending_settings = None
                self._reset_all = False
                self._reset_worlds.clear()

    def is_history_viewing(self):
        return self._history_viewing

    def _apply_reset_request(self, payload):
        scope = payload.get("scope")
        if scope == "all":
            self.request_reset()
            return {"reset": "all"}
        if scope != "selected":
            raise ValueError("Reset scope must be selected or all")
        world = payload.get("world")
        if not isinstance(world, int) or isinstance(world, bool) or not 0 <= world < self.num_worlds:
            raise ValueError("Reset selected requires a valid world index")
        self.request_reset((world,))
        return {"reset": "selected", "world": world}

    def request_reset(self, worlds=None):
        """Queue a reset of every world, or of the given world indices."""
        with self._reset_lock:
            if self._history_viewing:
                raise ValueError("Reset is only available in live playback")
            if worlds is None:
                self._reset_all = True
                self._reset_worlds.clear()
                return
            if self._reset_all:
                return
            for world in worlds:
                if not 0 <= world < self.num_worlds:
                    raise ValueError("Reset world index is out of range")
                self._reset_worlds.add(int(world))

    def take_reset_ids(self, device):
        """Return queued viewer reset indices, or ``None`` if none are pending."""
        with self._reset_lock:
            if self._history_viewing:
                self._reset_all = False
                self._reset_worlds.clear()
                return None
            if self._reset_all:
                self._reset_all = False
                self._reset_worlds.clear()
                return torch.arange(self.num_worlds, device=device)
            if not self._reset_worlds:
                return None
            ids = torch.tensor(sorted(self._reset_worlds), dtype=torch.long, device=device)
            self._reset_worlds.clear()
            return ids

    @override
    def close(self):
        self.running = False
        with self._frame_condition:
            self._frame_condition.notify_all()
        self._stop_stats.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        if self._stats_thread is not None:
            self._stats_thread.join()
        self.recordings.close()
