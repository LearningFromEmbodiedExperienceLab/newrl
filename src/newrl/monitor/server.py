"""Localhost dashboard and JSON API for the NewRL monitor."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
from threading import Thread
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from newrl.monitor.attach import AttachManager
from newrl.monitor import catalog
from newrl.monitor.catalog import (
    add_campaign_note,
    load_catalog,
    save_view,
    upsert_campaign,
)
from newrl.monitor.health import list_run_index, list_runs, run_detail, run_status_for
from newrl.monitor.proxy import proxy_http, proxy_websocket, session_backend, split_watch_path, watch_prefix
from newrl.monitor.series import extract_series, metric_names
from newrl.monitor.storage import delete_run, storage_summary
from newrl.monitor.store import RunStore, json_safe

_STATIC = Path(__file__).with_name("static")
_ATTACH = AttachManager()


class MonitorServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.host = host
        self.port = port
        self.httpd = ThreadingHTTPServer((host, port), _Handler)
        self.port = self.httpd.server_address[1]

    def serve_forever(self) -> None:
        print(f"NewRL monitor running at: http://{self.host}:{self.port}", flush=True)
        thread = Thread(target=self.httpd.serve_forever, daemon=True)
        thread.start()

        def stop(signum: int, frame: object) -> None:
            self.httpd.shutdown()

        previous_term = signal.signal(signal.SIGTERM, stop)
        previous_int = signal.signal(signal.SIGINT, stop)
        try:
            thread.join()
        finally:
            signal.signal(signal.SIGTERM, previous_term)
            signal.signal(signal.SIGINT, previous_int)
            _ATTACH.stop()
            self.httpd.server_close()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def _loopback_host(self) -> bool:
        host = self.headers.get("Host", "")
        hostname = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        return hostname in ("127.0.0.1", "localhost", "[::1]")

    def _same_origin(self) -> bool:
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return self._loopback_host() and (origin is None or origin == f"http://{host}")

    def do_GET(self) -> None:
        if not self._loopback_host():
            self._error(403, "Forbidden")
            return
        parsed = urlsplit(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query)
        try:
            if path.startswith("/watch/"):
                self._watch(path, parsed.query)
            elif path in {"/", "/index.html"}:
                self._file(_STATIC / "index.html", "text/html; charset=utf-8")
            elif path.startswith("/static/"):
                self._static(path.removeprefix("/static/"))
            elif path == "/api/runs":
                self._json({"runs": list_runs()})
            elif path == "/api/run-index":
                self._json({"runs": list_run_index()})
            elif path == "/api/storage":
                refresh = query.get("refresh", ["0"])[0] in {"1", "true"}
                self._json(storage_summary(refresh=refresh))
            elif path.startswith("/api/runs/") and path.endswith("/metrics"):
                run_id = path.split("/")[3]
                self._metrics(run_id, query)
            elif path.startswith("/api/runs/") and path.endswith("/status"):
                run_id = path.split("/")[3]
                self._json(run_status_for(_require_run(run_id)))
            elif path.startswith("/api/runs/"):
                run_id = path.split("/")[3]
                directory = _require_run(run_id)
                self._json(run_detail(directory))
            elif path == "/api/campaigns":
                self._json(load_catalog()["campaigns"])
            elif path == "/api/views":
                self._json(load_catalog()["views"])
            elif path.startswith("/api/views/"):
                view_id = path.split("/")[3]
                view = load_catalog()["views"].get(view_id)
                if view is None:
                    raise FileNotFoundError(view_id)
                self._json(view)
            elif path == "/api/watch":
                self._json({"session": _ATTACH.current()})
            elif path.startswith("/media/"):
                self._media(path.removeprefix("/media/"))
            else:
                self._error(404, "Not found")
        except FileNotFoundError:
            self._error(404, "Not found")
        except Exception as error:
            self._error(500, str(error))

    def do_POST(self) -> None:
        if not self._same_origin() or self.headers.get("Origin") is None:
            self._error(403, "Forbidden")
            return
        parsed = urlsplit(self.path)
        path = unquote(parsed.path)
        try:
            if path.startswith("/watch/"):
                self._watch(path, parsed.query)
                return
            body = self._body()
            if path.startswith("/api/runs/") and path.endswith("/tags"):
                store = RunStore(_require_run(path.split("/")[3]))
                tags = body.get("tags", [])
                if not isinstance(tags, list):
                    raise ValueError("tags must be a list")
                self._json({"tags": store.set_tags([str(tag) for tag in tags])})
            elif path.startswith("/api/runs/") and path.endswith("/notes"):
                store = RunStore(_require_run(path.split("/")[3]))
                text = str(body.get("text", "")).strip()
                if not text:
                    raise ValueError("note text is required")
                self._json(store.add_note(text, author=str(body.get("author", "user"))))
            elif path.startswith("/api/runs/") and path.endswith("/campaign"):
                store = RunStore(_require_run(path.split("/")[3]))
                campaign = str(body.get("campaign", "")).strip()
                store.set_campaign(campaign or None)
                if campaign:
                    upsert_campaign(campaign, title=body.get("title") or campaign)
                self._json(store.read_annotations())
            elif path.startswith("/api/runs/") and path.endswith("/watch"):
                run_id = path.split("/")[3]
                directory = _require_run(run_id)
                gpu = body.get("gpu")
                self._json(_ATTACH.start(run_id, directory, gpu=None if gpu is None else str(gpu)))
            elif path == "/api/watch/stop":
                _ATTACH.stop()
                self._json({"stopped": True})
            elif path == "/api/campaigns":
                campaign_id = str(body.get("id", "")).strip()
                if not campaign_id:
                    raise ValueError("campaign id is required")
                self._json(upsert_campaign(campaign_id, **{k: v for k, v in body.items() if k != "id"}))
            elif path.startswith("/api/campaigns/") and path.endswith("/notes"):
                campaign_id = path.split("/")[3]
                text = str(body.get("text", "")).strip()
                if not text:
                    raise ValueError("note text is required")
                self._json(add_campaign_note(campaign_id, text, author=str(body.get("author", "agent"))))
            elif path == "/api/views":
                self._json(save_view(body))
            else:
                self._error(404, "Not found")
        except FileNotFoundError:
            self._error(404, "Not found")
        except ValueError as error:
            self._error(400, str(error))
        except Exception as error:
            self._error(500, str(error))

    def do_DELETE(self) -> None:
        if not self._same_origin() or self.headers.get("Origin") is None:
            self._error(403, "Forbidden")
            return
        path = unquote(urlsplit(self.path).path)
        try:
            if path == "/api/watch":
                _ATTACH.stop()
                self._json({"stopped": True})
            elif path.startswith("/api/runs/"):
                run_id = path.split("/")[3]
                session = _ATTACH.current()
                if session is not None and session.get("run_id") == run_id:
                    raise ValueError("Stop Watch before deleting this run")
                self._json(delete_run(_require_run(run_id)))
            else:
                self._error(404, "Not found")
        except FileNotFoundError:
            self._error(404, "Not found")
        except ValueError as error:
            self._error(400, str(error))
        except Exception as error:
            self._error(500, str(error))

    def _watch(self, path: str, query: str) -> None:
        split = split_watch_path(path)
        if split is None:
            self._error(404, "Not found")
            return
        run_id, backend_path = split
        if path == f"/watch/{run_id}":
            self.send_response(302)
            self.send_header("Location", f"/watch/{run_id}/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        backend = session_backend(_ATTACH.current(), run_id)
        if backend is None:
            payload = b"No viewer is running for this run. Start Watch from the dashboard."
            self.send_response(404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if (
            backend_path == "/stream"
            and self.headers.get("Upgrade", "").lower() == "websocket"
        ):
            proxy_websocket(self, backend, backend_path, query)
            return
        proxy_http(self, backend, backend_path, query, prefix=watch_prefix(run_id))

    def _metrics(self, run_id: str, query: dict[str, list[str]]) -> None:
        store = RunStore(_require_run(run_id))
        rows = store.read_metrics()
        keys = query.get("keys", [None])[0]
        selected = None if not keys else [item for item in keys.split(",") if item]
        max_points = int(query.get("max_points", ["1500"])[0])
        self._json({
            "run_id": run_id,
            "names": metric_names(rows),
            "series": extract_series(rows, selected, max_points=max_points),
            "points": len(rows),
        })

    def _media(self, relative: str) -> None:
        path = Path(relative)
        if not path.is_file() or path.suffix.lower() not in {".mp4", ".webm", ".json"}:
            raise FileNotFoundError(relative)
        resolved = path.resolve()
        allowed = False
        from newrl.monitor.catalog import output_roots
        for root in output_roots():
            try:
                resolved.relative_to(root.resolve())
                allowed = True
                break
            except ValueError:
                continue
        if not allowed:
            raise FileNotFoundError(relative)
        content_type = "video/mp4" if path.suffix.lower() == ".mp4" else (
            "video/webm" if path.suffix.lower() == ".webm" else "application/json"
        )
        self._file(resolved, content_type, ranged=path.suffix.lower() in {".mp4", ".webm"})

    def _static(self, name: str) -> None:
        path = (_STATIC / name).resolve()
        if _STATIC.resolve() not in path.parents and path != _STATIC.resolve():
            raise FileNotFoundError(name)
        types = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
        self._file(path, types.get(path.suffix, "application/octet-stream"))

    def _file(self, path: Path, content_type: str, *, ranged: bool = False) -> None:
        payload = path.read_bytes()
        start, end = 0, len(payload) - 1
        status = 200
        header = self.headers.get("Range") if ranged else None
        if header and header.startswith("bytes=") and len(payload):
            left, _, right = header.removeprefix("bytes=").partition("-")
            start = int(left) if left else 0
            end = int(right) if right else len(payload) - 1
            start = max(0, min(start, len(payload) - 1))
            end = max(start, min(end, len(payload) - 1))
            payload = payload[start:end + 1]
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        if ranged:
            self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{path.stat().st_size}")
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, payload: Any) -> None:
        data = json.dumps(json_safe(payload), allow_nan=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _error(self, status: int, message: str) -> None:
        data = json.dumps({"error": message}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        if length > 1_000_000:
            raise ValueError("request body is too large")
        payload = json.loads(self.rfile.read(length))
        if not isinstance(payload, dict):
            raise ValueError("JSON object required")
        return payload


def _require_run(run_id: str) -> Path:
    directory = catalog.find_run_directory(run_id)
    if directory is None:
        raise FileNotFoundError(run_id)
    return directory
