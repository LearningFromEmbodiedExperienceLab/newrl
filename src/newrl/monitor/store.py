"""Append-only run files written by the trainer and read by the dashboard."""

from __future__ import annotations

from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from filelock import FileLock

from newrl.utils.checkpoints import TRAIN_OUTPUT_DIR

MONITOR_DIR = TRAIN_OUTPUT_DIR / "monitor"
RUN_FILE = "run.json"
METRICS_FILE = "metrics.jsonl"
HEARTBEAT_FILE = "heartbeat.json"
ANNOTATIONS_FILE = "annotations.json"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def json_safe(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def atomic_write(path: Path, payload: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = payload.encode() if isinstance(payload, str) else payload
    fd, temporary = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


class RunStore:
    """One training run directory. The trainer owns run.json and metrics."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    @property
    def run_path(self) -> Path:
        return self.directory / RUN_FILE

    @property
    def metrics_path(self) -> Path:
        return self.directory / METRICS_FILE

    @property
    def heartbeat_path(self) -> Path:
        return self.directory / HEARTBEAT_FILE

    @property
    def annotations_path(self) -> Path:
        return self.directory / ANNOTATIONS_FILE

    def _lock(self) -> FileLock:
        self.directory.mkdir(parents=True, exist_ok=True)
        return FileLock(str(self.directory / ".monitor.lock"))

    def create(self, record: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        record = {
            **record,
            "status": record.get("status", "running"),
            "started_at": record.get("started_at", utc_now()),
        }
        atomic_write(self.run_path, json.dumps(json_safe(record), indent=2) + "\n")
        if not self.annotations_path.exists():
            atomic_write(
                self.annotations_path,
                json.dumps({
                    "tags": list(record.get("tags") or []),
                    "campaign": record.get("campaign"),
                    "notes": [],
                }, indent=2) + "\n",
            )

    def update_run(self, **fields: Any) -> dict[str, Any]:
        record = read_json(self.run_path) or {}
        record.update(fields)
        atomic_write(self.run_path, json.dumps(json_safe(record), indent=2) + "\n")
        return record

    def append_metrics(self, row: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        line = json.dumps(json_safe(row), separators=(",", ":")) + "\n"
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()

    def write_heartbeat(self, payload: dict[str, Any]) -> None:
        atomic_write(
            self.heartbeat_path,
            json.dumps(json_safe({**payload, "updated_at": utc_now()})) + "\n",
        )

    def finish(self, status: str = "finished") -> None:
        self.update_run(status=status, finished_at=utc_now())
        heartbeat = read_json(self.heartbeat_path) or {}
        heartbeat["status"] = status
        self.write_heartbeat(heartbeat)

    def read_run(self) -> dict[str, Any] | None:
        return read_json(self.run_path)

    def read_heartbeat(self) -> dict[str, Any] | None:
        return read_json(self.heartbeat_path)

    def read_annotations(self) -> dict[str, Any]:
        payload = read_json(self.annotations_path) or {}
        record = self.read_run() or {}
        return {
            "tags": list(payload.get("tags") or record.get("tags") or []),
            "campaign": payload.get("campaign", record.get("campaign")),
            "notes": payload.get("notes") if isinstance(payload.get("notes"), list) else [],
        }

    def read_notes(self) -> list[dict[str, Any]]:
        return list(self.read_annotations()["notes"])

    def _write_annotations(self, payload: dict[str, Any]) -> dict[str, Any]:
        atomic_write(self.annotations_path, json.dumps(payload, indent=2) + "\n")
        return payload

    def add_note(self, text: str, *, author: str = "user") -> dict[str, Any]:
        note = {"time": utc_now(), "author": author, "text": text}
        with self._lock():
            payload = self.read_annotations()
            payload["notes"].append(note)
            self._write_annotations(payload)
        return note

    def set_tags(self, tags: list[str]) -> list[str]:
        cleaned = sorted({tag.strip() for tag in tags if tag.strip()})
        with self._lock():
            payload = self.read_annotations()
            payload["tags"] = cleaned
            self._write_annotations(payload)
        return cleaned

    def set_campaign(self, campaign: str | None) -> str | None:
        with self._lock():
            payload = self.read_annotations()
            payload["campaign"] = campaign
            self._write_annotations(payload)
        return campaign

    def read_metrics(self) -> list[dict[str, Any]]:
        return self._parse_metrics(self.metrics_path.read_text() if self.metrics_path.is_file() else "")

    def read_metrics_tail(self, max_bytes: int = 65536) -> list[dict[str, Any]]:
        if not self.metrics_path.is_file():
            return []
        size = self.metrics_path.stat().st_size
        with self.metrics_path.open("rb") as handle:
            handle.seek(max(0, size - max_bytes))
            data = handle.read().decode("utf-8", errors="replace")
        if size > max_bytes:
            data = data.split("\n", 1)[-1]
        return self._parse_metrics(data)

    def _parse_metrics(self, text: str) -> list[dict[str, Any]]:
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
        return rows
