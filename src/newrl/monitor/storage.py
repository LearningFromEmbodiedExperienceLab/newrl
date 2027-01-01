"""Disk usage and deletion for monitored training runs."""

from __future__ import annotations

from pathlib import Path
import os
import shutil
from threading import Lock
from time import monotonic
from typing import Any

from newrl.monitor import catalog
from newrl.monitor.health import live_trainers, run_status
from newrl.monitor.store import read_json

_CACHE_SECONDS = 60
_lock = Lock()
_cache: dict[str, Any] = {"at": 0.0, "payload": None}


def directory_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                continue
    return total


def run_storage_paths(directory: Path) -> list[Path]:
    paths = [directory]
    evaluations = directory.parent.parent / "evaluations" / directory.name
    if evaluations.is_dir():
        paths.append(evaluations)
    return paths


def run_bytes(directory: Path) -> int:
    return sum(directory_bytes(path) for path in run_storage_paths(directory))


def storage_summary(*, refresh: bool = False) -> dict[str, Any]:
    with _lock:
        if (
            not refresh
            and _cache["payload"] is not None
            and monotonic() - float(_cache["at"]) < _CACHE_SECONDS
        ):
            return _cache["payload"]
    runs = []
    total = 0
    for directory in catalog.iter_run_directories():
        size = run_bytes(directory)
        total += size
        run_id = directory.name.rpartition("-")[2]
        record_id = None
        run_json = directory / "run.json"
        if run_json.is_file():
            record = read_json(run_json) or {}
            record_id = record.get("run_id")
        runs.append({
            "run_id": record_id or run_id,
            "directory": str(directory),
            "bytes": size,
        })
    usage = shutil.disk_usage(catalog.output_roots()[0] if catalog.output_roots() else Path("/"))
    payload = {
        "filesystem": {
            "path": str(catalog.output_roots()[0] if catalog.output_roots() else Path("/")),
            "total_bytes": usage.total,
            "used_bytes": usage.used,
            "free_bytes": usage.free,
        },
        "runs_bytes": total,
        "runs": runs,
    }
    with _lock:
        _cache["at"] = monotonic()
        _cache["payload"] = payload
    return payload


def invalidate_storage_cache() -> None:
    with _lock:
        _cache["at"] = 0.0
        _cache["payload"] = None


def delete_run(directory: Path) -> dict[str, Any]:
    _assert_run_directory(directory)
    status = run_status(directory, live_trainers(), {})
    if status["status"] in {"live", "stalled"}:
        raise ValueError(f"Run {status['run_id']} is {status['status']}; stop training before deleting it")
    freed = run_bytes(directory)
    for path in run_storage_paths(directory):
        if path.is_dir():
            shutil.rmtree(path)
    invalidate_storage_cache()
    return {
        "run_id": status["run_id"],
        "directory": str(directory),
        "deleted": True,
        "freed_bytes": freed,
    }


def _assert_run_directory(directory: Path) -> None:
    resolved = directory.resolve()
    if resolved.parent.name != "checkpoints" or not resolved.is_dir():
        raise ValueError(f"Not a run directory: {directory}")
    for root in catalog.output_roots():
        try:
            resolved.relative_to(root.resolve())
            return
        except ValueError:
            continue
    raise ValueError(f"Run directory is outside the monitor roots: {directory}")
