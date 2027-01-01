"""Join run files with live processes, GPUs, and checkpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
import os
import re
import subprocess
import time
from typing import Any

from newrl.monitor import catalog
from newrl.monitor.catalog import load_catalog
from newrl.monitor.series import latest_scalars
from newrl.monitor.store import RunStore, read_json

_RUN_ID = re.compile(r"([0-9a-f]{8})")
_STALL_SECONDS = 180
_SCAN_TTL_S = 2.0
_scan_cache: dict[str, Any] = {"at": 0.0, "trainers": {}, "gpus": {}}


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def live_trainers() -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    try:
        output = subprocess.check_output(["ps", "-eo", "pid,etimes,cmd"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return found
    for line in output.splitlines()[1:]:
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, elapsed, command = parts
        if "ETA:" not in command:
            continue
        match = _RUN_ID.search(command)
        if match is None:
            continue
        eta = command.rsplit("ETA:", 1)[-1].strip()
        found[match.group(1)] = {"pid": int(pid), "elapsed_s": int(elapsed), "eta": eta, "command": command}
    return found


def gpu_processes() -> dict[int, dict[str, Any]]:
    mapping: dict[int, dict[str, Any]] = {}
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
        )
        index_output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError, FileNotFoundError):
        return mapping
    uuid_to_index = {}
    for line in index_output.splitlines():
        index, uuid = [part.strip() for part in line.split(",", 1)]
        uuid_to_index[uuid] = int(index)
    for line in output.splitlines():
        pid, uuid, memory = [part.strip() for part in line.split(",")]
        mapping[int(pid)] = {"gpu": uuid_to_index.get(uuid), "memory_mib": float(memory)}
    return mapping


def latest_checkpoint(directory: Path) -> int | None:
    latest = None
    for path in directory.glob("checkpoint_*.pt"):
        match = re.fullmatch(r"checkpoint_(\d+)\.pt", path.name)
        if match and path.is_file() and path.stat().st_size:
            iteration = int(match.group(1))
            latest = iteration if latest is None else max(latest, iteration)
    return latest


def evaluations_for(directory: Path) -> list[dict[str, Any]]:
    task_dir = directory.parent.parent
    eval_root = task_dir / "evaluations" / directory.name
    if not eval_root.is_dir():
        return []
    reports = []
    for path in sorted(eval_root.glob("*/results.json")):
        payload = read_json(path)
        if payload is None:
            continue
        videos = []
        for video in payload.get("videos", []):
            video_path = Path(video["path"]) if isinstance(video, dict) and "path" in video else None
            if video_path is not None:
                videos.append({"name": video_path.name, "path": str(video_path), "kind": video.get("kind")})
        reports.append({
            "iteration": payload.get("iteration"),
            "actor": payload.get("actor"),
            "success_rate": payload.get("success_rate"),
            "return": payload.get("return"),
            "length": payload.get("length"),
            "directory": str(path.parent),
            "videos": videos,
        })
    return reports


def run_status(directory: Path, trainers: dict[str, dict[str, Any]], gpus: dict[int, dict[str, Any]]) -> dict[str, Any]:
    store = RunStore(directory)
    record = store.read_run() or {}
    heartbeat = store.read_heartbeat() or {}
    run_id = record.get("run_id") or directory.name.rpartition("-")[2]
    trainer = trainers.get(run_id)
    gpu = gpus.get(trainer["pid"]) if trainer else None
    last_event = _parse_time(heartbeat.get("updated_at") or record.get("finished_at") or record.get("started_at"))
    age = None if last_event is None else max(0, int((datetime.now(UTC) - last_event).total_seconds()))
    saved_status = record.get("status")
    if trainer and age is not None and age > _STALL_SECONDS:
        status = "stalled"
    elif trainer:
        status = "live"
    elif saved_status in {"finished", "crashed", "stopped"}:
        status = saved_status
    elif record:
        status = "stopped"
    else:
        status = "untracked"
    metrics = latest_scalars(store.read_metrics_tail(1_048_576))
    annotations = store.read_annotations()
    tags = list(annotations.get("tags") or [])
    campaign = annotations.get("campaign") or record.get("campaign") or record.get("group")
    evaluations = evaluations_for(directory)
    latest_eval = evaluations[-1] if evaluations else None
    config = record.get("config") if isinstance(record.get("config"), dict) else {}
    iterations = config.get("iterations")
    iteration = heartbeat.get("iteration") or metrics.get("iteration")
    progress = None
    if isinstance(iterations, (int, float)) and iterations > 0 and isinstance(iteration, (int, float)):
        progress = min(1.0, max(0.0, float(iteration) / float(iterations)))
    return {
        "run_id": run_id,
        "name": record.get("name") or directory.name,
        "directory": str(directory),
        "task": record.get("task"),
        "algo": record.get("algo"),
        "seed": record.get("seed"),
        "group": record.get("group"),
        "campaign": campaign,
        "tags": tags,
        "status": status,
        "pid": None if trainer is None else trainer["pid"],
        "eta": None if trainer is None else trainer["eta"],
        "gpu": None if gpu is None else gpu["gpu"],
        "gpu_memory_mib": None if gpu is None else gpu["memory_mib"],
        "iteration": iteration,
        "iterations": iterations if isinstance(iterations, (int, float)) else None,
        "progress": progress,
        "env_frames": heartbeat.get("env_frames") or metrics.get("env_frames"),
        "return": metrics.get("learning/return"),
        "success": metrics.get("metric_episode/success") or metrics.get("learning/success"),
        "eval_success": None if latest_eval is None else latest_eval.get("success_rate"),
        "age_s": age,
        "checkpoint": latest_checkpoint(directory),
        "preview_enabled": (directory / ".preview-enabled").exists(),
        "tracked": bool(record),
        "parent_run": record.get("parent_run"),
        "started_at": record.get("started_at"),
        "code": record.get("code"),
    }


def list_run_index() -> list[dict[str, Any]]:
    runs = []
    for directory in catalog.iter_run_directories():
        record = RunStore(directory).read_run() or {}
        runs.append({
            "run_id": record.get("run_id") or directory.name.rpartition("-")[2],
            "started_at": record.get("started_at"),
            "directory": str(directory),
        })
    runs.sort(key=lambda item: item.get("started_at") or item["directory"], reverse=True)
    return runs


def process_scans() -> tuple[dict[str, dict[str, Any]], dict[int, dict[str, Any]]]:
    now = time.monotonic()
    if now - float(_scan_cache["at"]) > _SCAN_TTL_S:
        _scan_cache["trainers"] = live_trainers()
        _scan_cache["gpus"] = gpu_processes()
        _scan_cache["at"] = now
    return _scan_cache["trainers"], _scan_cache["gpus"]


def list_runs() -> list[dict[str, Any]]:
    trainers, gpus = process_scans()
    runs = [run_status(directory, trainers, gpus) for directory in catalog.iter_run_directories()]
    runs.sort(key=lambda item: item.get("started_at") or item["directory"], reverse=True)
    return runs


def run_status_for(directory: Path) -> dict[str, Any]:
    trainers, gpus = process_scans()
    return run_status(directory, trainers, gpus)


def run_detail(directory: Path) -> dict[str, Any]:
    trainers, gpus = process_scans()
    summary = run_status(directory, trainers, gpus)
    store = RunStore(directory)
    record = store.read_run() or {}
    catalog = load_catalog()
    campaign_id = summary.get("campaign")
    summary.update({
        "config": record.get("config"),
        "notes": store.read_notes(),
        "evaluations": evaluations_for(directory),
        "metrics": latest_scalars(store.read_metrics_tail(1_048_576)),
        "campaign_record": catalog["campaigns"].get(campaign_id) if campaign_id else None,
        "hostname": os.uname().nodename,
    })
    return summary
