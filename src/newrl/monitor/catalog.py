"""Campaigns, saved views, and run lookup for the monitor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from filelock import FileLock

from newrl.monitor.store import MONITOR_DIR, RunStore, atomic_write, read_json, utc_now
from newrl.utils.checkpoints import TRAIN_OUTPUT_DIR


def catalog_path() -> Path:
    return MONITOR_DIR / "catalog.json"


def _lock() -> FileLock:
    MONITOR_DIR.mkdir(parents=True, exist_ok=True)
    return FileLock(str(MONITOR_DIR / "catalog.lock"))


def load_catalog() -> dict[str, Any]:
    payload = read_json(catalog_path()) or {}
    payload.setdefault("campaigns", {})
    payload.setdefault("views", {})
    return payload


def save_catalog(payload: dict[str, Any]) -> None:
    MONITOR_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write(catalog_path(), json.dumps(payload, indent=2) + "\n")


def upsert_campaign(campaign_id: str, **fields: Any) -> dict[str, Any]:
    with _lock():
        catalog = load_catalog()
        current = catalog["campaigns"].get(campaign_id, {"id": campaign_id, "created_at": utc_now(), "notes": []})
        current.update(fields)
        current["id"] = campaign_id
        current["updated_at"] = utc_now()
        catalog["campaigns"][campaign_id] = current
        save_catalog(catalog)
        return current


def add_campaign_note(campaign_id: str, text: str, *, author: str = "user") -> dict[str, Any]:
    with _lock():
        catalog = load_catalog()
        campaign = catalog["campaigns"].setdefault(
            campaign_id, {"id": campaign_id, "created_at": utc_now(), "notes": [], "title": campaign_id},
        )
        note = {"time": utc_now(), "author": author, "text": text}
        campaign.setdefault("notes", []).append(note)
        campaign["updated_at"] = utc_now()
        save_catalog(catalog)
        return note


def save_view(view: dict[str, Any]) -> dict[str, Any]:
    with _lock():
        catalog = load_catalog()
        view_id = view.get("id") or uuid4().hex[:10]
        record = {**view, "id": view_id, "updated_at": utc_now()}
        record.setdefault("created_at", utc_now())
        catalog["views"][view_id] = record
        save_catalog(catalog)
        return record


def output_roots() -> list[Path]:
    roots = [TRAIN_OUTPUT_DIR]
    projects = TRAIN_OUTPUT_DIR.parents[1] / "newrl-projects"
    if projects.is_dir():
        roots.extend(sorted(path / "outputs_train" for path in projects.iterdir() if (path / "outputs_train").is_dir()))
    return [root for root in roots if root.is_dir()]


def iter_run_directories() -> list[Path]:
    found = []
    for root in output_roots():
        found.extend(path for path in root.glob("*/checkpoints/*") if path.is_dir())
    return found


def find_run_directory(run_id: str) -> Path | None:
    matches = [
        path for path in iter_run_directories()
        if path.name == run_id or path.name.endswith(f"-{run_id}")
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def run_store(run_id: str) -> RunStore | None:
    directory = find_run_directory(run_id)
    return None if directory is None else RunStore(directory)
