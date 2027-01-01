"""Start and stop play-attach viewers for the dashboard."""

from __future__ import annotations

from pathlib import Path
import os
import re
import select
import signal
import subprocess
import sys
from threading import Lock
from time import monotonic
from typing import Any

from newrl.monitor.health import gpu_processes
from newrl.monitor.store import RunStore

_URL = re.compile(r"http://127\.0\.0\.1:(\d+)")


class AttachSession:
    def __init__(self, run_id: str, directory: Path, process: subprocess.Popen[str], url: str) -> None:
        self.run_id = run_id
        self.directory = directory
        self.process = process
        self.url = url
        self.started = monotonic()

    def status(self) -> dict[str, Any]:
        running = self.process.poll() is None
        return {
            "run_id": self.run_id,
            "url": f"/watch/{self.run_id}/",
            "backend_url": self.url,
            "pid": self.process.pid,
            "running": running,
            "directory": str(self.directory),
        }


class AttachManager:
    def __init__(self) -> None:
        self._lock = Lock()
        self._session: AttachSession | None = None
        self._starting: subprocess.Popen[str] | None = None

    def current(self) -> dict[str, Any] | None:
        with self._lock:
            if self._session is None:
                return None
            if self._session.process.poll() is not None:
                self._session = None
                return None
            return self._session.status()

    def start(self, run_id: str, directory: Path, *, gpu: str | None = None) -> dict[str, Any]:
        with self._lock:
            self._stop_locked()
            env = os.environ.copy()
            chosen = gpu if gpu is not None else _free_gpu()
            if chosen is not None:
                env["CUDA_VISIBLE_DEVICES"] = chosen
            command = [sys.executable, "-m", "newrl.cli", "play-attach"]
            project = _project_name(directory)
            if project:
                command.extend(["--project", project])
            command.extend([str(directory), "viewer.port=0", "status=false"])
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            self._starting = process
        try:
            url = _wait_for_url(process)
        except Exception:
            _kill(process)
            with self._lock:
                if self._starting is process:
                    self._starting = None
            raise
        with self._lock:
            if self._starting is not process:
                _kill(process)
                raise RuntimeError("play-attach was stopped before the viewer started")
            self._starting = None
            self._session = AttachSession(run_id, directory, process, url)
            return self._session.status()

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        starting = self._starting
        self._starting = None
        if starting is not None:
            _kill(starting)
        session = self._session
        self._session = None
        if session is None:
            return
        _kill(session.process)


def _project_name(directory: Path) -> str | None:
    record = RunStore(directory).read_run() or {}
    task = str(record.get("task") or "")
    if ":" in task:
        return task.split(":", 1)[0]
    parts = directory.parts
    if "newrl-projects" in parts:
        index = parts.index("newrl-projects")
        if index + 1 < len(parts):
            return parts[index + 1]
    return None


def _free_gpu() -> str | None:
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError, FileNotFoundError):
        return None
    busy = {info["gpu"] for info in gpu_processes().values() if info.get("gpu") is not None}
    candidates = []
    for line in output.splitlines():
        index, used = [part.strip() for part in line.split(",")]
        candidates.append((int(index), float(used)))
    free = [item for item in candidates if item[0] not in busy]
    pool = free or candidates
    if not pool:
        return None
    return str(min(pool, key=lambda item: item[1])[0])


def _kill(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    process.send_signal(signal.SIGTERM)
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=4)


def _wait_for_url(process: subprocess.Popen[str], timeout: float = 120) -> str:
    deadline = monotonic() + timeout
    assert process.stdout is not None
    lines: list[str] = []
    fd = process.stdout.fileno()
    while monotonic() < deadline:
        if process.poll() is not None:
            rest = process.stdout.read() or ""
            raise RuntimeError("play-attach exited before the viewer started:\n" + "".join(lines) + rest)
        ready, _, _ = select.select([fd], [], [], 0.2)
        if not ready:
            continue
        line = process.stdout.readline()
        if not line:
            continue
        lines.append(line)
        match = _URL.search(line)
        if match:
            return f"http://127.0.0.1:{match.group(1)}"
    raise TimeoutError("play-attach did not print a viewer URL")
