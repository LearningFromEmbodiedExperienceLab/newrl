"""Mirror a remote training run into a private, session-local checkpoint cache."""

import json
from pathlib import Path
import re
import shlex
import subprocess
from threading import Event, Thread

import torch

from newrl.utils.config import ConfigError


# Executed by the remote system Python. Paths travel as JSON over stdin.
_HELPER = r"""
import json, os, re, shutil, sys
from pathlib import Path

def reply(**fields):
    print(json.dumps(fields), flush=True)

def serve():
    args = json.loads(sys.stdin.readline())
    target = args["target"]
    if re.fullmatch(r"[\w-]+", target):
        root = Path(args["workspace"]).expanduser() / "outputs_train"
        matches = [p for p in root.glob("*/checkpoints/*")
                   if p.is_dir() and (p.name == target or p.name.endswith("-" + target))]
        if len(matches) != 1:
            raise ValueError(f"Found {len(matches)} runs named {target} under {root}. Supply a full directory.")
        directory = matches[0]
    else:
        directory = Path(target).expanduser()
    if not directory.is_dir():
        raise ValueError(f"Missing remote run directory {directory}")
    active = directory / ".preview-enabled"
    request = directory / ".preview-request"
    reply(run=directory.name)
    for line in sys.stdin:
        command = json.loads(line)
        if "get" in command:
            name = command["get"]
            if not re.fullmatch(r"(preview|checkpoint_\d+)\.pt", name):
                raise ValueError("Invalid checkpoint name")
            with (directory / name).open("rb") as source:
                stat = os.fstat(source.fileno())
                reply(size=stat.st_size, stamp=[stat.st_ino, stat.st_mtime_ns, stat.st_size])
                shutil.copyfileobj(source, sys.stdout.buffer)
                sys.stdout.buffer.flush()
            continue
        if command["request"] and active.exists():
            request.touch()
        full = max(((int(m[1]), p.name) for p in directory.glob("checkpoint_*.pt")
                    if (m := re.fullmatch(r"checkpoint_(\d+)\.pt", p.name))), default=(-1, None))
        try:
            stat = (directory / "preview.pt").stat()
            stamp = [stat.st_ino, stat.st_mtime_ns, stat.st_size]
        except FileNotFoundError:
            stamp = None
        reply(full=full, preview=stamp, enabled=active.exists(), pending=request.exists())

try:
    serve()
except (OSError, ValueError) as error:
    reply(error=str(error))
"""


def ssh_target(target):
    if Path(target).is_dir() or re.match(r"^[a-zA-Z]:[\\/]", target):
        return None
    host, sep, path = target.partition(":")
    if not sep or "/" in host:
        return None
    if not re.fullmatch(r"[\w.][\w.@-]*", host) or not path:
        raise ConfigError("Expected [user@]host:/path/to/run or host:run_id")
    return host, path


class RemoteRun:
    """One worker owns the SSH protocol and publishes complete snapshots."""

    def __init__(self, host, target, workspace, cache):
        self.host = host
        self.target = target
        self.workspace = workspace
        self.cache = cache
        self.stop = Event()
        self.wake = Event()
        self.request = Event()
        self.ready = Event()
        self.process = None
        self.stamp = None
        self.snapshot = None
        self.enabled = self.pending = False
        self.message = ""
        self.error = None
        self.thread = Thread(target=self._run, daemon=True)

    def close(self):
        self.stop.set()
        self.wake.set()
        process = self.process
        if process is not None and process.poll() is None:
            process.kill()
        self.thread.join()

    def _exchange(self, **command):
        proc = self.process
        proc.stdin.write(json.dumps(command).encode() + b"\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise ConnectionError(f"SSH connection to {self.host} closed")
        response = json.loads(line)
        if "error" in response:
            raise ConfigError(response["error"])
        return response

    def _download(self, name):
        self.message = f"Downloading {name}…"
        info = self._exchange(get=name)
        partial = self.cache / "download.tmp"
        remaining = info["size"]
        with partial.open("wb") as out:
            while remaining:
                data = self.process.stdout.read(min(remaining, 1024 * 1024))
                if not data:
                    raise ConnectionError("Incomplete checkpoint transfer")
                out.write(data)
                remaining -= len(data)
        snapshot = torch.load(partial, weights_only=True, map_location="cpu")
        if not all(key in snapshot for key in ("iteration", "config", "policy")):
            raise ConfigError("Invalid remote checkpoint")
        if self.snapshot is None or snapshot["iteration"] > self.snapshot["iteration"]:
            partial.replace(self.cache / "latest.pt")
            self.snapshot = {key: snapshot[key] for key in ("iteration", "config", "policy")}
        else:
            partial.unlink()
        return info["stamp"]

    def _sync(self):
        requested = self.request.is_set()
        state = self._exchange(request=requested)
        if requested:
            self.request.clear()
        self.enabled, self.pending = state["enabled"], state["pending"]
        if state["preview"] and state["preview"] != self.stamp:
            self.stamp = self._download("preview.pt")
        iteration, name = state["full"]
        if name and (self.snapshot is None or iteration > self.snapshot["iteration"]):
            self._download(name)
        if self.snapshot is None:
            if not self.enabled:
                raise ConfigError("No checkpoints or active trainer in remote directory")
            if not self.pending and not requested:
                self.request.set()
            self.message = "Waiting for first preview…"
        else:
            self.message = ""
            self.ready.set()

    def _run(self):
        command = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=10",
                   "-oServerAliveInterval=10", "-oServerAliveCountMax=3",
                   self.host, "python3 -u -c " + shlex.quote(_HELPER)]
        while not self.stop.is_set():
            try:
                with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
                    self.process = proc
                    try:
                        if self.stop.is_set():
                            return
                        self.run = self._exchange(target=self.target, workspace=self.workspace)["run"]
                        while not self.stop.is_set():
                            self.wake.clear()
                            self._sync()
                            self.wake.wait(2 if self.snapshot else 0.5)
                    finally:
                        proc.kill()
            except Exception as error:
                if self.stop.is_set():
                    return
                if self.snapshot is None:
                    self.error = error
                    self.ready.set()
                    return
                self.message = f"{error}. Retrying SSH…"
                self.enabled = False
                self.stop.wait(3)
