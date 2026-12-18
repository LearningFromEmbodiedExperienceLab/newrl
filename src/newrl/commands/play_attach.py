"""Follow local or SSH training checkpoints from an independent playback process."""

from dataclasses import dataclass
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic, sleep

import torch

from newrl.commands.play import PlayConfig, run_playback
from newrl.commands.ssh_attach import RemoteRun, ssh_target
from newrl.commands.train import TRAIN_OUTPUT_DIR
from newrl.projects import load_projects
from newrl.utils.config import ConfigError, main as config_main


@dataclass
class AttachConfig(PlayConfig):
    auto_refresh: bool = True
    remote_workspace: str = "~/workspace/newrl"


def run_directory(target: str) -> Path:
    path = Path(target).expanduser()
    if path.is_dir():
        return path
    if re.fullmatch(r"[\w-]+", target):
        matches = [p for p in TRAIN_OUTPUT_DIR.glob(f"*/checkpoints/{target}") if p.is_dir()]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ConfigError("Ambiguous run ID. Supply the checkpoint directory.")
    raise ConfigError(f"No checkpoint directory or local run ID found for {target!r}")


class TrainingMonitor:
    """Browser threads queue controls. Only the playback loop loads weights."""

    def __init__(self, directory: Path, auto: bool, remote: RemoteRun | None = None):
        self.remote = remote
        self.directory = directory
        self.active = directory / ".preview-enabled"
        self.request = directory / ".preview-request"
        self.lock = Lock()
        self.auto = auto
        self.manual = False
        self.next_check = 0.0
        self.loaded = self.latest = -1
        self.refreshed = monotonic()
        self.preview_stamp = None
        self.preview_iteration = -1

    def status(self):
        with self.lock:
            if self.remote:
                source = self.remote
                return dict(run=f"{source.host}:{source.run}", loaded=self.loaded,
                            latest=source.snapshot["iteration"], age=int(monotonic() - self.refreshed),
                            auto=self.auto, enabled=source.enabled, message=source.message,
                            pending=source.pending or source.request.is_set())
            return dict(run=self.directory.name, loaded=self.loaded, latest=self.latest,
                        age=int(monotonic() - self.refreshed), auto=self.auto,
                        enabled=self.active.exists(), pending=self.request.exists())

    def control(self, action, body):
        with self.lock:
            if action == "auto" and isinstance(body.get("enabled"), bool):
                self.auto = body["enabled"]
            elif action == "load":
                self.manual = True
            elif action == "request":
                if self.remote:
                    if not self.remote.enabled:
                        raise ValueError("Remote trainer is unavailable")
                    self.remote.request.set()
                    self.remote.wake.set()
                    return
                if not self.active.exists():
                    raise ValueError("Trainer is unavailable for preview requests")
                self.request.touch()
            else:
                raise ValueError("Invalid training monitor command")
            self.next_check = 0.0

    def _latest(self, load: bool):
        if self.remote:
            snapshot = self.remote.snapshot
            return snapshot if load and snapshot["iteration"] > self.loaded else None
        # Full checkpoints are immutable. Only preview.pt can change in place.
        iteration, path = -1, None
        for candidate in self.directory.glob("checkpoint_*.pt"):
            match = re.fullmatch(r"checkpoint_(\d+)\.pt", candidate.name)
            if match and int(match[1]) > iteration:
                iteration, path = int(match[1]), candidate
        preview = self.directory / "preview.pt"
        snapshot = None
        if preview.is_file():
            stat = preview.stat()
            stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            if stamp != self.preview_stamp:
                snapshot = torch.load(preview, map_location="cpu", weights_only=True)
                self.preview_iteration = snapshot["iteration"]
                self.preview_stamp = stamp
            if self.preview_iteration >= iteration:
                iteration, path = self.preview_iteration, preview
        with self.lock:
            self.latest = iteration
        if not load or iteration <= self.loaded:
            return None
        if path != preview or snapshot is None:
            snapshot = torch.load(path, map_location="cpu", weights_only=True)
        return snapshot

    def initial(self):
        if self.remote:
            print(f"Connecting to {self.remote.host}…", flush=True)
            if not self.remote.ready.wait(300):
                raise ConfigError("Timed out waiting for the first remote checkpoint")
            if self.remote.error:
                raise ConfigError(str(self.remote.error)) from self.remote.error
            self.directory = Path(self.remote.run)
        snapshot = self._latest(True)
        if snapshot is None:
            if not self.active.exists():
                raise ConfigError(f"No checkpoints or active trainer in {self.directory}")
            print("Requesting first preview from trainer…", flush=True)
            self.request.touch()
            deadline = monotonic() + 300
            while snapshot is None:
                if monotonic() >= deadline:
                    raise ConfigError("No preview after five minutes. Check that the trainer is still running.")
                sleep(0.5)
                snapshot = self._latest(True)
                if snapshot is None and not self.active.exists():
                    raise ConfigError("Trainer stopped before publishing a checkpoint")
        self.config = snapshot["config"]
        self._mark_loaded(snapshot["iteration"])
        return snapshot

    def _mark_loaded(self, iteration):
        with self.lock:
            self.loaded = self.latest = iteration
            self.refreshed = monotonic()
        print(f"Attached to {self.directory.name} at iteration {iteration}", flush=True)

    def refresh(self, policy):
        now = monotonic()
        with self.lock:
            if now < self.next_check:
                return False
            self.next_check = now + 2.0
            load = self.auto or self.manual
            self.manual = False
        snapshot = self._latest(load)
        if snapshot is None:
            return False
        if any(snapshot["config"][key] != self.config[key] for key in ("task", "algo")):
            raise ValueError("Attached run changed task or algorithm. Restart play-attach.")
        policy.load_state_dict(snapshot["policy"])
        policy.eval()
        self._mark_loaded(snapshot["iteration"])
        return True


def main(argv: list[str]) -> None:
    load_projects()
    if any(arg.split(".", 1)[0].split("=", 1)[0] in {"checkpoint", "algo", "task"} for arg in argv[1:]):
        raise ConfigError("play-attach uses the run's task and algorithm. Use num_envs to change world count.")
    target = ssh_target(argv[0])

    @config_main(AttachConfig)
    def attach(cfg):
        if target is None:
            run_playback(cfg, TrainingMonitor(run_directory(argv[0]), cfg.auto_refresh))
            return
        with TemporaryDirectory(prefix="newrl-attach-") as cache:
            remote = RemoteRun(*target, cfg.remote_workspace, Path(cache))
            remote.thread.start()
            try:
                run_playback(cfg, TrainingMonitor(Path(cache), cfg.auto_refresh, remote))
            finally:
                remote.close()

    attach(argv[1:])
