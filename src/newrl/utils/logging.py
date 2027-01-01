"""Optional Trackio logging and local monitor files for a training run."""

import os
from dataclasses import dataclass
from pathlib import Path
import warnings

from newrl.monitor.store import RunStore, utc_now
from newrl.utils.config import config_for_logging


_TASK_SECTIONS = ("reward_episode", "reward_active", "metric_episode", "metric_active",
                  "episode_native", "episode_prior", "endings")


_PERFORMANCE_METRICS = {
    "performance/rollout_time": ("performance/rollout_ms", 1000),
    "performance/training_time": ("performance/update_ms", 1000),
    "performance/iter_time": ("performance/iteration_ms", 1000),
    "performance/rollout_fps": ("performance/rollout_steps_per_s", 1),
    "performance/train_steps_per_s": ("performance/train_steps_per_s", 1),
    "memory/rollout/torch_peak_mib": ("performance/rollout_peak_allocated_mib", 1),
    "memory/update/torch_peak_mib": ("performance/update_peak_allocated_mib", 1),
    "memory/rollout/device_used_mib": ("performance/rollout_device_used_mib", 1),
    "memory/update/device_used_mib": ("performance/update_device_used_mib", 1),
    "performance/replay_mib": ("performance/replay_mib", 1),
}


@dataclass
class TrackioConfig:
    enabled: bool = True
    trackio: bool = True
    project: str = "newrl"
    name: str | None = None
    group: str | None = None
    campaign: str | None = None
    tags: tuple[str, ...] = ()


def run_name(cfg: TrackioConfig, run_id: str | None) -> str | None:
    """The Trackio name of the training run with this local ID."""
    return f"{run_id}-{cfg.name}" if run_id and cfg.name else cfg.name or run_id


class RunLogger:
    """One local monitor run, and optionally a Trackio run, on the primary worker."""

    def __init__(
        self, cfg: TrackioConfig, config: object, *, run_id: str | None = None, directory: Path | None = None,
    ) -> None:
        self._run = None
        self.project = cfg.project
        self._store = None if directory is None or not cfg.enabled else RunStore(directory)
        self._warned = False
        if not cfg.enabled:
            return
        name = run_name(cfg, run_id)
        logged = config_for_logging(config)
        if self._store is not None:
            self._guard(lambda: self._store.create({
                "run_id": run_id,
                "name": name,
                "group": cfg.group,
                "campaign": cfg.campaign or cfg.group,
                "tags": list(cfg.tags),
                "task": logged.get("task") if isinstance(logged, dict) else None,
                "algo": logged.get("algo") if isinstance(logged, dict) else None,
                "seed": logged.get("seed") if isinstance(logged, dict) else None,
                "parent_run": logged.get("parent_run") if isinstance(logged, dict) else None,
                "code": logged.get("code") if isinstance(logged, dict) else None,
                "config": logged,
                "started_at": utc_now(),
            }))
            self.heartbeat(pid=os.getpid(), status="running")
        if not cfg.trackio:
            self._name = name
            return
        # Trackio looks up the Hugging Face username even for local runs. Where
        # the site is unreachable, that blocks startup until the connection
        # times out after more than two minutes. Hugging Face reads this once,
        # at import.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import trackio

        self._run = trackio.init(
            project=cfg.project, name=name, group=cfg.group,
            config=logged,
            auto_log_gpu=False, auto_log_cpu=False, capture_console=False,
        )

    def _guard(self, action) -> None:
        try:
            action()
        except Exception as error:
            if not self._warned:
                warnings.warn(f"Monitor write failed: {error}", RuntimeWarning, stacklevel=2)
                self._warned = True

    @property
    def name(self) -> str | None:
        if self._run is not None:
            return self._run.name
        return getattr(self, "_name", None)

    @property
    def path(self) -> str | None:
        return None if self.name is None else f"{self.project}/{self.name}"

    def log(self, metrics: dict[str, float], *, iteration: int) -> None:
        if self._run is None and self._store is None:
            return

        env_frames = metrics["env_frames"]
        row: dict[str, object] = {"iteration": iteration, "env_frames": env_frames}
        for key, value in metrics.items():
            if key == "env_frames":
                continue
            if key.startswith(("timing/", "timing_share/")):
                row[key] = value
            elif key in _PERFORMANCE_METRICS:
                name, scale = _PERFORMANCE_METRICS[key]
                row[name] = value * scale
            elif key.startswith(("memory/", "profile/")):
                row[key] = value
            elif key.startswith("performance/") and key.endswith("_time"):
                row[key.removesuffix("_time") + "_ms"] = value * 1000
            elif key.startswith("train/"):
                name = key.removeprefix("train/")
                if name.startswith(("termination/", "truncation/")):
                    row[f"endings/{name}"] = value
                elif name.partition("/")[0] in _TASK_SECTIONS:
                    row[name] = value
                else:
                    row[f"learning/{name}"] = value
            else:
                row[f"diagnostics/{key.removeprefix('train/')}"] = value

        # A single update can produce multiple episode windows at different
        # frame offsets. Keep each event distinct with Trackio's automatic step.
        if self._run is not None:
            self._run.log(row)
        if self._store is not None:
            self._guard(lambda: self._store.append_metrics({**row, "time": utc_now()}))

    def heartbeat(self, **fields: object) -> None:
        if self._store is not None:
            self._guard(lambda: self._store.write_heartbeat(fields))

    def finish(self, status: str = "finished") -> None:
        if self._store is not None:
            self._guard(lambda: self._store.finish(status))
            self._store = None
        if self._run is not None:
            self._run.finish()
            self._run = None
