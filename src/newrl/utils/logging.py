"""Optional Trackio logging for a training run."""

import os
from dataclasses import dataclass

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
    project: str = "newrl"
    name: str | None = None
    group: str | None = None


def run_name(cfg: TrackioConfig, run_id: str | None) -> str | None:
    """The Trackio name of the training run with this local ID."""
    return f"{run_id}-{cfg.name}" if run_id and cfg.name else cfg.name or run_id


class RunLogger:
    """One local Trackio run on the primary worker."""

    def __init__(self, cfg: TrackioConfig, config: object, *, run_id: str | None = None) -> None:
        self._run = None
        self.project = cfg.project
        if not cfg.enabled:
            return
        # Trackio looks up the Hugging Face username even for local runs. Where
        # the site is unreachable, that blocks startup until the connection
        # times out after more than two minutes. Hugging Face reads this once,
        # at import.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import trackio

        name = run_name(cfg, run_id)
        self._run = trackio.init(
            project=cfg.project, name=name, group=cfg.group,
            config=config_for_logging(config),
            auto_log_gpu=False, auto_log_cpu=False, capture_console=False,
        )

    @property
    def name(self) -> str | None:
        return None if self._run is None else self._run.name

    @property
    def path(self) -> str | None:
        return None if self._run is None else f"{self.project}/{self.name}"

    def log(self, metrics: dict[str, float], *, iteration: int) -> None:
        if self._run is None:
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
        self._run.log(row)

    def finish(self) -> None:
        if self._run is not None:
            self._run.finish()
            self._run = None
