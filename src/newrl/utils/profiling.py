"""Opt-in CPU wall time and CUDA stream timing."""

from collections.abc import Iterator

from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter

import torch


class RolloutProfiler:
    """Sample whole control steps. Read events only after the trainer's rollout fence."""

    def __init__(self, device: torch.device, interval: int, steps: int) -> None:
        if not 0 < steps <= interval:
            raise ValueError("rollout_profile_steps must be in [1, rollout_profile_interval]")
        self.device = device
        self.interval = interval
        self.steps = steps
        self._position = -32
        self._events: list[torch.cuda.Event] = []
        self._spans: list[tuple[str, int, int]] = []
        self._used = 0
        self._total = defaultdict(float)
        self._count = 0

    def _mark(self) -> int:
        index = self._used
        if index == len(self._events):
            self._events.append(torch.cuda.Event(enable_timing=True))
        self._events[index].record(self._stream)
        self._used += 1
        return index

    def begin_step(self) -> bool:
        position = self._position
        self._position += 1
        if position < 0 or position % self.interval >= self.steps:
            return False
        self._stream = torch.cuda.current_stream(self.device)
        self._start = self._mark()
        return True

    def end_step(self) -> None:
        self._spans.append(("rollout", self._start, self._mark()))

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = self._mark()
        yield
        self._spans.append((name, start, self._mark()))

    def read(self) -> dict[str, float]:
        """Return per-step stream times and shares for complete sample windows."""
        if not self._spans:
            return {}
        for name, start, end in self._spans:
            elapsed = self._events[start].elapsed_time(self._events[end])
            if name.startswith("sensor/"):
                name = "sensors"
            self._total[name] += elapsed
            self._count += int(name == "rollout")
        self._used = 0
        self._spans.clear()
        if self._count < self.steps:
            return {}
        duration = self._total.pop("rollout")
        self._total["other"] = duration - sum(self._total.values())
        metrics = {"timing/rollout_ms": duration / self._count, "timing/sample_steps": self._count}
        for name, elapsed in self._total.items():
            metrics[f"timing/{name}_ms"] = elapsed / self._count
            metrics[f"timing_share/{name}"] = 100 * elapsed / duration
        self._total.clear()
        self._count = 0
        return metrics


class StageProfiler:
    """Collect event pairs without synchronizing on each stage."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._samples = defaultdict(list)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = end = None
        if self.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            stream = torch.cuda.current_stream(self.device)
            start.record(stream)
        cpu_start = perf_counter()
        yield
        host_ms = (perf_counter() - cpu_start) * 1000
        if end is not None:
            end.record(stream)
        self._samples[name].append((start, end, host_ms))

    def totals(self, *, synchronize: bool = True) -> dict[str, tuple[float, float, int]]:
        """Return (stream ms, CPU wall ms, calls) by stage.

        Pass synchronize=False when all recorded CUDA events have completed.
        """
        if synchronize and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return {
            name: (
                sum(start.elapsed_time(end) for start, end, _ in samples if start is not None),
                sum(host_ms for _, _, host_ms in samples),
                len(samples),
            )
            for name, samples in self._samples.items()
        }
