"""A few status rows for an interactive terminal.

A TTY rewrites the rows in place. Any other stream prints one compact line per
update. Events scroll above the rows. ``status=false`` on a command skips this
and keeps the previous log lines.
"""

from __future__ import annotations

import shutil
import sys
from typing import TextIO


def quiet_simulator_logs() -> None:
    """Hide Warp's per-kernel load lines while a status board is active.

    Leaves an explicit debug or warning threshold alone.
    """
    import warp as wp

    if wp.config.log_level == wp.LOG_INFO:
        wp.config.log_level = wp.LOG_WARNING


def format_count(value: float) -> str:
    magnitude = abs(value)
    for scale, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if magnitude >= scale:
            return f"{value / scale:.1f}{suffix}"
    return f"{value:.0f}"


def format_rate(value: float) -> str:
    return f"{format_count(value)}/s"


def gpu_memory_row(
    *,
    used: int,
    total: int,
    allocated: int,
    reserved: int,
    replay: int | None = None,
) -> str:
    """Device memory in GiB: live PyTorch, its cache, the rest, and replay.

    Replay is part of the PyTorch allocation. ``other`` is device memory outside
    the PyTorch caching allocator, including Warp and other processes.
    """
    gib = 1024**3

    def amount(num_bytes: int) -> str:
        return f"{num_bytes / gib:.1f}"

    parts = [
        f"gpu {amount(used)}/{amount(total)} GiB",
        f"torch {amount(allocated)}",
        f"cache {amount(max(reserved - allocated, 0))}",
        f"other {amount(max(used - reserved, 0))}",
    ]
    if replay is not None:
        parts.append(f"replay {amount(replay)}")
    return "   ".join(parts)


def viewer_url(viewer: object) -> str | None:
    server = getattr(viewer, "server", None)
    port = getattr(server, "server_port", None)
    if port is None:
        return None
    return f"http://127.0.0.1:{port}"


def playback_rows(
    *,
    name: str,
    worlds: int,
    step: int,
    time_s: float,
    paused: bool | None,
    resets: int,
    last: str | None,
    url: str | None,
    activity: str | None = None,
    episode_metrics: dict[str, float | int] | None = None,
) -> list[str]:
    if activity is not None:
        motion = activity
    else:
        motion = "headless" if paused is None else ("paused" if paused else "running")
    detail = f"resets {resets}"
    if last:
        detail += f"   last {last}"
    rows = [
        f"{name}   worlds {worlds}   step {step}   {time_s:.1f} s   {motion}",
        detail,
    ]
    if episode_metrics is not None:
        episodes = f"episodes {format_count(episode_metrics['train/episodes'])}"
        if "train/reward_mean" in episode_metrics:
            episodes += f"   reward/step {episode_metrics['train/reward_mean']:.3f}"
        rows.append(episodes)
        if "train/return" in episode_metrics:
            rows.append(
                f"return {episode_metrics['train/return']:.2f}"
                f"   length {episode_metrics['train/episode_len']:.1f} steps"
                f"   terminated {episode_metrics['train/termination_rate']:.0%}"
            )
        if "train/falls_per_1000_steps" in episode_metrics:
            rows.append(f"falls {episode_metrics['train/falls_per_1000_steps']:.2f} per 1000 steps")
    if url:
        rows.append(f"viewer  {url}")
    return rows


class StatusBoard:
    """Rewrite a short status block, or print compact lines when not a TTY."""

    def __init__(self, stream: TextIO | None = None) -> None:
        self.stream = sys.stdout if stream is None else stream
        self._rows: list[str] = []
        self._drawn = 0

    @property
    def _tty(self) -> bool:
        return bool(getattr(self.stream, "isatty", lambda: False)())

    @property
    def size(self) -> tuple[int, int] | None:
        """Usable columns and rows, leaving space for the cursor."""
        if not self._tty:
            return None
        width, height = shutil.get_terminal_size(fallback=(80, 24))
        return max(1, width - 1), max(1, height - 1)

    def __enter__(self) -> StatusBoard:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def update(self, rows: list[str]) -> None:
        size = self.size
        if size is not None:
            width, height = size
            rows = [row[:width] for row in rows[:height]]
            self._drawn = min(self._drawn, height)
        if not rows:
            return
        if not self._tty:
            self.stream.write(" | ".join(rows) + "\n")
            self.stream.flush()
            self._rows = rows
            return
        if self._drawn:
            self.stream.write(f"\x1b[{self._drawn}F")
        for row in rows:
            self.stream.write(f"\x1b[2K{row}\n")
        extra = self._drawn - len(rows)
        for _ in range(max(extra, 0)):
            self.stream.write("\x1b[2K\n")
        if extra > 0:
            self.stream.write(f"\x1b[{extra}F")
        self._drawn = len(rows)
        self._rows = rows
        self.stream.flush()

    def event(self, message: str) -> None:
        """Scroll a one-line notice above the status rows."""
        if self._tty and self._drawn:
            self.stream.write(f"\x1b[{self._drawn}F")
            for _ in range(self._drawn):
                self.stream.write("\x1b[2K\n")
            self.stream.write(f"\x1b[{self._drawn}F")
            self._drawn = 0
        self.stream.write(message.rstrip() + "\n")
        self.stream.flush()
        if self._rows and self._tty:
            self.update(self._rows)

    def close(self) -> None:
        if self._tty and self._drawn:
            self.stream.write("\n")
            self.stream.flush()
        self._drawn = 0
