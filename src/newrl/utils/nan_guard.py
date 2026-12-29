"""Fail-fast detection of non-finite values at training boundaries.

The guard never repairs or masks values. An immediate check raises before the
offending data goes any further. Training defers its checks through
``PendingChecks``, which raises within a few control steps and always before the
next learner update.
"""

import math
from collections import deque
from collections.abc import Callable, Mapping

import torch
from tensordict import TensorDict
from torch import nn

_MAX_LISTED_ROWS = 8


class NonFiniteError(FloatingPointError):
    """Raised when a guarded boundary produces NaN or infinite values."""

    def __init__(self, boundary: str, found: Mapping[str, torch.Tensor | None], note: str = "") -> None:
        lines = [f"Non-finite values at {boundary}:"]
        for key, rows in found.items():
            if rows is None:
                lines.append(f"  {key}")
                continue
            listed = ", ".join(str(row) for row in rows[:_MAX_LISTED_ROWS].tolist())
            more = ", ..." if rows.numel() > _MAX_LISTED_ROWS else ""
            lines.append(f"  {key}: {rows.numel()} rows [{listed}{more}]")
        if note:
            lines.append(note)
        lines.append("Disable this check with nan_guard=false.")
        super().__init__("\n".join(lines))
        self.boundary = boundary
        self.found = dict(found)


class PendingChecks:
    """Run checks without making the host wait for the device on every step.

    Each check leaves one device flag and a closure over the tensors it read.
    ``commit`` ends a control step and copies its combined flag to the host in the
    background. A raised flag replays that step's checks in order, so the error
    names the first failure. The host runs at most ``delay`` steps ahead of the
    oldest unread flag. Checked tensors must not be overwritten while pending.
    """

    def __init__(self, delay: int) -> None:
        self.delay = delay
        self.step = 0
        self._current: list[tuple[torch.Tensor, Callable[[], None]]] = []
        self._steps: deque[tuple[int, torch.Tensor, torch.cuda.Event | None, list[Callable[[], None]]]] = deque()

    def add(self, bad: torch.Tensor, check: Callable[[], None]) -> None:
        self._current.append((bad, check))

    def commit(self) -> None:
        """Close the current control step and read the flags that have arrived."""
        if self._current:
            bad = torch.stack([flag for flag, _ in self._current]).any()
            event = None
            if bad.is_cuda:
                flag = torch.empty((), dtype=torch.bool, pin_memory=True)
                flag.copy_(bad, non_blocking=True)
                event = torch.cuda.Event()
                event.record(torch.cuda.current_stream(bad.device))
                bad = flag
            self._steps.append((self.step, bad, event, [check for _, check in self._current]))
            self._current = []
        self.step += 1
        while self._steps and (
            len(self._steps) > self.delay or self._steps[0][2] is None or self._steps[0][2].query()
        ):
            self._read()

    def flush(self) -> None:
        """Wait for every outstanding check."""
        if self._current:
            self.commit()
        while self._steps:
            self._read()

    def _read(self) -> None:
        step, bad, event, checks = self._steps.popleft()
        if event is not None:
            event.synchronize()
        if not bool(bad):
            return
        self._steps.clear()
        self._current = []
        try:
            for check in checks:
                check()
        except Exception as error:
            error.add_note(f"Collection step {step}; found when the collector had finished {self.step} steps.")
            raise
        raise RuntimeError(
            f"A check failed at collection step {step}, but its tensors were overwritten before the report. "
            "Rerun with nan_guard_delay=0."
        )


def settle(bad: torch.Tensor, check: Callable[[], None], pending: PendingChecks | None) -> None:
    """Run ``check`` now if ``bad`` is set, or hand both to ``pending``."""
    if pending is not None:
        pending.add(bad, check)
    elif bool(bad):
        check()


def floating_leaves(data: TensorDict) -> dict[str, torch.Tensor]:
    return {
        "/".join(key) if isinstance(key, tuple) else key: value
        for key, value in data.items(include_nested=True, leaves_only=True)
        if value.is_floating_point() and value.numel()
    }


def any_nonfinite(leaves: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Return one device flag. The largest magnitude is finite only if every value is."""
    return ~torch.isfinite(torch.stack([
        norm.float() for norm in torch._foreach_norm(list(leaves.values()), math.inf)
    ])).all()


def nonfinite_rows(leaves: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor | None]:
    """Map each leaf with non-finite values to its offending batch rows.

    Rows index the leading dimension; scalar leaves map to None.
    """
    flags = torch.stack([~torch.isfinite(value).all() for value in leaves.values()])
    return {
        key: (~torch.isfinite(value.reshape(value.shape[0], -1)).all(-1)).nonzero().flatten().cpu()
        if value.ndim else None
        for (key, value), bad in zip(leaves.items(), flags.tolist(), strict=True) if bad
    }


def check_finite(data: TensorDict, boundary: str, note: str = "", *, pending: PendingChecks | None = None) -> None:
    leaves = floating_leaves(data)
    if not leaves:
        return

    def check() -> None:
        if found := nonfinite_rows(leaves):
            raise NonFiniteError(boundary, found, note)

    settle(any_nonfinite(leaves), check, pending)


def check_module_finite(module: nn.Module, boundary: str) -> None:
    """Check every parameter and buffer of a module with one synchronization."""
    tensors = {
        name: value
        for name, value in (*module.named_parameters(), *module.named_buffers())
        if value.is_floating_point()
    }
    if not tensors:
        return
    flags = torch.stack([~torch.isfinite(value).all() for value in tensors.values()])
    if bool(flags.any()):
        names = [name for name, bad in zip(tensors, flags.tolist(), strict=True) if bad]
        raise NonFiniteError(boundary, dict.fromkeys(names))


def check_metrics_finite(metrics: Mapping[str, float], boundary: str) -> None:
    names = [name for name, value in metrics.items() if not math.isfinite(value)]
    if names:
        raise NonFiniteError(boundary, dict.fromkeys(names))
