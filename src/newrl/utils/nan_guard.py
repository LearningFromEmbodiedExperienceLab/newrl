"""Fail-fast detection of non-finite values at training boundaries.

The guard never repairs or masks values. A check raises before the offending
data can reach a replay buffer, the simulator, or the next update.
"""

import math
from collections.abc import Mapping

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


def nonfinite_rows(data: TensorDict) -> dict[str, torch.Tensor | None]:
    """Map each floating leaf with non-finite values to its offending batch rows.

    Rows index the leading dimension; scalar leaves map to None. The all-finite
    path synchronizes once.
    """
    leaves = {
        "/".join(key) if isinstance(key, tuple) else key: value
        for key, value in data.items(include_nested=True, leaves_only=True)
        if value.is_floating_point()
    }
    if not leaves:
        return {}
    values = list(leaves.values())
    if len(values) > 1 and values[0].is_cuda:
        norms = torch._foreach_norm(values, 2)
        if bool(torch.isfinite(torch.stack(norms)).all()):
            return {}
    flags = torch.stack([~torch.isfinite(value).all() for value in values])
    found = {}
    for (key, value), bad in zip(leaves.items(), flags.tolist(), strict=True):
        if bad:
            found[key] = (
                (~torch.isfinite(value.reshape(value.shape[0], -1)).all(-1)).nonzero().flatten().cpu()
                if value.ndim else None
            )
    return found


def check_finite(data: TensorDict, boundary: str, note: str = "") -> None:
    if found := nonfinite_rows(data):
        raise NonFiniteError(boundary, found, note)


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
