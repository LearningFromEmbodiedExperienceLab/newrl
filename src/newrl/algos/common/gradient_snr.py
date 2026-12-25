"""Within-epoch gradient signal-to-noise diagnostics for PPO."""

import torch
from torch import nn


class GradientSNR:
    """Compare synchronized, unclipped minibatch gradients at successive updates.

    The optimizer moves between samples, so variation includes parameter drift.
    Keep only the vector sum and summed squared norms, outside checkpoint state.
    """

    def __init__(self, minibatches: int, **groups: tuple[nn.Module, ...]) -> None:
        self.minibatches = minibatches
        self.groups = {
            name: tuple(p for module in modules for p in module.parameters() if p.requires_grad)
            for name, modules in groups.items()
        } if minibatches >= 2 else {}
        self.sums: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    @torch.no_grad()
    def reset(self) -> None:
        # Allocate on the final device and preserve addresses for CUDA graph replay.
        for name, params in self.groups.items():
            if name not in self.sums:
                self.sums[name] = (
                    params[0].new_zeros(sum(p.numel() for p in params)),
                    params[0].new_zeros(()),
                )
            else:
                total, energy = self.sums[name]
                total.zero_()
                energy.zero_()

    @torch.no_grad()
    def record(self) -> None:
        for name, (total, energy) in self.sums.items():
            grad = torch.cat([
                (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                for p in self.groups[name]
            ])
            total.add_(grad)
            energy.add_(grad.dot(grad))

    def metrics(self) -> dict[str, torch.Tensor]:
        result = {}
        n = self.minibatches
        for name, (total, energy) in self.sums.items():
            signal = total.norm() / n
            variance = (energy - n * signal.square()).clamp_min(0) / (n - 1)
            result[f"{name}/grad_snr"] = signal / variance.sqrt().clamp_min(1e-8)
        return result
