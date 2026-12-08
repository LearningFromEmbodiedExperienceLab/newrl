"""Uniform categorical value supports with anchored or adaptive ends."""

import math
from typing import override
from collections.abc import Sequence

import torch
from torch import nn

from newrl.utils.distributed import reduce_sum, world_size


class ValueSupport(nn.Module):
    """One uniform support per value head, with anchored or adaptive ends.

    ``bounds`` gives each head's value core ``(low, high)``. A finite end is
    anchored. An infinite end adapts to the scalar Bellman targets: it moves
    toward the ``quantile`` (low end) or ``1 - quantile`` (high end) target by
    ``expand_rate`` when that widens the core and by ``shrink_rate`` when it
    narrows it. Quantiles ignore occasional outliers. Adaptive ends start
    ``initial_span`` away from the opposite end, or from zero when both adapt.
    The support extends ``margin`` core widths beyond each end, so targets on
    an anchored end keep their HL-Gauss tails.
    """

    def __init__(
        self,
        bounds: Sequence[tuple[float, float]],
        atoms: int,
        *,
        margin: float,
        quantile: float,
        expand_rate: float,
        shrink_rate: float,
        initial_span: float,
        min_width: float = 1e-4,
    ) -> None:
        super().__init__()
        if atoms < 3 or margin < 0 or not 0 <= quantile < 0.5 or initial_span <= 0 or min_width <= 0:
            raise ValueError("Invalid value support settings")
        if not 0 < shrink_rate <= expand_rate <= 1:
            raise ValueError("Support rates must satisfy 0 < shrink_rate <= expand_rate <= 1")
        cores = []
        for low, high in bounds:
            if math.isnan(low) or math.isnan(high) or low > high or low == math.inf or high == -math.inf:
                raise ValueError(f"Invalid value bounds {(low, high)}")
            if math.isfinite(low) and math.isfinite(high):
                if high - low < min_width:
                    raise ValueError(f"Value bounds {(low, high)} are narrower than {min_width}")
                cores.append((low, high))
            elif math.isfinite(high):
                cores.append((high - initial_span, high))
            elif math.isfinite(low):
                cores.append((low, low + initial_span))
            else:
                cores.append((-initial_span, initial_span))
        self.margin, self.quantile = margin, quantile
        self.expand_rate, self.shrink_rate, self.min_width = expand_rate, shrink_rate, min_width
        self.register_buffer("core", torch.tensor(cores, dtype=torch.float32))
        self.register_buffer("anchored", torch.tensor(
            [[math.isfinite(low), math.isfinite(high)] for low, high in bounds]), persistent=False)
        self.register_buffer("unit", torch.linspace(0.0, 1.0, atoms), persistent=False)
        self.register_buffer("outward", torch.tensor([-1.0, 1.0]), persistent=False)

    def edges(self) -> torch.Tensor:
        """Support ends ``[heads, 2]``, the core widened by the margin."""
        width = self.core[:, 1:] - self.core[:, :1]
        return self.core + self.margin * width * self.outward

    @override
    def forward(self) -> torch.Tensor:
        """Atom locations ``[heads, atoms]``."""
        edges = self.edges()
        return torch.lerp(edges[:, :1], edges[:, 1:], self.unit)

    @torch.no_grad()
    def update(self, targets: torch.Tensor) -> torch.Tensor:
        """Track adaptive ends from scalar targets ``[batch, heads]``.

        Returns the fraction of targets outside the support used to build them.
        """
        targets = targets.detach().float()
        edges = self.edges()
        clipped = ((targets < edges[:, 0]) | (targets > edges[:, 1])).float().mean()
        ordered = targets.sort(dim=0).values
        index = round(self.quantile * (targets.shape[0] - 1))
        observed = torch.stack((ordered[index], ordered[-1 - index]), dim=-1)
        if world_size() > 1:
            reduce_sum(observed).div_(world_size())
        widening = torch.stack(
            (observed[:, 0] < self.core[:, 0], observed[:, 1] > self.core[:, 1]), dim=-1,
        )
        rate = torch.where(widening, self.expand_rate, self.shrink_rate)
        moved = torch.where(self.anchored, self.core, torch.lerp(self.core, observed, rate))
        # An adaptive end yields when the core would become narrower than min_width.
        low = torch.where(
            self.anchored[:, 0], moved[:, 0], torch.minimum(moved[:, 0], moved[:, 1] - self.min_width),
        )
        high = torch.maximum(moved[:, 1], low + self.min_width)
        self.core.copy_(torch.stack((low, high), dim=-1))
        return clipped
