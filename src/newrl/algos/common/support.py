"""Uniform categorical value supports with anchored or adaptive ends."""

import math
from typing import override
from collections.abc import Sequence

import torch
from torch import nn

import torch.distributed as dist

from newrl.utils.distributed import reduce_sum, world_size


def clipped_mass(locations: torch.Tensor, probabilities: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Target probability that projection onto the support moves to each end.

    ``locations`` and ``probabilities`` are ``[batch, heads, points]`` before
    clamping. Returns ``[batch, heads, 2]``, the mass below and above. A scalar
    target is one point of probability one.
    """
    outside = torch.stack((locations < support[:, :1], locations > support[:, -1:]), dim=-2)
    return (outside * probabilities.unsqueeze(-2)).sum(-1)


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

    With ``adaptive=False``, the initial grid stays fixed and updates do nothing.

    In adaptive mode terminal targets are never outliers. Every core contains zero, the value
    after termination: bounds must contain it, and adaptive ends never cross
    it. ``update`` also takes the rows whose targets do not bootstrap, and an
    adaptive end widens at once to cover every one of them, then narrows at
    ``shrink_rate`` like any other end.
    Terminations can be far rarer than ``quantile``; without both rules an
    adaptive end drifts past zero and clips every terminal target onto it.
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
        adaptive: bool = True,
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
            if low > 0 or high < 0:
                raise ValueError(f"Value bounds {(low, high)} must contain zero, the terminal value")
            if math.isfinite(low) and math.isfinite(high):
                if high - low < min_width:
                    raise ValueError(f"Value bounds {(low, high)} are narrower than {min_width}")
                cores.append((low, high))
            elif math.isfinite(high):
                cores.append((min(high - initial_span, 0.0), high))
            elif math.isfinite(low):
                cores.append((low, max(low + initial_span, 0.0)))
            else:
                cores.append((-initial_span, initial_span))
        self.adaptive = adaptive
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
    def update(self, targets: torch.Tensor, terminal: torch.Tensor) -> None:
        """Track adaptive ends from scalar targets ``[batch, heads]``.

        ``terminal`` ``[batch]`` marks targets that do not bootstrap. Adaptive
        ends widen at once to cover all of them; the rest only move the quantiles.
        """
        targets = targets.detach().float()
        terminal = terminal.reshape(-1, 1).bool()
        if terminal.shape[0] != targets.shape[0]:
            raise ValueError("terminal must mark each target row")
        if not self.adaptive:
            return
        ordered = targets.sort(dim=0).values
        index = round(self.quantile * (targets.shape[0] - 1))
        observed = torch.stack((ordered[index], ordered[-1 - index]), dim=-1)
        # Negated low and high extremes of the terminal targets; -inf without any.
        extremes = torch.stack((
            torch.where(terminal, -targets, -math.inf).amax(0),
            torch.where(terminal, targets, -math.inf).amax(0),
        ), dim=-1)
        if world_size() > 1:
            reduce_sum(observed).div_(world_size())
            dist.all_reduce(extremes, op=dist.ReduceOp.MAX)
        widening = torch.stack(
            (observed[:, 0] < self.core[:, 0], observed[:, 1] > self.core[:, 1]), dim=-1,
        )
        rate = torch.where(widening, self.expand_rate, self.shrink_rate)
        moved = torch.lerp(self.core, observed, rate)
        # Adaptive ends cover every terminal target at once and never cross zero.
        moved = torch.stack((
            torch.minimum(moved[:, 0], -extremes[:, 0]).clamp_max(0.0),
            torch.maximum(moved[:, 1], extremes[:, 1]).clamp_min(0.0),
        ), dim=-1)
        moved = torch.where(self.anchored, self.core, moved)
        # An adaptive end yields when the core would become narrower than min_width.
        low = torch.where(
            self.anchored[:, 0], moved[:, 0], torch.minimum(moved[:, 0], moved[:, 1] - self.min_width),
        )
        high = torch.maximum(moved[:, 1], low + self.min_width)
        self.core.copy_(torch.stack((low, high), dim=-1))

    @torch.no_grad()
    def metrics(
        self, names: Sequence[str], clipped: torch.Tensor, predictions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Per-head support ends, clipped target mass and resolution.

        ``clipped`` ``[heads, 2]`` is the batch-mean ``clipped_mass``.
        ``predictions`` are critic logits ``[..., heads, atoms]``.
        ``critic/atoms/<head>`` is the perplexity of the batch-mean predicted
        distribution, the number of atoms the head's values effectively occupy.
        Near one, the support is too wide to resolve them.
        """
        edges = self.edges()
        mean = predictions.float().softmax(-1).flatten(0, -3).mean(0)
        atoms = torch.special.entr(mean).sum(-1).exp()
        # The headline is the head that loses the most mass.
        result = {"critic/support_clip": clipped.sum(-1).amax()}
        for index, name in enumerate(names):
            result[f"critic/support_low/{name}"] = edges[index, 0]
            result[f"critic/support_high/{name}"] = edges[index, 1]
            result[f"critic/clip_low/{name}"] = clipped[index, 0]
            result[f"critic/clip_high/{name}"] = clipped[index, 1]
            result[f"critic/atoms/{name}"] = atoms[index]
        return result
