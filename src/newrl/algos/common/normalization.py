"""Running normalization for observations and rewards."""

from collections.abc import Iterator, Sequence

import math
from typing import override, Any

from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn as nn
from newrl.utils.distributed import reduce_sum, world_size


@torch.compile(fullgraph=True, options={"triton.cudagraphs": False})
def _spatial_moments(values: torch.Tensor, dims: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    values = values.float()
    return values.sum(dims, keepdim=True), values.square().sum(dims, keepdim=True)


class EmpiricalNormalization(nn.Module):
    """Normalize trailing dimensions with decayed mean and variance.

    ``size`` is the per-sample input shape (an int for a vector). Statistics
    have ``stats_shape``, which defaults to the input shape and must broadcast
    to it; dimensions where they differ are pooled, as in AA's VecNorm. For
    example, an image of shape (C, H, W) with ``stats_shape=(C, 1, 1)`` keeps
    one mean and std per channel. ``count`` counts pooled elements per
    statistic. ``decay < 1`` tracks a shifting distribution; ``decay == 1``
    weights every sample equally. ``forward`` records statistics in training
    mode unless frozen. Explicit ``update`` calls always record them.
    """

    def __init__(
        self,
        size: int | Sequence[int],
        *,
        stats_shape: int | Sequence[int] | None = None,
        decay: float = 0.999,
        eps: float = 1e-2,
    ) -> None:
        super().__init__()
        input_shape = torch.Size((size,) if isinstance(size, int) else tuple(size))
        stats = input_shape if stats_shape is None else torch.Size(
            (stats_shape,) if isinstance(stats_shape, int) else tuple(stats_shape)
        )
        if not input_shape or min(input_shape) < 1:
            raise ValueError("size must be positive")
        if len(stats) != len(input_shape) or any(
            stat not in (1, dim) for stat, dim in zip(stats, input_shape, strict=True)
        ):
            raise ValueError(f"stats_shape {tuple(stats)} must broadcast to input shape {tuple(input_shape)}")
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1]")
        self.input_shape = input_shape
        # Pooled dimensions of one [samples, *input_shape] batch, and elements pooled per sample.
        self.pooled = tuple(
            index + 1 for index, (stat, dim) in enumerate(zip(stats, input_shape)) if stat != dim
        )
        self.pool_factor = math.prod(dim for stat, dim in zip(stats, input_shape) if stat != dim)
        self.decay = decay
        # Bound amplification of rarely observed features (e.g. replay goals)
        # while preserving an invertible transform for inference and export.
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        self.eps = eps
        self.frozen = False
        self.register_buffer("sum", torch.zeros(stats))
        self.register_buffer("sum_sq", torch.zeros(stats))
        self.register_buffer("count", torch.zeros(()))

    @override
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.shape[values.ndim - len(self.input_shape):] != self.input_shape:
            raise ValueError(
                f"Expected trailing shape {tuple(self.input_shape)}, got {tuple(values.shape)}"
            )
        if self.training and not self.frozen:
            self.update(values)
        return self.normalize(values)

    @torch.no_grad()
    def update(self, values: torch.Tensor, *, distributed: bool = False) -> None:
        if self.pooled and values.is_cuda:
            batch_ndim = values.ndim - len(self.input_shape)
            dims = tuple(range(batch_ndim)) + tuple(batch_ndim + dim - 1 for dim in self.pooled)
            total, squares = _spatial_moments(values.detach(), dims)
            total = total.reshape_as(self.sum)
            squares = squares.reshape_as(self.sum_sq)
            count = math.prod(values.shape[:batch_ndim]) * self.pool_factor
        else:
            flat = values.detach().reshape(-1, *self.input_shape).to(self.sum.dtype)
            dims = (0, *self.pooled)
            total = flat.sum(dims, keepdim=True)[0]
            squares = flat.square().sum(dims, keepdim=True)[0]
            count = flat.shape[0] * self.pool_factor
        if distributed and world_size() > 1:
            moments = torch.cat((total.reshape(-1), squares.reshape(-1), self.count.new_tensor([count])))
            reduce_sum(moments)
            total, squares, counted = moments.split((self.sum.numel(), self.sum.numel(), 1))
            self.sum.mul_(self.decay).add_(total.view_as(self.sum))
            self.sum_sq.mul_(self.decay).add_(squares.view_as(self.sum))
            self.count.mul_(self.decay).add_(counted.squeeze(0))
            return
        if self.decay < 1.0:
            self.count.mul_(self.decay).add_(count)
            self.sum.mul_(self.decay).add_(total)
            self.sum_sq.mul_(self.decay).add_(squares)
        else:
            self.count.add_(count)
            self.sum.add_(total)
            self.sum_sq.add_(squares)

    @torch.no_grad()
    def merge(self, initial: tuple[torch.Tensor, ...], steps: int) -> None:
        """Merge local per-step moments while counting decayed history only once."""
        buffers = (self.sum, self.sum_sq, self.count)
        history = [value * self.decay**steps for value in initial]
        delta = torch.cat([(value - old).reshape(-1) for value, old in zip(buffers, history, strict=True)])
        reduce_sum(delta)
        for value, old, added in zip(buffers, history, delta.split([v.numel() for v in buffers]), strict=True):
            value.copy_(old + added.view_as(value))

    def mean_std(self) -> tuple[torch.Tensor, torch.Tensor]:
        count = self.count.clamp_min(1.0)
        mean = self.sum / count
        variance = (self.sum_sq / count - mean.square()).clamp_min(self.eps)
        return mean, variance.sqrt()

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        mean, std = self.mean_std()
        return torch.where(self.count == 0, values, (values - mean) / std)

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        """Map normalized values back to raw units, inverting ``normalize``."""
        mean, std = self.mean_std()
        return torch.where(self.count == 0, values, values * std + mean)

    @contextmanager
    def freeze(self) -> Iterator[None]:
        previous = self.frozen
        self.frozen = True
        try:
            yield
        finally:
            self.frozen = previous


class ReturnNormalization(nn.Module):
    """Scale rewards by the root-mean-square of discounted returns, per reward column.

    Rewards have shape [N, T, groups] and ``done`` [N, T, 1]. Each column keeps
    its own statistics, and ``scale()`` returns shape [groups]. The scale does
    not subtract the mean, so reward signs stay intact. The per-environment
    return carries across rollouts and resets where ``done`` is true, after that
    step's reward has been included.
    """

    def __init__(self, gamma: float, *, groups: int = 1, eps: float = 1e-8) -> None:
        super().__init__()
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if groups < 1:
            raise ValueError("groups must be positive")
        self.gamma = gamma
        self.groups = groups
        self.eps = eps
        self.register_buffer("square_sum", torch.zeros(groups))
        self.register_buffer("count", torch.zeros(()))
        self.register_buffer("returns", torch.zeros(0, groups))

    @override
    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        # The number of worlds is learned from the first rollout.
        saved = state_dict.get(prefix + "returns")
        if (
            saved is not None
            and saved.ndim == 2
            and saved.shape[1] == self.groups
            and self.returns.shape != saved.shape
        ):
            self.returns = self.returns.new_empty(saved.shape)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def update(self, reward: torch.Tensor, done: torch.Tensor, *, distributed: bool = False) -> None:
        returns = self._advance(reward, done).reshape(-1, self.groups)
        moments = torch.cat((returns.square().sum(0), self.count.new_tensor([returns.shape[0]])))
        if distributed and world_size() > 1:
            reduce_sum(moments)
        self.square_sum.add_(moments[:-1])
        self.count.add_(moments[-1])

    def scale(self) -> torch.Tensor:
        scale = (self.square_sum / self.count.clamp_min(2.0)).sqrt()
        return torch.where(self.count < 2.0, 1.0, scale.clamp_min(self.eps))

    def _advance(self, reward: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        if reward.ndim != 3 or reward.shape[-1] != self.groups:
            raise ValueError(f"Expected reward shape [N, T, {self.groups}], got {tuple(reward.shape)}")
        done = done.to(dtype=torch.bool, device=reward.device)
        if done.shape != (*reward.shape[:2], 1):
            raise ValueError("done must have shape [N, T, 1] matching the reward")
        num_envs = reward.shape[0]
        if self.returns.shape[0] != num_envs or self.returns.device != reward.device:
            self.returns = reward.new_zeros(num_envs, self.groups)
        carried = self.returns
        steps = []
        for step in range(reward.shape[1]):
            carried = self.gamma * carried + reward[:, step]
            steps.append(carried)
            carried = torch.where(done[:, step], torch.zeros_like(carried), carried)
        self.returns.copy_(carried)
        return torch.stack(steps, dim=1)


class RewardNormalization(ReturnNormalization):
    """Reference return-STD scaling with a maximum-return safeguard, per reward column.

    ``max_step_reward`` gives one positive per-step reward bound per column (a
    float means one column). Statistics use raw real rewards; bounds come from
    positive reward-term bounds, without timestep scaling.
    """

    def __init__(self, gamma: float, max_step_reward: float | Sequence[float]) -> None:
        bounds = (max_step_reward,) if isinstance(max_step_reward, int | float) else tuple(max_step_reward)
        if not bounds or not all(math.isfinite(bound) and bound > 0 for bound in bounds):
            raise ValueError("Reward normalization requires finite positive reward bounds")
        super().__init__(gamma, groups=len(bounds))
        self.register_buffer(
            "max_return_bound", torch.tensor(bounds, dtype=torch.float32) / (1 - gamma), persistent=False,
        )
        self.register_buffer("sum", torch.zeros(self.groups))
        self.register_buffer("max_return", torch.zeros(self.groups))

    @torch.no_grad()
    @override
    def update(self, reward: torch.Tensor, done: torch.Tensor, *, distributed: bool = False) -> None:
        previous = self.returns
        values = self._advance(reward, done).reshape(-1, self.groups)
        # Capture reads stable module storage across real collection calls.
        if previous.shape == self.returns.shape and previous.device == self.returns.device:
            previous.copy_(self.returns)
            self.returns = previous
        peak = values.abs().amax(0)
        moments = torch.cat((values.sum(0), values.square().sum(0), self.count.new_tensor([values.shape[0]])))
        if distributed and world_size() > 1:
            reduce_sum(moments)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        self.sum.add_(moments[:self.groups])
        self.square_sum.add_(moments[self.groups:-1])
        self.count.add_(moments[-1])
        self.max_return.copy_(torch.maximum(self.max_return, peak))

    @override
    def scale(self) -> torch.Tensor:
        count = self.count.clamp_min(1)
        variance = (self.square_sum / count - (self.sum / count).square()).clamp_min(0)
        scale = torch.maximum(
            (variance + self.eps).sqrt(), self.max_return / self.max_return_bound
        ).clamp_min(self.eps)
        # Before two samples the variance is meaningless and sqrt(eps) would be a
        # tiny divisor, so keep raw units until statistics exist.
        return torch.where(self.count < 2.0, 1.0, scale).detach()


def step_reward_bound(group: Any) -> float:
    """Positive per-step upper bound for one bound reward group, or 1 if it is never positive."""
    total = sum(max(term.range[1], 0.0) for _, term in group.terms)
    if not math.isfinite(total):
        raise ValueError("Reward terms need finite upper bounds")
    return total if total > 0 else 1.0
