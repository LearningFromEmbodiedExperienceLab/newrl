"""GAE over a fixed rollout window.

Inputs have shape ``[N, T, 1]``. Reward scaling stays with the algorithm.
"""

from typing import Literal

import torch

CriticAggregation = Literal["min", "mean"]
CRITIC_AGGREGATIONS = ("min", "mean")


def aggregate_critics(values: torch.Tensor, aggregation: CriticAggregation, dim: int = -2) -> torch.Tensor:
    """Reduce an ensemble axis of critic values by its minimum or mean."""
    if aggregation == "min":
        return values.min(dim=dim).values
    if aggregation == "mean":
        return values.mean(dim=dim)
    raise ValueError(f"Unknown critic aggregation {aggregation!r}")


def n_step_return(
    reward: torch.Tensor,
    terminated: torch.Tensor,
    done: torch.Tensor,
    valid: torch.Tensor,
    *,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return discounted rewards, bootstrap discount, and final transition indices.

    Inputs have shape [batch, time, features], with boolean flags of shape
    [batch, time, 1]. Windows start with a valid transition. A truncation
    stops the window while retaining the bootstrap from its true successor.
    """
    prefix = torch.cat((torch.ones_like(done[:, :1]), ~done[:, :-1]), dim=1)
    mask = valid.bool() & prefix.to(torch.int32).cumprod(dim=1).bool()
    lengths = mask.sum(dim=1).long().squeeze(-1)
    index = lengths - 1
    powers = gamma ** torch.arange(reward.shape[1], device=reward.device)
    total = (reward * mask * powers[None, :, None]).sum(dim=1)
    final_terminated = terminated[torch.arange(reward.shape[0], device=reward.device), index]
    discount = (gamma ** lengths).unsqueeze(-1) * (~final_terminated.bool())
    return total, discount, index


def generalized_advantage(
    reward: torch.Tensor,
    terminated: torch.Tensor,
    done: torch.Tensor,
    value: torch.Tensor,
    next_value: torch.Tensor,
    *,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return advantages and returns for one rollout window.

    ``next_value`` is ``V`` at the true successor. ``terminated`` removes that
    bootstrap. ``done`` stops the trace from crossing into the next episode, so
    a truncation still bootstraps while a later reset does not leak backward.
    """
    reward = reward.float()
    value = value.float()
    next_value = next_value.float()
    if reward.shape != value.shape or reward.shape != next_value.shape:
        raise ValueError("reward, value, and next_value must share a shape")
    if reward.ndim != 3 or reward.shape[-1] != 1:
        raise ValueError(f"Expected shape [N, T, 1], got {tuple(reward.shape)}")
    terminated = terminated.to(dtype=torch.bool, device=reward.device)
    done = done.to(dtype=torch.bool, device=reward.device)
    if terminated.shape != reward.shape or done.shape != reward.shape:
        raise ValueError("terminated and done must match the reward shape")

    advantages = torch.zeros_like(reward)
    nonterminal = (~terminated).to(reward.dtype)
    not_done = (~done).to(reward.dtype)
    trace_decay = gamma * lam
    advantage = torch.zeros_like(reward[:, 0])
    for step in reversed(range(reward.shape[1])):
        bootstrap = next_value[:, step] * nonterminal[:, step]
        delta = reward[:, step] + gamma * bootstrap - value[:, step]
        advantage = delta + trace_decay * not_done[:, step] * advantage
        advantages[:, step] = advantage
    return advantages, advantages + value


def clip_bounds(clip_eps: float | tuple[float, float]) -> tuple[float, float]:
    if isinstance(clip_eps, (int, float)):
        lower = upper = float(clip_eps)
    else:
        if len(clip_eps) != 2:
            raise ValueError(f"clip_eps must be a scalar or a pair, got {clip_eps!r}")
        lower, upper = float(clip_eps[0]), float(clip_eps[1])
    if lower < 0.0 or upper < 0.0:
        raise ValueError(
            f"clip_eps values must be non-negative, got {(lower, upper)!r}"
        )
    return lower, upper
