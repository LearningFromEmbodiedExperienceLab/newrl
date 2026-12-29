"""Declared limits on what a reward term pays, and when.

A per-step maximum alone cannot tell a reward earned at every step from one
paid once per episode, yet their returns differ by the effective horizon.
Terms therefore declare their payment schedule, and each learner derives the
return bounds for its own discount.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from newrl.utils.nan_guard import PendingChecks, settle

if TYPE_CHECKING:
    from .groups import RewardGroup


def _check_gamma(gamma: float) -> None:
    if not 0 <= gamma < 1:
        raise ValueError(f"Return bounds need a discount in [0, 1), got {gamma}")


@dataclass(frozen=True)
class RewardBounds:
    """Bounds of one payment, including the term's weight, and how often a term pays.

    A payment is a step with a nonzero reward. ``max_payments`` limits them per
    episode; ``None`` is unlimited. ``min_interval`` is the fewest control steps
    from one payment to the next; one allows every step.

    ``low`` may be -inf. ``high`` must be finite once the term is bound to a scene.

    The value of a state depends on the payments still available, so the critic
    must observe whatever decides that: an already-paid flag, the remaining
    count, or the cooldown. This cannot be checked from the declaration.
    """

    low: float
    high: float
    max_payments: int | None = None
    min_interval: int = 1

    def __post_init__(self) -> None:
        if math.isnan(self.low) or math.isnan(self.high) or self.low > self.high:
            raise ValueError(f"Reward bounds need low <= high, got {(self.low, self.high)}")
        if self.max_payments is not None and self.max_payments < 1:
            raise ValueError("max_payments must be positive or None")
        if self.min_interval < 1:
            raise ValueError("min_interval must be at least one step")

    @property
    def every_step(self) -> bool:
        return self.max_payments is None and self.min_interval == 1

    @property
    def step(self) -> tuple[float, float]:
        """Bounds of the reward at any single step."""
        if self.every_step:
            return self.low, self.high
        return min(self.low, 0.0), max(self.high, 0.0)

    def discounted(self, gamma: float) -> tuple[float, float]:
        """Bounds of the discounted return from any state, zero included.

        The extreme return pays now and then as early and as often as allowed:
        ``(1 - gamma^(m N)) / (1 - gamma^m)`` payments for N payments m steps apart.
        """
        _check_gamma(gamma)
        spacing = gamma**self.min_interval
        payments = 1 / (1 - spacing)
        if self.max_payments is not None:
            payments *= 1 - spacing**self.max_payments
        return min(self.low, 0.0) * payments, max(self.high, 0.0) * payments


@dataclass(frozen=True)
class PotentialBounds:
    """Bounds of a shaping reward ``gamma * potential(next) - potential(now)``.

    ``low`` and ``high`` bound the weighted potential and must contain zero, its
    value once an episode ends. The discounted sum telescopes to the difference
    of two potentials, but only for a learner that uses the same ``gamma``.
    """

    low: float
    high: float
    gamma: float

    def __post_init__(self) -> None:
        if not self.low <= 0 <= self.high:
            raise ValueError(f"Potential bounds {(self.low, self.high)} must contain zero")
        if not 0 <= self.gamma <= 1:
            raise ValueError("Shaping discount must be in [0, 1]")

    @property
    def every_step(self) -> bool:
        return False

    @property
    def step(self) -> tuple[float, float]:
        """Bounds of the reward at any single step."""
        return self.gamma * self.low - self.high, self.gamma * self.high - self.low

    def discounted(self, gamma: float) -> tuple[float, float]:
        """Bounds of the discounted return from any state, zero included."""
        _check_gamma(gamma)
        if not math.isclose(gamma, self.gamma, rel_tol=1e-9):
            raise ValueError(
                f"The shaping reward uses discount {self.gamma} but the learner uses {gamma}; "
                "potential shaping preserves the task only when they match"
            )
        return self.low - self.high, self.high - self.low


class RewardBoundsError(RuntimeError):
    """Raised when a reward term pays more, or more often, than it declares."""


class PaymentGuard:
    """Check every reward of a batch of worlds against its term's declaration.

    Payments are counted per world. A world whose episode step does not
    continue from the last checked one starts a new count, which covers resets.
    A world restored to the middle of an episode counts from the restored state.
    """

    def __init__(self, rewards: Mapping[str, "RewardGroup"], num_envs: int, device: torch.device) -> None:
        self.names = [f"{group}/{name}" for group, terms in rewards.items() for name in terms.keys]
        self.declared = [term.bounds for group in rewards.values() for _, term in group.terms]
        self.groups = tuple(rewards)
        step = torch.tensor([bounds.step for bounds in self.declared], dtype=torch.float32, device=device)
        # Room for float32 rounding of the declared extremes.
        slack = 1e-5 + 1e-4 * step.nan_to_num(0.0, 0.0, 0.0).abs().amax(-1)
        self.low, self.high = step[:, 0] - slack, step[:, 1] + slack
        never = torch.iinfo(torch.long).max
        schedules = [(getattr(b, "max_payments", None) or never, getattr(b, "min_interval", 1)) for b in self.declared]
        self.max_payments, self.min_interval = torch.tensor(schedules, dtype=torch.long, device=device).unbind(-1)
        self.count = torch.zeros(num_envs, len(self.names), dtype=torch.long, device=device)
        # Steps since the last payment; an episode's first payment is always allowed.
        self.elapsed = torch.full_like(self.count, never // 2)
        self.last_step = torch.full((num_envs, 1), -1, dtype=torch.long, device=device)

    def forget(self, ids: torch.Tensor | slice = slice(None)) -> None:
        """Start new counts for worlds whose state was replaced."""
        self.last_step[ids] = -1

    @torch.no_grad()
    def check(self, successor: TensorDict, *, pending: PendingChecks | None = None) -> None:
        """Check one step output; every world must have advanced by one step."""
        reward = torch.cat([successor["reward", group] for group in self.groups], -1)
        step = successor["mdp_state", "episode_step"]
        continued = (step == self.last_step + 1) & (self.last_step >= 0)
        paid = reward != 0
        self.count = torch.where(continued, self.count, 0) + paid
        fresh = torch.iinfo(torch.long).max // 2
        self.elapsed = torch.where(continued, self.elapsed + 1, fresh)
        amount = (reward < self.low) | (reward > self.high)
        often = paid & (self.count > self.max_payments)
        soon = paid & (self.elapsed < self.min_interval)
        self.elapsed = torch.where(paid, 0, self.elapsed)
        self.last_step = torch.where(successor["done"], -1, step)
        settle(
            (amount | often | soon).any(),
            lambda: self._report(reward, step, (("amount", amount), ("payment count", often), ("payment interval", soon))),
            pending,
        )

    def _report(self, reward: torch.Tensor, step: torch.Tensor, broken: tuple[tuple[str, torch.Tensor], ...]) -> None:
        lines = ["Rewards broke their declared bounds:"]
        for index, name in enumerate(self.names):
            for kind, flags in broken:
                worlds = flags[:, index].nonzero().flatten()
                if worlds.numel():
                    world = int(worlds[0])
                    lines.append(
                        f"  {name}: {kind} in {worlds.numel()} worlds; world {world} paid "
                        f"{float(reward[world, index]):g} at step {int(step[world])}, declared {self.declared[index]}"
                    )
        lines.append("Fix the term's bounds. Disable this check with nan_guard=false.")
        raise RewardBoundsError("\n".join(lines))
