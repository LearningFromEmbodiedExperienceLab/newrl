"""Conversions between raw rewards, critic units and the actor's units."""

import math
from collections.abc import Mapping, Sequence

import torch

from .normalization import RewardNormalization


class RewardUnits:
    """Scales one critic head per reward group plus a final head for the soft entropy bonus.

    ``return_bounds`` gives each group's discounted raw return, zero
    (termination) included. Without them, rewards are at most one per step.

    Not an ``nn.Module``: the learner registers ``return_norm`` and
    ``value_norm``, so their statistics stay at the top level of its state dict.
    """

    def __init__(
        self, groups: Sequence[str], return_bounds: Sequence[tuple[float, float]] | None, gamma: float, *,
        normalize_reward: bool, normalize_policy_value: bool, device: torch.device | str,
    ) -> None:
        self.groups, self.gamma, self.device = tuple(groups), gamma, device
        self.horizon = 1 / (1 - gamma)
        if return_bounds is None:
            return_bounds = ((-math.inf, self.horizon),) * len(self.groups)
        if len(return_bounds) != len(self.groups):
            raise ValueError("Return bounds must match reward groups")
        if not all(low <= 0 <= high < math.inf for low, high in return_bounds):
            raise ValueError("Return bounds must contain zero and have a finite upper end")
        # Bounds of every head in critic units (see divisor). The entropy head adapts at both ends.
        self.critic_bounds = [
            *((low / self.horizon, high / self.horizon) for low, high in return_bounds), (-math.inf, math.inf),
        ]
        # One vectorized normalizer with a column per reward group.
        self.return_norm = RewardNormalization(
            gamma, tuple(high or self.horizon for _, high in return_bounds),
        ) if normalize_reward else None
        # One column for the summed reward of all groups, so groups keep their true weights.
        self.value_norm = RewardNormalization(
            gamma, sum(high for _, high in return_bounds) or self.horizon,
        ) if normalize_policy_value else None

    def group_rewards(self, reward: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Raw reward of each group, ``[..., groups]``."""
        return torch.cat([reward[name].sum(-1, keepdim=True) for name in self.groups], -1)

    def critic_rewards(self, reward: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Reward of each head in critic units, ``[..., groups + 1]``."""
        scaled = self.group_rewards(reward) / self.divisor()
        # The entropy head earns no reward; it accumulates only the bootstrapped bonus.
        return torch.cat((scaled, torch.zeros_like(scaled[..., :1])), -1)

    def divisor(self) -> torch.Tensor:
        """Per-group divisor D mapping raw rewards to critic units: r_critic = r_raw / D.

        By default D = 1 / (1 - gamma), the effective-horizon scaling: values are
        discounted averages of raw reward per step. Categorical supports anchor at
        the reward group's declared return bounds in the same units. With
        normalize_reward (scalar critics only), D is the running std of
        discounted real returns. The actor converts every task head back with
        Q * D * (1 - gamma), as do the logged values.
        """
        if self.return_norm is None:
            return torch.full((len(self.groups),), self.horizon, device=self.device)
        return self.return_norm.scale()

    def actor_scale(self) -> torch.Tensor:
        """Per-head factors converting critic values to the actor's units.

        Task heads first become raw reward per step times 1 - gamma,
        Q * D * (1 - gamma), so every reward group keeps its true weight.

        SAC's improvement step projects the policy onto exp(Q / alpha). Near an
        optimum where Q is locally quadratic with curvature H, the projection's
        Gaussian has variance alpha / H. Both are in reward units, so a reward
        scale that alpha does not follow moves the exploration noise. With
        normalize_policy_value, task values are further divided by S (1 - gamma),
        where S is the running std of the discounted total raw return. The
        actor then maximizes soft returns of the reward r / S, and alpha is
        dimensionless, like PPO's entropy coefficient on normalized advantages.
        S deliberately ignores the policy's noise: dividing by the advantage
        scale, about sigma^2 H, would cancel the curvature and leave sigma with no
        fixed point. The entropy head accumulates alpha-weighted bonuses, which
        already are in alpha's units, and keeps factor one.
        """
        scale = self.divisor() * (1 - self.gamma)
        if self.value_norm is not None:
            scale = scale / (self.value_norm.scale() * (1 - self.gamma))
        return torch.cat((scale, scale.new_ones(1)))

    @torch.no_grad()
    def update(self, reward: Mapping[str, torch.Tensor], done: torch.Tensor) -> None:
        """Track one step of raw rewards ``[worlds, terms]`` per group and ``done`` ``[worlds, 1]``."""
        if self.return_norm is None and self.value_norm is None:
            return
        rewards, done = self.group_rewards(reward).unsqueeze(1), done.unsqueeze(1)
        if self.return_norm is not None:
            self.return_norm.update(rewards, done)
        if self.value_norm is not None:
            self.value_norm.update(rewards.sum(-1, keepdim=True), done)
