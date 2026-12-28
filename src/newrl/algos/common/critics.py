"""Ensemble critics with one value head per reward group.

- ``ScalarCritic`` regresses expected values with a squared error.
- ``ClassificationCritic`` fits HL-Gauss histograms of scalar targets.
- ``C51Critic`` fits the projected distribution of the Bellman target.
- ``QuantileCritic`` fits return quantiles and needs no support.

The first two also ``project`` arbitrary scalar targets, such as multi-step
traces. C51 has no counterpart because it needs a target distribution.
Categorical critics take their ``[heads, atoms]`` support as an argument, since
it moves during training.
"""

import math
from abc import ABC, abstractmethod
from typing import Literal, NamedTuple, Protocol, override

import torch
from torch import nn

from .modules import BodyArchitecture, ResidualNorm, build_body
from .policy_evaluation import CriticAggregation, aggregate_critics
from .support import clipped_mass


class CriticConfig(Protocol):
    """Learner config fields that select and parameterize the critic."""

    critic: Literal["scalar", "c51", "classification", "quantile"]
    num_critics: int
    target_q_aggregation: CriticAggregation
    num_atoms: int
    sigma_ratio: float
    critic_architecture: BodyArchitecture
    critic_hidden: tuple[int, ...]
    residual_norm: ResidualNorm


class BellmanTarget(NamedTuple):
    loss_target: torch.Tensor  # what ``Critic.loss`` takes
    scalar: torch.Tensor  # expected target, [batch, heads]
    clipped: torch.Tensor | None  # ``clipped_mass`` of the projection, None without a support


class Critic(nn.Module, ABC):
    """Independent networks predicting ``[..., critics, heads, atoms]``."""

    def __init__(self, cfg: CriticConfig, obs_dim: int, action_dim: int, heads: int, atoms: int) -> None:
        super().__init__()
        self.heads, self.atoms, self.num_critics = heads, atoms, cfg.num_critics
        self.target_aggregation = cfg.target_q_aggregation
        self.nets = nn.ModuleList([
            nn.Sequential(build_body(obs_dim + action_dim, cfg.critic_hidden, cfg.critic_architecture,
                                     residual_norm=cfg.residual_norm),
                          nn.Linear(cfg.critic_hidden[-1], heads * atoms))
            for _ in range(cfg.num_critics)
        ])
        for net in self.nets:
            net[-1].weight._non_muon = True
            if cfg.critic_architecture != "mlp":
                nn.init.orthogonal_(net[-1].weight)
                nn.init.zeros_(net[-1].bias)

    @override
    def forward(self, obs: torch.Tensor, action: torch.Tensor, *, per_critic: bool = False) -> torch.Tensor:
        """Evaluate every critic. With ``per_critic`` the action's first dimension holds one copy per critic."""
        if per_critic:
            inputs = [torch.cat((obs, copy), dim=-1) for copy in action.unbind(0)]
        else:
            inputs = [torch.cat((obs, action), dim=-1)] * self.num_critics
        return torch.stack([
            net(x).reshape(*x.shape[:-1], self.heads, self.atoms)
            for net, x in zip(self.nets, inputs, strict=True)
        ], dim=-3)

    @abstractmethod
    def values(self, predictions: torch.Tensor, support: torch.Tensor | None) -> torch.Tensor:
        """Expected values ``[..., critics, heads]``."""

    @abstractmethod
    def target(
        self, predictions: torch.Tensor, reward: torch.Tensor, discount: torch.Tensor,
        support: torch.Tensor | None,
    ) -> BellmanTarget:
        """Back up successor ``predictions`` by ``[batch, heads]`` rewards and ``[batch, 1]`` discounts."""

    @abstractmethod
    def loss(self, predictions: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Per-row loss ``[batch]``, summed over critics and heads."""

    def backup(
        self, values: torch.Tensor, reward: torch.Tensor, discount: torch.Tensor,
    ) -> torch.Tensor:
        """Scalar Bellman target ``[batch, heads]`` from the ensemble's successor values."""
        return reward + discount * aggregate_critics(values, self.target_aggregation)

    def head_norms(self, names: tuple[str, ...], prefix: str, *, gradient: bool = False) -> dict[str, torch.Tensor]:
        """Norm of each head's output weights or their gradients, averaged over critics."""
        norms = []
        for net in self.nets:
            weight, bias = net[-1].weight, net[-1].bias
            if gradient:
                weight, bias = weight.grad, bias.grad
            weight, bias = weight.reshape(self.heads, self.atoms, -1), bias.reshape(self.heads, self.atoms)
            norms.append(torch.sqrt(weight.square().sum(-1).sum(-1) + bias.square().sum(-1)))
        return {f"{prefix}/{name}": norm for name, norm in zip(names, torch.stack(norms).mean(0), strict=True)}

    def weight_norms(self, names: tuple[str, ...]) -> dict[str, torch.Tensor]:
        """Global parameter norm and the norm of each head's output weights."""
        total = torch.zeros((), device=self.nets[0][-1].weight.device)
        for parameter in self.parameters():
            total = total + parameter.square().sum()
        return {"critic/weight_norm": total.sqrt(), **self.head_norms(names, "critic/weight_norm")}


class ScalarCritic(Critic):
    def __init__(self, cfg: CriticConfig, obs_dim: int, action_dim: int, heads: int) -> None:
        super().__init__(cfg, obs_dim, action_dim, heads, atoms=1)

    @override
    def values(self, predictions: torch.Tensor, support: torch.Tensor | None) -> torch.Tensor:
        return predictions.squeeze(-1)

    def project(self, scalar: torch.Tensor, support: torch.Tensor | None) -> torch.Tensor:
        """Loss target for scalar values ``[..., heads]``: the values themselves."""
        return scalar

    @override
    def target(
        self, predictions: torch.Tensor, reward: torch.Tensor, discount: torch.Tensor,
        support: torch.Tensor | None,
    ) -> BellmanTarget:
        scalar = self.backup(self.values(predictions, support), reward, discount)
        return BellmanTarget(scalar, scalar, None)

    @override
    def loss(self, predictions: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (predictions.squeeze(-1) - target.unsqueeze(-2)).square().sum((-1, -2))


class CategoricalCritic(Critic):
    """Predicts logits over the support and fits target distributions by cross-entropy."""

    def __init__(self, cfg: CriticConfig, obs_dim: int, action_dim: int, heads: int) -> None:
        super().__init__(cfg, obs_dim, action_dim, heads, atoms=cfg.num_atoms)

    @override
    def values(self, predictions: torch.Tensor, support: torch.Tensor | None) -> torch.Tensor:
        return (predictions.softmax(-1) * support).sum(-1)

    @override
    def loss(self, predictions: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return -(target.unsqueeze(-3) * predictions.log_softmax(-1)).sum((-1, -2, -3))


class ClassificationCritic(CategoricalCritic):
    def __init__(self, cfg: CriticConfig, obs_dim: int, action_dim: int, heads: int) -> None:
        super().__init__(cfg, obs_dim, action_dim, heads)
        self.sigma_ratio = cfg.sigma_ratio

    def project(self, scalar: torch.Tensor, support: torch.Tensor | None) -> torch.Tensor:
        """HL-Gauss histograms of scalar values ``[..., heads]``."""
        low, high = support[:, :1], support[:, -1:]
        spacing = support[:, 1:2] - low
        sigma = spacing * self.sigma_ratio * math.sqrt(2)
        center = scalar.unsqueeze(-1).clamp(low, high)
        upper = torch.erf((support + spacing / 2 - center) / sigma)
        lower = torch.erf((support - spacing / 2 - center) / sigma)
        probs = (upper - lower).clamp_min(0)
        return probs / probs.sum(-1, keepdim=True).clamp_min(1e-8)

    @override
    def target(
        self, predictions: torch.Tensor, reward: torch.Tensor, discount: torch.Tensor,
        support: torch.Tensor | None,
    ) -> BellmanTarget:
        scalar = self.backup(self.values(predictions, support), reward, discount)
        clipped = clipped_mass(scalar.unsqueeze(-1), torch.ones_like(scalar).unsqueeze(-1), support)
        return BellmanTarget(self.project(scalar, support), scalar, clipped)


class C51Critic(CategoricalCritic):
    @override
    def target(
        self, predictions: torch.Tensor, reward: torch.Tensor, discount: torch.Tensor,
        support: torch.Tensor | None,
    ) -> BellmanTarget:
        values = self.values(predictions, support)
        if self.target_aggregation == "min":
            # Project the distribution of the critic with the smallest mean.
            indices = values.argmin(dim=-2)
            selected = predictions.gather(
                -3, indices.unsqueeze(-2).unsqueeze(-1).expand(-1, 1, -1, self.atoms)
            ).squeeze(-3).softmax(-1)
        else:
            # The equal-weight mixture has the ensemble's mean value.
            selected = predictions.softmax(-1).mean(-3)
        low, high = support[:, :1], support[:, -1:]
        spacing = support[:, 1:2] - low
        moved = reward.unsqueeze(-1) + discount.unsqueeze(-1) * support
        locations = (moved.clamp(low, high) - low) / spacing
        lower = locations.floor().long().clamp(0, self.atoms - 1)
        upper = (lower + 1).clamp(max=self.atoms - 1)
        fraction = locations - lower
        target = torch.zeros_like(selected)
        target.scatter_add_(-1, lower, selected * (1 - fraction))
        target.scatter_add_(-1, upper, selected * fraction)
        return BellmanTarget(target, self.backup(values, reward, discount), clipped_mass(moved, selected, support))


class QuantileCritic(Critic):
    """Predicts ``num_atoms`` return quantiles at fixed midpoint levels (QR-DQN).

    The loss is the plain quantile regression loss. The usual Huber version adds
    a threshold in value units, which would tie the critic to the reward scale.
    Quantiles may cross; the expected value is their mean either way.
    """

    def __init__(self, cfg: CriticConfig, obs_dim: int, action_dim: int, heads: int) -> None:
        super().__init__(cfg, obs_dim, action_dim, heads, atoms=cfg.num_atoms)
        self.register_buffer("levels", (torch.arange(self.atoms) + 0.5) / self.atoms, persistent=False)

    @override
    def values(self, predictions: torch.Tensor, support: torch.Tensor | None) -> torch.Tensor:
        return predictions.mean(-1)

    @override
    def target(
        self, predictions: torch.Tensor, reward: torch.Tensor, discount: torch.Tensor,
        support: torch.Tensor | None,
    ) -> BellmanTarget:
        values = self.values(predictions, support)
        if self.target_aggregation == "min":
            # Back up the quantiles of the critic with the smallest mean.
            indices = values.argmin(dim=-2)
            selected = predictions.gather(
                -3, indices.unsqueeze(-2).unsqueeze(-1).expand(-1, 1, -1, self.atoms)
            ).squeeze(-3)
        else:
            # Pooling every critic's quantiles gives their equal-weight mixture.
            selected = predictions.transpose(-3, -2).flatten(-2)
        target = reward.unsqueeze(-1) + discount.unsqueeze(-1) * selected
        return BellmanTarget(target, self.backup(values, reward, discount), None)

    @override
    def loss(self, predictions: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # [batch, critics, heads, predicted quantiles, target samples]
        error = target[:, None, :, None, :] - predictions.unsqueeze(-1)
        levels = self.levels.unsqueeze(-1)
        return torch.maximum(levels * error, (levels - 1) * error).mean(-1).sum((-1, -2, -3))


CRITICS = {
    "scalar": ScalarCritic, "classification": ClassificationCritic, "c51": C51Critic,
    "quantile": QuantileCritic,
}


def build_critic(cfg: CriticConfig, obs_dim: int, action_dim: int, heads: int) -> Critic:
    return CRITICS[cfg.critic](cfg, obs_dim, action_dim, heads)
