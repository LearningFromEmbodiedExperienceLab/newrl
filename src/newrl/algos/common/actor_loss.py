"""Actor losses for SAC-style learners with reparameterized Gaussian policies.

Every loss shares the entropy bonus and the bound penalties. They differ in how
the critic's action gradient moves the policy:

- ``PathwiseLoss`` follows the gradient, as in SAC.
- ``ActionRegressionLoss`` regresses the sampled actions onto targets a fixed
  distance along it.
"""

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, NamedTuple, Protocol, override

import torch

from .modules import clip_to_median_norm, std_ceiling_penalty
from .policy_evaluation import CRITIC_AGGREGATIONS, CriticAggregation, aggregate_critics


class ActorLossConfig(Protocol):
    """Learner config fields that select and parameterize the actor loss."""

    soft_bound: float
    max_std: float
    num_critics: int
    policy_q_aggregation: CriticAggregation
    action_grad_clip: float
    critic_agreement: bool
    actor_epochs: int
    actor_target_step: float


class CriticFeedback(NamedTuple):
    """The critic's response to one batch of sampled actions."""

    action: torch.Tensor  # [batch, action_dim]
    value: torch.Tensor  # [batch, 1], reduced over critics and summed over heads
    gradient: torch.Tensor  # dvalue/daction per sample, after gating and clipping


class ActorLossOutput(NamedTuple):
    loss: torch.Tensor
    log_prob: torch.Tensor
    entropy: torch.Tensor
    action: torch.Tensor
    feedback: CriticFeedback


@dataclass(frozen=True)
class ActorLoss(ABC):
    """Entropy bonus and bound penalties plus the subclass's ``critic_term``.

    Not an ``nn.Module``: it owns no parameters.
    """

    soft_bound: float
    max_std: float
    entropy_scale: float
    num_critics: int
    aggregation: CriticAggregation
    grad_clip: float
    agreement: bool

    # Whether later steps on the same batch keep the first step's feedback.
    reuses_feedback: ClassVar[bool]

    @abstractmethod
    def critic_term(self, action: torch.Tensor, feedback: CriticFeedback) -> torch.Tensor:
        """Return the ``[batch, 1]`` loss that improves ``action`` according to the critic."""

    def __call__(
        self, mean: torch.Tensor, std: torch.Tensor, noise: torch.Tensor, alpha: torch.Tensor,
        critic_values: Callable[[torch.Tensor], torch.Tensor], feedback: CriticFeedback | None = None,
    ) -> ActorLossOutput:
        """Evaluate the loss, querying ``critic_values`` unless earlier ``feedback`` is given."""
        policy = torch.distributions.Normal(mean, std, validate_args=False)
        action = mean + std * noise
        log_prob = policy.log_prob(action).sum(-1, keepdim=True)
        if feedback is None:
            feedback = self.query_critic(action.detach(), critic_values)
        loss = (
            alpha * log_prob * self.entropy_scale
            + self.critic_term(action, feedback)
            + 0.01 * (mean / self.soft_bound).pow(6).sum(-1, keepdim=True)
            + std_ceiling_penalty(std, self.max_std)
        ).mean()
        entropy = policy.entropy().sum(-1).mean()
        return ActorLossOutput(loss, log_prob.detach(), entropy.detach(), action.detach(), feedback)

    def aggregate(self, values: torch.Tensor) -> torch.Tensor:
        """Reduce ``[..., critics, heads]`` values to the ``[..., heads]`` the policy improves."""
        return aggregate_critics(values, self.aggregation)

    def query_critic(
        self, action: torch.Tensor, critic_values: Callable[[torch.Tensor], torch.Tensor],
    ) -> CriticFeedback:
        """Differentiate the aggregated value in ``action``, then gate by agreement and clip.

        ``critic_values`` returns ``[batch, critics, heads]`` in the actor's units.
        With ``agreement``, it receives one action copy per critic,
        ``[critics, batch, action_dim]``, so each critic gets its own gradient.
        """
        def total(sample: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            value = self.aggregate(critic_values(sample)).sum(-1, keepdim=True)
            return value.sum(), value

        sample = action.expand(self.num_critics, *action.shape) if self.agreement else action
        gradient, (_, value) = torch.func.grad_and_value(total, has_aux=True)(sample)
        gradient = gradient.detach()
        if self.agreement:
            gradient = gate_by_agreement(gradient)
        if self.grad_clip:
            gradient = clip_to_median_norm(gradient, self.grad_clip)
        return CriticFeedback(action, value.detach(), gradient)


@dataclass(frozen=True)
class PathwiseLoss(ActorLoss):
    """SAC's loss: ascend the critic's value through the sampled action."""

    reuses_feedback: ClassVar[bool] = False

    @override
    def critic_term(self, action: torch.Tensor, feedback: CriticFeedback) -> torch.Tensor:
        # Equals -value, with the gated and clipped gradient in place of the critic's own.
        shift = action - feedback.action
        return -feedback.value - (feedback.gradient * shift).sum(-1, keepdim=True)


@dataclass(frozen=True)
class ActionRegressionLoss(ActorLoss):
    """Regress sampled actions onto targets an RMS distance ``target_step`` along the critic's gradient."""

    target_step: float

    reuses_feedback: ClassVar[bool] = True

    @override
    def critic_term(self, action: torch.Tensor, feedback: CriticFeedback) -> torch.Tensor:
        gradient = feedback.gradient
        # Rows without gradient keep their action as the target and do not count toward the RMS.
        rows = (gradient != 0).any(-1).sum().clamp_min(1)
        rms = (gradient.square().sum() / (rows * gradient.shape[-1])).sqrt()
        target = feedback.action + self.target_step * gradient / rms.clamp_min(1e-20)
        # This weight makes the first step's gradient equal PathwiseLoss's, which keeps alpha's meaning.
        weight = rms / self.target_step
        return 0.5 * weight * (action - target).square().sum(-1, keepdim=True)


def gate_by_agreement(gradients: torch.Tensor) -> torch.Tensor:
    """Sum ``[critics, batch, action_dim]`` gradients, scaling each row by the critics' agreement.

    Agreement is the mean cosine similarity over critic pairs. Rows where it is negative are dropped.
    """
    copies = len(gradients)
    units = gradients / gradients.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    # |sum of units|^2 holds every ordered pair plus one per critic.
    cosine = (units.sum(0).square().sum(-1, keepdim=True) - copies) / (copies * (copies - 1))
    return gradients.sum(0) * cosine.clamp_min(0)


def validate_actor_loss(cfg: ActorLossConfig) -> None:
    if cfg.policy_q_aggregation not in CRITIC_AGGREGATIONS:
        raise ValueError("policy_q_aggregation must be min or mean")
    if not 0 <= cfg.action_grad_clip < math.inf:
        raise ValueError("action_grad_clip must be finite and nonnegative")
    if cfg.critic_agreement and (cfg.num_critics < 2 or cfg.policy_q_aggregation != "mean"):
        raise ValueError("critic_agreement requires at least two critics and policy_q_aggregation=mean")
    if cfg.actor_epochs < 1:
        raise ValueError("actor_epochs must be positive")
    if not 0 <= cfg.actor_target_step < math.inf:
        raise ValueError("actor_target_step must be finite and nonnegative")
    if cfg.actor_target_step and cfg.actor_epochs == 1:
        raise ValueError("actor_target_step needs actor_epochs above one; the first step equals the plain update")


def build_actor_loss(cfg: ActorLossConfig, entropy_scale: float) -> ActorLoss:
    shared = dict(
        soft_bound=cfg.soft_bound, max_std=cfg.max_std, entropy_scale=entropy_scale,
        num_critics=cfg.num_critics, aggregation=cfg.policy_q_aggregation,
        grad_clip=cfg.action_grad_clip, agreement=cfg.critic_agreement,
    )
    if cfg.actor_target_step:
        return ActionRegressionLoss(**shared, target_step=cfg.actor_target_step)
    return PathwiseLoss(**shared)
