"""Online soft actor-critic with per-reward-group ensemble critics."""

import copy
import math
from dataclasses import dataclass
from functools import partial
from typing import override, ClassVar, Literal, TYPE_CHECKING

import torch
from tensordict import TensorDict
from torch import nn

from newrl.algos.common.batch import group_width, stack_groups
from newrl.algos.common.capture import CapturedUpdate
from newrl.algos.common.noise import ColoredNoise, ColoredNoiseConfig
from newrl.algos.common.modules import (
    BODY_ARCHITECTURES, RESIDUAL_NORMS, BodyArchitecture, ResidualNorm, build_body, floored_log_std,
    clip_gradient_to_median, gate_gradient_by_agreement, hold_out_net, std_ceiling_penalty,
)
from newrl.algos.common.normalization import EmpiricalNormalization, RewardNormalization
from newrl.algos.common.optimizer import build_optimizer
from newrl.algos.common.policy_evaluation import (
    CRITIC_AGGREGATIONS, CriticAggregation, aggregate_critics, n_step_return,
)
from newrl.core.hindsight import Hindsight
from newrl.core.learners import CollectionStats
from newrl.algos.rollout import EpisodeStats, collect_rollout
from newrl.algos.common.prior import load_prior, prior_advantages
from newrl.algos.common.replay import (
    ReplayBuffer, ReplaySymmetry, compact_observations, make_hindsight, replay_value_means, sample_replay_batches,
)
from newrl.algos.common.support import ValueSupport, clipped_mass
from newrl.utils.config import cs
from newrl.utils.distributed import average_gradients

if TYPE_CHECKING:
    from newrl.core.env import StatefulEnvironment


@dataclass
class SACConfig:
    algo_id: ClassVar[str] = "sac"
    name: str = "sac"
    update_every: int = 4
    warmup_steps: int = 200
    buffer_steps: int = 2000
    batch_size: int = 2048
    n_steps: int = 3
    utd_ratio: int = 4
    gamma: float = 0.99
    lr: float = 5e-4
    muon: bool = True
    capture_update: bool = True
    compile_update: bool = True
    amp: str | None = "bf16"
    # Temperature control: "adam" runs SAC v2's dual update on log alpha with Adam
    # (alpha_lr); "log_proportional" steps log alpha by -alpha_gain times the
    # per-dimension entropy gap after each actor update, independent of alpha's scale.
    entropy_strategy: Literal["adam", "log_proportional"] = "adam"
    alpha_lr: float = 2e-4
    alpha_gain: float = 0.01
    # alpha weighs entropy against task values. With normalize_policy_value it is
    # dimensionless; otherwise it is in raw reward per step times 1 - gamma.
    alpha_init: float = 0.05
    target_entropy_sigma: float = 0.15
    tau_actor: float = 0.02
    tau_critic: float = 0.02
    target_action_noise: float = 0.01
    soft_bound: float = 2 * math.pi
    # Policy std bounds: a smooth floor at min_std and a soft quadratic wall above
    # max_std. init_std=None starts every dimension at max_std, so early replay
    # spans a wide action range before the critic shapes the policy.
    min_std: float = 1e-3
    max_std: float = 1.0
    init_std: float | None = None
    max_grad_norm: float = 1.0
    # Cap each sample's critic gradient in the actor's action at this multiple of the batch median norm. Zero disables it.
    action_grad_clip: float = 0.0
    # Scale each sample's critic gradient in the actor's action by the critics' cosine agreement on its direction.
    critic_agreement: bool = False
    critic: Literal["scalar", "c51", "classification"] = "c51"
    num_critics: int = 2
    # Ensemble reduction for Bellman targets and for the actor objective.
    target_q_aggregation: CriticAggregation = "min"
    policy_q_aggregation: CriticAggregation = "mean"
    # Critic differentiated by the actor loss: the live critic, or its Polyak-averaged target.
    policy_q_source: Literal["online", "target"] = "online"
    num_atoms: int = 101
    # Uniform categorical support per head, in raw reward per step (see _reward_divisor).
    # Task heads anchor finite reward-group bounds; other ends track Bellman targets.
    # The support extends support_margin core widths beyond each end.
    support_margin: float = 0.02
    # Adaptive ends follow this lower (and 1 - this upper) quantile of the targets.
    support_quantile: float = 0.01
    # Per-update rates toward the quantile when widening and when narrowing the support.
    support_expand_rate: float = 0.5
    support_shrink_rate: float = 0.001
    # Initial distance from an adaptive end to the opposite end, or to zero when both adapt.
    support_initial_span: float = 1.0
    sigma_ratio: float = 0.75
    actor_architecture: BodyArchitecture = "mlp"
    critic_architecture: BodyArchitecture = "mlp"
    residual_norm: ResidualNorm = "rms"
    actor_hidden: tuple[int, ...] = (384, 384)
    critic_hidden: tuple[int, ...] = (512, 512)
    # Scale scalar-critic rewards by the running return std. Categorical critics
    # use fixed units so their anchored supports stay put.
    normalize_reward: bool = False
    # Divide the actor's task values by the running std of the discounted total
    # return, which makes alpha dimensionless (see _value_scale).
    normalize_policy_value: bool = True
    symmetry_augmentation: bool = False
    policy_obs_keys: tuple[str, ...] = ("proprio", "privileged", "command")
    critic_obs_keys: tuple[str, ...] = ("proprio", "privileged", "command")
    prior_data: str | None = None
    prior_data_ratio: float = 0.4
    # Probability of attempting hindsight relabeling within the online portion.
    her_ratio: float = 0.0
    prior_reset_probability: float = 0.0
    prior_fraction: float = 1.0
    prior_fraction_seed: int = 0
    # Temporally correlated exploration noise in place of i.i.d. Gaussian noise,
    # e.g. algo.noise=pink. None keeps i.i.d. noise.
    noise: ColoredNoiseConfig | None = None

    def __post_init__(self) -> None:
        if min(self.update_every, self.warmup_steps, self.buffer_steps, self.batch_size,
               self.n_steps, self.utd_ratio, self.num_critics) < 1:
            raise ValueError("SAC sizes and update counts must be positive")
        if self.n_steps > self.buffer_steps:
            raise ValueError("n_steps cannot exceed buffer_steps")
        if self.critic not in ("scalar", "c51", "classification"):
            raise ValueError("Unknown SAC critic")
        if self.policy_q_source not in ("online", "target"):
            raise ValueError(f"{self.algo_id} policy_q_source must be online or target")
        if {self.target_q_aggregation, self.policy_q_aggregation} - set(CRITIC_AGGREGATIONS):
            raise ValueError("SAC critic aggregation must be min or mean")
        if (self.num_atoms < 3 or self.sigma_ratio <= 0 or self.support_margin < 0
                or not 0 <= self.support_quantile < 0.5 or self.support_initial_span <= 0
                or not 0 < self.support_shrink_rate <= self.support_expand_rate <= 1):
            raise ValueError("Invalid categorical critic support")
        if self.normalize_reward and self.critic != "scalar":
            raise ValueError("normalize_reward applies to the scalar critic only")
        if not 0 <= self.gamma < 1 or not 0 < self.tau_actor <= 1 or not 0 < self.tau_critic <= 1:
            raise ValueError("Invalid SAC discount or target update rate")
        if self.entropy_strategy not in ("adam", "log_proportional"):
            raise ValueError(f"{self.algo_id} entropy_strategy must be adam or log_proportional")
        if min(self.lr, self.alpha_lr, self.alpha_gain, self.alpha_init, self.target_entropy_sigma,
               self.soft_bound, self.max_grad_norm) <= 0 or self.target_action_noise < 0:
            raise ValueError("Invalid SAC optimization parameter")
        if not 0 <= self.action_grad_clip < math.inf:
            raise ValueError("action_grad_clip must be finite and nonnegative")
        if self.critic_agreement and (self.num_critics < 2 or self.policy_q_aggregation != "mean"):
            raise ValueError("critic_agreement requires at least two critics and policy_q_aggregation=mean")
        init_std = self.max_std if self.init_std is None else self.init_std
        if not 0 < self.min_std < init_std <= self.max_std:
            raise ValueError(f"{self.algo_id} requires 0 < min_std < init_std <= max_std")
        for architecture, hidden in ((self.actor_architecture, self.actor_hidden),
                                     (self.critic_architecture, self.critic_hidden)):
            if architecture not in BODY_ARCHITECTURES:
                raise ValueError("Unknown SAC network architecture")
            if not hidden or min(hidden) < 1:
                raise ValueError("SAC networks require positive hidden widths")
            if architecture == "residual" and len(set(hidden)) != 1:
                raise ValueError("Residual SAC hidden widths must be equal")
        if self.residual_norm not in RESIDUAL_NORMS:
            raise ValueError("Unknown SAC residual norm")
        if self.amp is None:
            self.amp = "none"
        if self.amp not in ("none", "bf16"):
            raise ValueError("SAC amp must be 'none' or 'bf16'")
        if not 0 <= self.prior_data_ratio <= 1 or not 0 < self.prior_fraction <= 1:
            raise ValueError("Invalid prior sampling ratio or fraction")
        if not 0 <= self.her_ratio <= 1:
            raise ValueError("her_ratio must be between zero and one")
        if self.her_ratio and self.prior_data and self.prior_data_ratio == 1:
            raise ValueError("Hindsight replay requires online samples")
        if not 0 <= self.prior_reset_probability <= 1:
            raise ValueError("prior_reset_probability must be between zero and one")

    def build(self, env: "StatefulEnvironment") -> "SAC":
        groups = tuple(env.mdp.rewards)
        if not groups:
            raise ValueError("SAC requires at least one reward group")
        return SAC(
            self, group_width(env.mdp, self.policy_obs_keys),
            group_width(env.mdp, self.critic_obs_keys), env.action_dim, groups,
            env.num_envs, tuple(env.mdp.rewards[name].discounted_bounds(self.gamma) for name in groups),
            device=env.device,
        )


cs.store(SACConfig.algo_id, SACConfig(), group="algo")
cs.store("sac_agree_clip", SACConfig(name="sac_agree_clip", action_grad_clip=3.0, critic_agreement=True), group="algo")


class Actor(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: tuple[int, ...],
                 architecture: BodyArchitecture = "mlp", residual_norm: ResidualNorm = "rms", *,
                 min_std: float, init_std: float) -> None:
        super().__init__()
        self.min_std, self.init_std = min_std, init_std
        # AA's actor input projection keeps the default initialization.
        self.body = build_body(obs_dim, hidden, architecture, residual_norm=residual_norm, orthogonal_input=False)
        self.head = nn.Linear(hidden[-1], 2 * action_dim)
        self.head.weight._non_muon = True
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @override
    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, raw = self.head(self.body(obs)).chunk(2, dim=-1)
        return mean, floored_log_std(raw, self.min_std, self.init_std).exp().to(mean.dtype)

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mean, std = self(obs)
        return torch.distributions.Normal(mean, std, validate_args=False)


class Critic(nn.Module):
    def __init__(self, cfg: SACConfig, obs_dim: int, action_dim: int, groups: int) -> None:
        super().__init__()
        self.kind, self.groups, self.num_critics = cfg.critic, groups, cfg.num_critics
        self.atoms = 1 if cfg.critic == "scalar" else cfg.num_atoms
        self.sigma_ratio = cfg.sigma_ratio
        self.target_aggregation = cfg.target_q_aggregation
        self.nets = nn.ModuleList([
            nn.Sequential(build_body(obs_dim + action_dim, cfg.critic_hidden, cfg.critic_architecture,
                                     residual_norm=cfg.residual_norm),
                          nn.Linear(cfg.critic_hidden[-1], groups * self.atoms))
            for _ in range(cfg.num_critics)
        ])
        for net in self.nets:
            net[-1].weight._non_muon = True
            if cfg.critic_architecture == "residual":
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
            net(x).reshape(*x.shape[:-1], self.groups, self.atoms)
            for net, x in zip(self.nets, inputs, strict=True)
        ], dim=-3)

    def values(self, predictions: torch.Tensor, support: torch.Tensor | None) -> torch.Tensor:
        """Expected values; categorical critics take the ``[heads, atoms]`` support."""
        if self.kind == "scalar":
            return predictions.squeeze(-1)
        return (predictions.softmax(-1) * support).sum(-1)

    def target(
        self, predictions: torch.Tensor, reward: torch.Tensor, discount: torch.Tensor,
        support: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return the loss target, the scalar Bellman target ``[batch, heads]`` and its ``clipped_mass``."""
        values = self.values(predictions, support)
        scalar = reward + discount * aggregate_critics(values, self.target_aggregation)
        if self.kind == "scalar":
            return scalar, scalar, None
        low, high = support[:, :1], support[:, -1:]
        spacing = support[:, 1:2] - low
        if self.kind == "classification":
            sigma = spacing * self.sigma_ratio * math.sqrt(2)
            center = scalar.unsqueeze(-1).clamp(low, high)
            upper = torch.erf((support + spacing / 2 - center) / sigma)
            lower = torch.erf((support - spacing / 2 - center) / sigma)
            probs = (upper - lower).clamp_min(0)
            return probs / probs.sum(-1, keepdim=True).clamp_min(1e-8), scalar, clipped_mass(
                scalar.unsqueeze(-1), torch.ones_like(scalar).unsqueeze(-1), support,
            )

        if self.target_aggregation == "min":
            # Project the distribution of the critic with the smallest mean.
            indices = values.argmin(dim=-2)
            selected = predictions.gather(
                -3, indices.unsqueeze(-2).unsqueeze(-1).expand(-1, 1, -1, self.atoms)
            ).squeeze(-3).softmax(-1)
        else:
            # The equal-weight mixture has the ensemble's mean value.
            selected = predictions.softmax(-1).mean(-3)
        moved = reward.unsqueeze(-1) + discount.unsqueeze(-1) * support
        locations = (moved.clamp(low, high) - low) / spacing
        lower = locations.floor().long().clamp(0, self.atoms - 1)
        upper = (lower + 1).clamp(max=self.atoms - 1)
        fraction = locations - lower
        target = torch.zeros_like(selected)
        target.scatter_add_(-1, lower, selected * (1 - fraction))
        target.scatter_add_(-1, upper, selected * fraction)
        return target, scalar, clipped_mass(moved, selected, support)

    def loss(self, predictions: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.kind == "scalar":
            return (predictions.squeeze(-1) - target.unsqueeze(-2)).square().sum((-1, -2)).mean()
        return -(target.unsqueeze(-3) * predictions.log_softmax(-1)).sum((-1, -2, -3)).mean()


def critic_head_weight_norms(
    critic: Critic, head_names: tuple[str, ...], *, prefix: str = "critic/weight_norm",
) -> dict[str, torch.Tensor]:
    """Return global and per-head output weight norms for an off-policy critic."""
    total = torch.zeros((), device=next(critic.parameters()).device)
    head_norms = []
    for parameter in critic.parameters():
        total = total + parameter.square().sum()
    for net in critic.nets:
        projection = net[-1]
        weight = projection.weight.reshape(len(head_names), critic.atoms, -1)
        bias = projection.bias.reshape(len(head_names), critic.atoms)
        head_norms.append(torch.sqrt(weight.square().sum(-1).sum(-1) + bias.square().sum(-1)))
    metrics = {prefix: total.sqrt()}
    for name, norm in zip(head_names, torch.stack(head_norms).mean(0), strict=True):
        metrics[f"{prefix}/{name}"] = norm
    return metrics


class SAC(nn.Module):
    def __init__(self, cfg: SACConfig, policy_dim: int, critic_dim: int, action_dim: int,
                 reward_groups: tuple[str, ...], num_envs: int,
                 return_bounds: tuple[tuple[float, float], ...] | None = None,
                 device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.cfg, self.reward_groups, self.num_envs = cfg, reward_groups, num_envs
        self.hindsight: Hindsight | None = None
        self.her_metrics = {}
        self.action_dim = action_dim
        self.noise = None if cfg.noise is None else ColoredNoise(cfg.noise, action_dim, num_envs, device)
        self.actor = Actor(policy_dim, action_dim, cfg.actor_hidden, cfg.actor_architecture, cfg.residual_norm,
                           min_std=cfg.min_std,
                           init_std=cfg.max_std if cfg.init_std is None else cfg.init_std)
        # One head per reward group plus a final head for the soft entropy bonus.
        self.critic = Critic(cfg, critic_dim, action_dim, len(reward_groups) + 1)
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.policy_norm = EmpiricalNormalization(policy_dim)
        self.critic_norm = EmpiricalNormalization(critic_dim)
        # Bounds of each group's discounted raw return, zero (termination) included.
        # Without an MDP, rewards are at most one per step.
        horizon = 1 / (1 - cfg.gamma)
        if return_bounds is None:
            return_bounds = ((-math.inf, horizon),) * len(reward_groups)
        if len(return_bounds) != len(reward_groups):
            raise ValueError("Return bounds must match reward groups")
        if not all(low <= 0 <= high < math.inf for low, high in return_bounds):
            raise ValueError("SAC requires return bounds that contain zero and have a finite upper end")
        # One vectorized normalizer with a column per reward group.
        self.return_norm = RewardNormalization(
            cfg.gamma, tuple(high or horizon for _, high in return_bounds),
        ) if cfg.normalize_reward else None
        # One column for the summed reward of all groups, so groups keep their true weights.
        self.value_norm = RewardNormalization(
            cfg.gamma, sum(high for _, high in return_bounds) or horizon,
        ) if cfg.normalize_policy_value else None
        # Critic units divide returns by the effective horizon (see _reward_divisor).
        # The entropy head adapts at both ends.
        self.value_support = None if cfg.critic == "scalar" else ValueSupport(
            [(low / horizon, high / horizon) for low, high in return_bounds] + [(-math.inf, math.inf)],
            cfg.num_atoms, margin=cfg.support_margin, quantile=cfg.support_quantile,
            expand_rate=cfg.support_expand_rate, shrink_rate=cfg.support_shrink_rate,
            initial_span=cfg.support_initial_span,
        )
        self.log_alpha = nn.Parameter(torch.tensor(math.log(cfg.alpha_init)))
        self.to(device)
        capture = cfg.capture_update and self.device.type == "cuda"
        optimizer_kind = "muon" if cfg.muon else "adamw"
        self.actor_optimizer = build_optimizer(self.actor, lr=cfg.lr, kind=optimizer_kind, capturable=capture)
        self.critic_optimizer = build_optimizer(self.critic, lr=cfg.lr, kind=optimizer_kind, capturable=capture)
        self.alpha_optimizer = torch.optim.Adam(
            [self.log_alpha], lr=cfg.alpha_lr, capturable=capture,
        ) if cfg.entropy_strategy == "adam" else None
        self.target_entropy = 0.5 * action_dim * math.log(
            2 * math.pi * math.e * cfg.target_entropy_sigma ** 2
        )
        self.entropy_scale = 1 / math.sqrt(action_dim)
        self.replay = None
        self.episode_stats = EpisodeStats(split_origins=cfg.prior_data is not None and cfg.prior_reset_probability > 0)
        self.prior = None
        self._use_bf16 = cfg.amp == "bf16" and self.device.type == "cuda"
        compile_opts = {"triton.cudagraphs": False}
        if cfg.compile_update and self.device.type == "cuda":
            self._critic_loss_fn = torch.compile(self._critic_loss, dynamic=False, options=compile_opts)
            self._actor_loss_fn = torch.compile(self._actor_loss, dynamic=False, options=compile_opts)
        else:
            self._critic_loss_fn = self._critic_loss
            self._actor_loss_fn = self._actor_loss
        self._critic_update = CapturedUpdate(
            self._update_critic_batch, self, self.critic_optimizer, capture, label="SAC critic",
        )
        # Only the last critic update of an iteration is logged; the others skip the metrics.
        self._critic_update_unlogged = CapturedUpdate(
            partial(self._update_critic_batch, diagnostics=False), self, self.critic_optimizer, capture,
            label="SAC critic without metrics",
        )
        self._actor_update = CapturedUpdate(
            self._update_actor_batch, self,
            [optimizer for optimizer in (self.actor_optimizer, self.alpha_optimizer) if optimizer is not None],
            capture, label="SAC actor/temperature",
        )

    def _post_critic_update(self) -> None:
        """Hook for SAC variants that constrain critic parameters after stepping."""

    def _post_actor_update(self) -> None:
        """Hook for SAC variants that constrain actor parameters after stepping."""

    @property
    def device(self) -> torch.device:
        return self.log_alpha.device

    def _support(self) -> torch.Tensor | None:
        return None if self.value_support is None else self.value_support()

    def _value_scale(self) -> torch.Tensor:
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
        scale = self._reward_divisor() * (1 - self.cfg.gamma)
        if self.value_norm is not None:
            scale = scale / (self.value_norm.scale() * (1 - self.cfg.gamma))
        return torch.cat((scale, scale.new_ones(1)))

    def training_state_dict(self) -> dict:
        return {"policy": self.state_dict(), "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
                **({"alpha_optimizer": self.alpha_optimizer.state_dict()}
                   if self.alpha_optimizer is not None else {})}

    def load_training_state_dict(self, state: dict) -> None:
        self.load_state_dict(state["policy"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        if self.alpha_optimizer is not None:
            self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        self._critic_update.reset()
        self._critic_update_unlogged.reset()
        self._actor_update.reset()

    @torch.no_grad()
    def act(self, tensordict: TensorDict, *, deterministic: bool = False) -> TensorDict:
        obs = stack_groups(tensordict["observation"], self.cfg.policy_obs_keys)
        normalized = self.policy_norm.normalize(obs)
        distribution = self.actor.distribution(normalized)
        if deterministic:
            action = distribution.mean
        elif self.noise is None:
            action = distribution.sample()
        else:
            epsilon = self.noise.sample(normalized.shape[0])
            action = distribution.mean + distribution.stddev * epsilon.to(distribution.mean.dtype)
        tensordict["action"] = action
        return tensordict

    @torch.no_grad()
    def collect(self, env: "StatefulEnvironment", carry: TensorDict) -> tuple[TensorDict, CollectionStats]:
        return self._collect(env, self.cfg.update_every, carry)

    def _collect(self, env: "StatefulEnvironment", steps: int, carry: TensorDict) -> tuple[TensorDict, CollectionStats]:
        if self.replay is None:
            if self.cfg.her_ratio:
                self.hindsight = make_hindsight(env, self.cfg.buffer_steps, self.cfg.n_steps)
            self.replay = ReplayBuffer(
                self.cfg.buffer_steps, self.num_envs, self.device,
                compact=compact_observations(env),
                symmetry=ReplaySymmetry(env, self.cfg.policy_obs_keys + self.cfg.critic_obs_keys)
                if self.cfg.symmetry_augmentation else None,
            )
            if self.cfg.prior_data is not None:
                # The archive carries its own layout, compact fields included.
                self.prior = load_prior(self.cfg.prior_data, env)
                data = self.prior.storage
                if data["action"].shape[-1] != self.action_dim:
                    raise ValueError("Prior action dimensions do not match the environment")
                for key in ("observation", ("next", "observation")):
                    obs = data[key]
                    if stack_groups(obs, self.cfg.policy_obs_keys).shape[-1] != self.policy_norm.sum.numel():
                        raise ValueError("Prior policy observation dimensions do not match the environment")
                    if stack_groups(obs, self.cfg.critic_obs_keys).shape[-1] != self.critic_norm.sum.numel():
                        raise ValueError("Prior critic observation dimensions do not match the environment")
                if set(data["next", "reward"].keys()) != set(self.reward_groups):
                    raise ValueError("Prior reward groups do not match the environment")
                if self.cfg.prior_reset_probability:
                    if not self.prior.checkpoint_rows:
                        raise ValueError("Prior resets require a checkpointed archive")
                    missing = set(env.mdp.replay_fields) - set(self.prior.checkpoint_rows[0][1].keys())
                    if missing:
                        raise ValueError(f"Rebuild prior checkpoints with missing MDP fields: {sorted(missing)}")
                self.prior.subsample_envs(self.cfg.prior_fraction, self.cfg.prior_fraction_seed)
                self.prior.compute_return(
                    self.cfg.gamma,
                    lambda rewards: torch.cat([
                        rewards[key].sum(-1, keepdim=True) for key in self.reward_groups
                    ], -1),
                )
                self.prior.to(self.device)
        self._observation_moments = [norm.sum.new_zeros((2, *norm.sum.shape))
                                     for norm in (self.policy_norm, self.critic_norm)]
        carry, stats = collect_rollout(
            env, self, steps, carry, self.episode_stats, reset_fn=self._reset_after_done,
        )
        for norm, moments in zip((self.policy_norm, self.critic_norm), self._observation_moments, strict=True):
            norm.sum.mul_(norm.decay).add_(moments[0])
            norm.sum_sq.mul_(norm.decay).add_(moments[1])
            norm.count.mul_(norm.decay).add_(steps * env.num_envs)
        return carry, stats

    @torch.no_grad()
    def _reset_after_done(self, env: "StatefulEnvironment", done: torch.Tensor) -> TensorDict:
        """Reset completed worlds, optionally restoring states from prior data."""
        if self.prior is None or self.cfg.prior_reset_probability == 0:
            ids = done.nonzero(as_tuple=True)[0]
            return env.reset(ids)
        selected = done & (torch.rand_like(done.float()) < self.cfg.prior_reset_probability)
        # Reset all completed worlds once, then overwrite the selected subset
        # with exact prior checkpoints. This preserves non-completed worlds.
        result = env.reset(done.nonzero(as_tuple=True)[0])
        ids = selected.nonzero(as_tuple=True)[0]
        if ids.numel():
            sim, mdp = self.prior.sample_checkpoints(ids.numel(), env.device)
            result = env.reset_to(sim, mdp, env_ids=ids).where(selected, result)
            self.episode_stats.mark_prior(selected)
        return result

    def warmup(self, env: "StatefulEnvironment", carry: TensorDict) -> tuple[TensorDict, CollectionStats]:
        return self._collect(env, max(self.cfg.warmup_steps, self.cfg.n_steps), carry)

    @torch.no_grad()
    def record(self, transition: TensorDict) -> None:
        row = transition.select(
            "observation", "action", ("mdp_state", "episode_step"),
            ("next", "observation"), ("next", "reward"), ("next", "terminated"), ("next", "done"),
        )
        if self.hindsight is not None and self.hindsight.fields:
            memory = transition["next", "mdp_state"].select(*self.hindsight.fields)
            if self.episode_stats.split_origins:
                prior = self.episode_stats.prior
                memory["prior_reset"] = prior if prior is not None else torch.zeros_like(transition["next", "done"])
            row["hindsight"] = memory
        if self.replay.storage is None:
            self.replay.build(row)
        self.replay.add(row)
        for keys, moments in zip((self.cfg.policy_obs_keys, self.cfg.critic_obs_keys), self._observation_moments, strict=True):
            values = stack_groups(transition["observation"], keys).float()
            moments[0].add_(values.sum(0))
            moments[1].add_(values.square().sum(0))
        if self.return_norm is not None or self.value_norm is not None:
            reward = torch.cat([transition["next", "reward", name].sum(-1, keepdim=True)
                                for name in self.reward_groups], -1).unsqueeze(1)
            done = transition["next", "done"].unsqueeze(1)
            if self.return_norm is not None:
                self.return_norm.update(reward, done)
            if self.value_norm is not None:
                self.value_norm.update(reward.sum(-1, keepdim=True), done)

    def _update_critic(
        self, batch: TensorDict, online_count: int, *, diagnostics: bool = False,
    ) -> dict[str, torch.Tensor]:
        if not diagnostics:
            return dict(self._critic_update_unlogged(batch).items())
        metrics = dict(self._critic_update(batch).items())
        if self.cfg.n_steps > 1 and online_count:
            # Prior rows follow the online rows and are excluded.
            metrics.update(self._nstep_diagnostics(batch[:online_count]))
        return metrics

    @torch.no_grad()
    def _nstep_diagnostics(self, batch: TensorDict) -> dict[str, torch.Tensor]:
        """Off-policy gap of replayed n-step targets, on online [batch, n_steps] windows.

        ``action_mismatch_z`` is |(a - mean) / std| / sqrt(action_dim) for replayed
        actions at t+1..t+n-1 under the current actor: about one for fresh data,
        larger as the replay ages. ``nstep_bias`` estimates the target's off-policy
        bias, sum_k gamma^k * A(s_k, a_k), with the critic's advantage of each
        replayed action over a fresh actor sample, in value-logging units (raw
        reward times 1 - gamma). ``nstep_bias_abs`` averages its per-window magnitude.
        """
        cfg = self.cfg
        later = batch[:, 1:]
        valid = later["valid"].squeeze(-1).to(torch.float32)
        policy_obs = self.policy_norm.normalize(stack_groups(later["observation"], cfg.policy_obs_keys))
        critic_obs = self.critic_norm.normalize(stack_groups(later["observation"], cfg.critic_obs_keys))
        distribution = self.actor.distribution(policy_obs)
        action = later["action"]
        mismatch = ((action - distribution.mean) / distribution.stddev).norm(dim=-1) / math.sqrt(self.action_dim)
        to_raw = self._reward_divisor() * (1 - cfg.gamma)

        support = self._support()

        def value(sample: torch.Tensor) -> torch.Tensor:
            q = aggregate_critics(self.critic.values(self.critic(critic_obs, sample), support), cfg.policy_q_aggregation)
            return (q[..., :-1] * to_raw).sum(-1)

        advantage = value(action) - value(distribution.sample())
        discount = cfg.gamma ** torch.arange(1, cfg.n_steps, device=self.device, dtype=advantage.dtype)
        bias = (advantage * discount * valid).sum(-1)
        return {
            "critic/action_mismatch_z": (mismatch * valid).sum() / valid.sum().clamp_min(1),
            "critic/nstep_bias": bias.mean(),
            "critic/nstep_bias_abs": bias.abs().mean(),
        }

    def _reward_divisor(self) -> torch.Tensor:
        """Per-group divisor D mapping raw rewards to critic units: r_critic = r_raw / D.

        By default D = 1 / (1 - gamma), the effective-horizon scaling: values are
        discounted averages of raw reward per step. Categorical supports anchor at
        the reward group's declared return bounds in the same units. With
        normalize_reward (scalar critics only), D is the running std of
        discounted real returns. The actor converts every task head back with
        Q * D * (1 - gamma), as do the logged values.
        """
        if not self.cfg.normalize_reward:
            return torch.full((len(self.reward_groups),), 1 / (1 - self.cfg.gamma), device=self.device)
        return self.return_norm.scale()

    def _critic_loss(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        policy_next: torch.Tensor,
        critic_next: torch.Tensor,
        reward: torch.Tensor,
        discount: torch.Tensor,
        action_noise: torch.Tensor,
        smoothing_noise: torch.Tensor,
        support: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        cfg = self.cfg
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_bf16):
                mean_next, std_next = self.actor_target(policy_next)
            distribution = torch.distributions.Normal(mean_next.float(), std_next.float(), validate_args=False)
            action_next = distribution.mean + distribution.stddev * action_noise
            log_prob = distribution.log_prob(action_next).sum(-1, keepdim=True)
            entropy = -self.log_alpha.exp() * log_prob * self.entropy_scale
            bonus = torch.cat((torch.zeros_like(reward[..., :-1]), entropy), -1)
            noise = smoothing_noise.clamp(-3, 3) * cfg.target_action_noise
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_bf16):
                target_predictions = self.critic_target(critic_next, action_next + noise)
            target, scalar_target, clipped = self.critic_target.target(
                target_predictions.float(), reward + discount * bonus, discount, support,
            )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_bf16):
            predictions = self.critic(obs, action)
        predictions = predictions.float()
        clipped = None if clipped is None else clipped.mean(0)
        return self.critic.loss(predictions, target), predictions.detach(), scalar_target, clipped

    def _update_critic_batch(self, batch: TensorDict, *, diagnostics: bool = True) -> TensorDict:
        """Take one critic step. ``diagnostics=False`` returns only the loss; the learned state is identical."""
        cfg = self.cfg
        divisor = self._reward_divisor()
        support = self._support()
        # Raw rewards to critic units; see _reward_divisor before changing this.
        reward = torch.cat([
            batch["next", "reward", key].sum(-1, keepdim=True) for key in self.reward_groups
        ], -1) / divisor
        # The entropy head earns no reward; it accumulates only the bootstrapped bonus.
        reward = torch.cat((reward, torch.zeros_like(reward[..., :1])), -1)
        reward, discount, index = n_step_return(
            reward, batch["next", "terminated"], batch["next", "done"], batch["valid"],
            gamma=cfg.gamma,
        )
        rows = torch.arange(batch.shape[0], device=self.device)
        last = batch[rows, index]
        obs = self.critic_norm.normalize(stack_groups(batch["observation"][:, 0], cfg.critic_obs_keys))
        policy_next = self.policy_norm.normalize(stack_groups(last["next", "observation"], cfg.policy_obs_keys))
        critic_next = self.critic_norm.normalize(stack_groups(last["next", "observation"], cfg.critic_obs_keys))
        loss_q, predictions, scalar_target, clipped = self._critic_loss_fn(
            obs, batch["action"][:, 0], policy_next, critic_next, reward, discount,
            batch["target_action_noise"][:, 0], batch["target_smoothing_noise"][:, 0], support,
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss_q.backward()
        average_gradients(self.critic.parameters())
        # Keep the global norm for optimizer diagnostics, and also expose the
        # contribution of each output head.  The critic body is shared, so the
        # final projection is the cheapest stable per-head proxy for identifying
        # which reward objective is driving clipping.
        head_grad_norms: dict[str, torch.Tensor] = {}
        head_names = (*self.reward_groups, "entropy")
        head_norms = []
        for net in self.critic.nets if diagnostics else ():
            projection = net[-1]
            if projection.weight.grad is None:
                continue
            weight_grad = projection.weight.grad.reshape(len(head_names), self.critic.atoms, -1)
            bias_grad = projection.bias.grad.reshape(len(head_names), self.critic.atoms)
            head_norms.append(torch.sqrt(
                weight_grad.square().sum(-1).sum(-1) + bias_grad.square().sum(-1)
            ))
        if head_norms:
            for name, norm in zip(head_names, torch.stack(head_norms).mean(0), strict=True):
                head_grad_norms[f"critic/grad_norm/{name}"] = norm
        critic_grad = nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
        self.critic_optimizer.step()
        self._post_critic_update()
        with torch.no_grad():
            for source, target_param in zip(self.critic.parameters(), self.critic_target.parameters(), strict=True):
                target_param.lerp_(source, cfg.tau_critic)
        if self.value_support is not None:
            # Windows ending in termination do not bootstrap; the support covers all of them.
            self.value_support.update(scalar_target, discount == 0)
        if not diagnostics:
            return TensorDict({"critic/loss": loss_q.detach()}, batch_size=[])
        with torch.no_grad():
            head_weight_norms = critic_head_weight_norms(self.critic, head_names)
            values = self.critic.values(predictions, support)
            # Task heads in raw reward units times 1 - gamma, summed over groups: [batch, critics].
            value = (values[..., :-1] * divisor * (1 - cfg.gamma)).sum(-1)
            # The entropy head in the critic's own units; the bonus is not a reward.
            entropy_value = values[..., -1]
            # Average over critics as well as terminated rows, matching value_mean.
            terminated = batch["next", "terminated"][:, 0].to(dtype=value.dtype).expand_as(value)
            value_terminated = (value * terminated).sum() / terminated.sum().clamp_min(1)
        metrics = {
            "critic/loss": loss_q.detach(),
            **replay_value_means(value, cfg.batch_size, cfg.prior_data_ratio if self.prior is not None else 0.),
            "critic/value_terminated": value_terminated,
            "critic/entropy_value_mean": entropy_value.mean(),
            "critic/grad_norm": critic_grad,
            **head_grad_norms,
            **head_weight_norms,
            "reward/scale": divisor.mean(),
        }
        if self.value_support is not None:
            metrics.update(self.value_support.metrics(head_names, clipped, predictions))
        return TensorDict(metrics, batch_size=[])

    def _update_actor(
        self, batch: TensorDict, online_count: int, *, diagnostics: bool = False,
    ) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        result = self._actor_update(batch)
        metrics = {key: result[key] for key in ("actor/loss", "actor/alpha", "actor/entropy",
                                                "actor/entropy_gap", "actor/grad_norm")}
        if self.value_norm is not None:
            # S, the raw discounted-return std dividing the actor's task values.
            metrics["actor/value_scale"] = self.value_norm.scale()[0]
        if diagnostics and self.prior is not None and online_count < batch.shape[0]:
            metrics.update(prior_advantages(
                self, batch[online_count:], result["action"][online_count:],
            ))
        return metrics

    def _actor_loss(
        self,
        policy_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        policy_noise: torch.Tensor,
        support: torch.Tensor | None,
        value_scale: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_bf16):
            mean, std = self.actor(policy_obs)
        distribution = torch.distributions.Normal(mean.float(), std.float(), validate_args=False)
        action = distribution.mean + distribution.stddev * policy_noise
        log_prob = distribution.log_prob(action).sum(-1, keepdim=True)
        entropy = distribution.entropy().sum(-1, keepdim=True).mean()
        critic = self.critic if cfg.policy_q_source == "online" else self.critic_target
        # Backward gates by agreement, then clips. Only the critic's gradient changes; the entropy and bound penalties keep their full weight.
        critic_action = clip_gradient_to_median(action, cfg.action_grad_clip) if cfg.action_grad_clip else action
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_bf16):
            q_predictions = (
                critic(critic_obs, gate_gradient_by_agreement(critic_action, cfg.num_critics), per_critic=True)
                if cfg.critic_agreement else critic(critic_obs, critic_action)
            )
        # The soft value in one unit: each task head at its true weight plus the entropy head.
        values = (aggregate_critics(critic.values(q_predictions.float(), support), cfg.policy_q_aggregation)
                  * value_scale).sum(-1, keepdim=True)
        loss = (self.log_alpha.exp().detach() * log_prob * self.entropy_scale - values
                + 0.01 * (distribution.mean / cfg.soft_bound).pow(6).sum(-1, keepdim=True)
                + std_ceiling_penalty(distribution.stddev, cfg.max_std)).mean()
        return loss, log_prob.detach(), entropy.detach(), action.detach()

    def _update_actor_batch(self, batch: TensorDict) -> TensorDict:
        cfg = self.cfg
        policy_obs = self.policy_norm.normalize(stack_groups(batch["observation"], cfg.policy_obs_keys))
        critic_obs = self.critic_norm.normalize(stack_groups(batch["observation"], cfg.critic_obs_keys))
        critic = self.critic if cfg.policy_q_source == "online" else self.critic_target
        with hold_out_net(critic):
            loss, log_prob, entropy, action = self._actor_loss_fn(
                policy_obs, critic_obs, batch["policy_noise"], self._support(), self._value_scale(),
            )
            self.actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            average_gradients(self.actor.parameters())
            actor_grad = nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
            self.actor_optimizer.step()
            self._post_actor_update()
        # Per-dimension gap between the exact Gaussian entropy and its target.
        entropy_gap = (entropy - self.target_entropy) / self.action_dim
        if cfg.entropy_strategy == "adam":
            alpha_loss = -(self.log_alpha.exp() * (log_prob + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            average_gradients([self.log_alpha])
            self.alpha_optimizer.step()
        else:
            with torch.no_grad():
                self.log_alpha.sub_(cfg.alpha_gain * entropy_gap)
        with torch.no_grad():
            for source, target_param in zip(self.actor.parameters(), self.actor_target.parameters(), strict=True):
                target_param.lerp_(source, cfg.tau_actor)
        return TensorDict({"actor/loss": loss.detach(), "actor/alpha": self.log_alpha.exp().detach(),
                           "actor/entropy": entropy, "actor/entropy_gap": entropy_gap,
                           "actor/grad_norm": actor_grad,
                           "action": action}, batch_size=[])

    def _sample(self, window: int, count: int) -> tuple[tuple[TensorDict, ...], int]:
        """Sample mixed batches for one update phase, including any reflections."""
        cfg = self.cfg
        return sample_replay_batches(
            self.replay, self.prior, cfg.batch_size, cfg.prior_data_ratio, window, count,
            hindsight=self.hindsight, her_ratio=cfg.her_ratio, metrics=self.her_metrics,
        )

    def train_op(self) -> dict[str, float]:
        cfg = self.cfg
        updates = cfg.update_every * cfg.utd_ratio
        critic_batches, critic_online = self._sample(cfg.n_steps, updates)
        action_noises = torch.randn(updates, critic_batches[0].shape[0], 1, self.action_dim, device=self.device)
        smoothing_noises = torch.randn(updates, critic_batches[0].shape[0], 1, self.action_dim, device=self.device)
        for index, critic_batch in enumerate(critic_batches):
            critic_batch["target_action_noise"] = action_noises[index].expand(-1, cfg.n_steps, -1)
            critic_batch["target_smoothing_noise"] = smoothing_noises[index].expand(-1, cfg.n_steps, -1)
            metrics = self._update_critic(
                critic_batch, critic_online, diagnostics=index == updates - 1,
            )
        metrics.update(self.her_metrics)
        actor_batches, actor_online = self._sample(1, cfg.update_every)
        policy_noises = torch.randn(cfg.update_every, actor_batches[0].shape[0], self.action_dim, device=self.device)
        for iteration, actor_batch in enumerate(actor_batches):
            actor_batch = actor_batch[:, 0]
            actor_batch["policy_noise"] = policy_noises[iteration]
            metrics.update(self._update_actor(
                actor_batch, actor_online, diagnostics=iteration == cfg.update_every - 1,
            ))
        values = torch.stack(tuple(metrics.values())).cpu().tolist()
        return {**dict(zip(metrics, values, strict=True)), "replay/steps": float(self.replay.filled)}
