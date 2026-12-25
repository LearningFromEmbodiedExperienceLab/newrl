"""SAC with Q-guided exploration, after LNSGroup/Qflex (Apache-2.0).

The critic, Gaussian actor, temperature, replay, reward/observation normalization
and target networks are NewRL's validated SAC. Qflex's idea is added on top:
Gaussian samples a0 are moved toward higher Q by gradient ascent on the online
critic's actor objective, giving a*. ``exploration`` selects how this reaches
the environment:

- ``gaussian``: execute a0 unchanged; this is exactly SAC.
- ``flow``: fit a flow velocity field by straight-line flow matching from a0 to
  a* during actor updates, and execute the flow's Euler transport of a0 (of the
  mean when deterministic).
- ``ascent``: run the ascent while acting and execute a*. Deterministic acting
  returns the Gaussian mean, so deployment does not need the critic or its
  observations.

Bellman targets keep SAC's target-actor Gaussian, so the critic evaluates the
Gaussian while behavior follows the guided actions.

Ascent steps are scale-free: each step moves ascent_step_size * g / rms(|g|)
in action units, where the root-mean-square gradient norm is taken over the
batch, so states with steeper Q still move further. The total displacement of
each sample is projected onto an L2 ball of radius max_displacement. When
acting, the RMS is taken over the worlds stepped together. The flow head starts
at zero, so an untrained flow executes the Gaussian unchanged. entropy=false
removes the entropy bonus and the temperature update, as in the reference Qflex.
"""

import copy
import math
from dataclasses import dataclass
from typing import override, ClassVar, Literal, TYPE_CHECKING

import torch
from tensordict import TensorDict
from torch import nn

from newrl.algos.common.batch import group_width, stack_groups
from newrl.algos.common.capture import CapturedUpdate
from newrl.algos.common.noise import ColoredNoise, ColoredNoiseConfig
from newrl.algos.common.modules import (
    BODY_ARCHITECTURES, RESIDUAL_NORMS, BodyArchitecture, ResidualNorm, build_body, floored_log_std,
    hold_out_net, std_ceiling_penalty,
)
from newrl.algos.common.normalization import EmpiricalNormalization, RewardNormalization
from newrl.algos.common.optimizer import build_optimizer
from newrl.algos.common.policy_evaluation import (
    CRITIC_AGGREGATIONS, CriticAggregation, aggregate_critics, n_step_return,
)
from newrl.core.learners import CollectionStats
from newrl.algos.rollout import EpisodeStats, collect_rollout
from newrl.algos.common.prior import load_prior
from newrl.algos.common.replay import ReplayBuffer, ReplaySymmetry, compact_observations, replay_value_means, sample_replay_mix
from newrl.algos.common.support import ValueSupport
from newrl.utils.config import cs
from newrl.utils.distributed import average_gradients

if TYPE_CHECKING:
    from newrl.core.env import StatefulEnvironment


@dataclass
class QflexConfig:
    algo_id: ClassVar[str] = "qflex"
    name: str = "qflex"
    update_every: int = 4
    warmup_steps: int = 200
    buffer_steps: int = 2000
    batch_size: int = 2048
    n_steps: int = 3
    utd_ratio: int = 4
    gamma: float = 0.99
    lr: float = 5e-4
    muon: bool = False
    capture_update: bool = True
    entropy: bool = True
    # Temperature control: "adam" runs SAC v2's dual update on log alpha with Adam
    # (alpha_lr); "log_proportional" steps log alpha by -alpha_gain times the
    # per-dimension entropy gap after each actor update, independent of alpha's scale.
    entropy_strategy: Literal["adam", "log_proportional"] = "adam"
    alpha_lr: float = 5e-4
    alpha_gain: float = 0.01
    # alpha weighs entropy against task values. With normalize_policy_value it is
    # dimensionless; otherwise it is in raw reward per step times 1 - gamma.
    alpha_init: float = 0.02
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
    critic: Literal["scalar", "c51", "classification"] = "c51"
    num_critics: int = 2
    # Ensemble reduction for Bellman targets and for the actor/flow objective.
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
    # Q-guided exploration; the flow settings apply to exploration=flow.
    exploration: Literal["gaussian", "flow", "ascent"] = "flow"
    flow_architecture: BodyArchitecture = "mlp"
    flow_hidden: tuple[int, ...] = (384, 384)
    flow_steps: int = 10
    ascent_steps: int = 10
    ascent_step_size: float = 0.1
    max_displacement: float = 1.0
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
    prior_fraction: float = 1.0
    prior_fraction_seed: int = 0
    # Temporally correlated exploration noise for the Gaussian samples a0, e.g.
    # algo.noise=pink. None keeps i.i.d. noise.
    noise: ColoredNoiseConfig | None = None

    def __post_init__(self) -> None:
        if min(self.update_every, self.warmup_steps, self.buffer_steps, self.batch_size,
               self.n_steps, self.utd_ratio, self.num_critics, self.flow_steps, self.ascent_steps) < 1:
            raise ValueError("Qflex sizes and update counts must be positive")
        if self.n_steps > self.buffer_steps:
            raise ValueError("n_steps cannot exceed buffer_steps")
        if self.critic not in ("scalar", "c51", "classification"):
            raise ValueError("Unknown Qflex critic")
        if self.policy_q_source not in ("online", "target"):
            raise ValueError(f"{self.algo_id} policy_q_source must be online or target")
        if {self.target_q_aggregation, self.policy_q_aggregation} - set(CRITIC_AGGREGATIONS):
            raise ValueError("Qflex critic aggregation must be min or mean")
        if (self.num_atoms < 3 or self.sigma_ratio <= 0 or self.support_margin < 0
                or not 0 <= self.support_quantile < 0.5 or self.support_initial_span <= 0
                or not 0 < self.support_shrink_rate <= self.support_expand_rate <= 1):
            raise ValueError("Invalid categorical critic support")
        if self.normalize_reward and self.critic != "scalar":
            raise ValueError("normalize_reward applies to the scalar critic only")
        if not 0 <= self.gamma < 1 or not 0 < self.tau_actor <= 1 or not 0 < self.tau_critic <= 1:
            raise ValueError("Invalid Qflex discount or target update rate")
        if self.entropy_strategy not in ("adam", "log_proportional"):
            raise ValueError(f"{self.algo_id} entropy_strategy must be adam or log_proportional")
        if min(self.lr, self.alpha_lr, self.alpha_gain, self.alpha_init, self.target_entropy_sigma,
               self.soft_bound, self.max_grad_norm) <= 0 or self.target_action_noise < 0:
            raise ValueError("Invalid Qflex optimization parameter")
        init_std = self.max_std if self.init_std is None else self.init_std
        if not 0 < self.min_std < init_std <= self.max_std:
            raise ValueError(f"{self.algo_id} requires 0 < min_std < init_std <= max_std")
        if not all(math.isfinite(x) and x > 0 for x in (self.ascent_step_size, self.max_displacement)):
            raise ValueError("Qflex ascent step size and displacement cap must be finite and positive")
        for architecture, hidden in ((self.actor_architecture, self.actor_hidden),
                                     (self.critic_architecture, self.critic_hidden),
                                     (self.flow_architecture, self.flow_hidden)):
            if architecture not in BODY_ARCHITECTURES:
                raise ValueError("Unknown Qflex network architecture")
            if not hidden or min(hidden) < 1:
                raise ValueError("Qflex networks require positive hidden widths")
            if architecture == "residual" and len(set(hidden)) != 1:
                raise ValueError("Residual Qflex hidden widths must be equal")
        if self.residual_norm not in RESIDUAL_NORMS:
            raise ValueError("Unknown Qflex residual norm")
        if self.exploration not in ("gaussian", "flow", "ascent"):
            raise ValueError("Qflex exploration must be gaussian, flow, or ascent")
        if not 0 <= self.prior_data_ratio <= 1 or not 0 < self.prior_fraction <= 1:
            raise ValueError("Invalid prior sampling ratio or fraction")

    def build(self, env: "StatefulEnvironment") -> "Qflex":
        groups = tuple(env.mdp.rewards)
        if not groups:
            raise ValueError("Qflex requires at least one reward group")
        return Qflex(
            self, group_width(env.mdp, self.policy_obs_keys),
            group_width(env.mdp, self.critic_obs_keys), env.action_dim, groups,
            env.num_envs, tuple(env.mdp.rewards[name].range for name in groups),
            device=env.device,
        )


cs.store(QflexConfig.algo_id, QflexConfig(), group="algo")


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


class Flow(nn.Module):
    """Velocity field v(obs, action, t). The zero head makes the initial flow the identity."""

    def __init__(self, obs_dim: int, action_dim: int, hidden: tuple[int, ...],
                 architecture: BodyArchitecture = "mlp", residual_norm: ResidualNorm = "rms") -> None:
        super().__init__()
        self.body = build_body(obs_dim + action_dim + 1, hidden, architecture,
                               residual_norm=residual_norm, orthogonal_input=False)
        self.head = nn.Linear(hidden[-1], action_dim)
        self.head.weight._non_muon = True
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @override
    def forward(self, obs: torch.Tensor, action: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(torch.cat((obs, action, time), dim=-1)))

    def integrate(self, obs: torch.Tensor, initial: torch.Tensor, steps: int) -> torch.Tensor:
        """Euler integration over t in [0, 1] from the left endpoint of each interval."""
        action = initial
        for step in range(steps):
            time = torch.full_like(action[..., :1], step / steps)
            action = action + self(obs, action, time) / steps
        return action


class Critic(nn.Module):
    def __init__(self, cfg: QflexConfig, obs_dim: int, action_dim: int, groups: int) -> None:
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
    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat((obs, action), dim=-1)
        return torch.stack([
            net(inputs).reshape(*inputs.shape[:-1], self.groups, self.atoms)
            for net in self.nets
        ], dim=-3)

    def values(self, predictions: torch.Tensor, support: torch.Tensor | None) -> torch.Tensor:
        """Expected values; categorical critics take the ``[heads, atoms]`` support."""
        if self.kind == "scalar":
            return predictions.squeeze(-1)
        return (predictions.softmax(-1) * support).sum(-1)

    def target(
        self, predictions: torch.Tensor, reward: torch.Tensor, discount: torch.Tensor,
        support: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the loss target and the scalar Bellman target ``[batch, heads]``."""
        values = self.values(predictions, support)
        scalar = reward + discount * aggregate_critics(values, self.target_aggregation)
        if self.kind == "scalar":
            return scalar, scalar
        low, high = support[:, :1], support[:, -1:]
        spacing = support[:, 1:2] - low
        if self.kind == "classification":
            sigma = spacing * self.sigma_ratio * math.sqrt(2)
            center = scalar.unsqueeze(-1).clamp(low, high)
            upper = torch.erf((support + spacing / 2 - center) / sigma)
            lower = torch.erf((support - spacing / 2 - center) / sigma)
            probs = (upper - lower).clamp_min(0)
            return probs / probs.sum(-1, keepdim=True).clamp_min(1e-8), scalar

        if self.target_aggregation == "min":
            # Project the distribution of the critic with the smallest mean.
            indices = values.argmin(dim=-2)
            selected = predictions.gather(
                -3, indices.unsqueeze(-2).unsqueeze(-1).expand(-1, 1, -1, self.atoms)
            ).squeeze(-3).softmax(-1)
        else:
            # The equal-weight mixture has the ensemble's mean value.
            selected = predictions.softmax(-1).mean(-3)
        locations = ((reward.unsqueeze(-1) + discount.unsqueeze(-1) * support).clamp(low, high)
                     - low) / spacing
        lower = locations.floor().long().clamp(0, self.atoms - 1)
        upper = (lower + 1).clamp(max=self.atoms - 1)
        fraction = locations - lower
        target = torch.zeros_like(selected)
        target.scatter_add_(-1, lower, selected * (1 - fraction))
        target.scatter_add_(-1, upper, selected * fraction)
        return target, scalar

    def loss(self, predictions: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.kind == "scalar":
            return (predictions.squeeze(-1) - target.unsqueeze(-2)).square().sum((-1, -2)).mean()
        return -(target.unsqueeze(-3) * predictions.log_softmax(-1)).sum((-1, -2, -3)).mean()


class Qflex(nn.Module):
    def __init__(self, cfg: QflexConfig, policy_dim: int, critic_dim: int, action_dim: int,
                 reward_groups: tuple[str, ...], num_envs: int,
                 reward_ranges: tuple[tuple[float, float], ...] | None = None,
                 device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.cfg, self.reward_groups, self.num_envs = cfg, reward_groups, num_envs
        self.action_dim = action_dim
        self.noise = None if cfg.noise is None else ColoredNoise(cfg.noise, action_dim, num_envs, device)
        self.actor = Actor(policy_dim, action_dim, cfg.actor_hidden, cfg.actor_architecture, cfg.residual_norm,
                           min_std=cfg.min_std,
                           init_std=cfg.max_std if cfg.init_std is None else cfg.init_std)
        # One head per reward group plus a final head for the soft entropy bonus.
        self.critic = Critic(cfg, critic_dim, action_dim, len(reward_groups) + 1)
        self.flow = Flow(
            policy_dim, action_dim, cfg.flow_hidden, cfg.flow_architecture, cfg.residual_norm,
        ) if cfg.exploration == "flow" else None
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.policy_norm = EmpiricalNormalization(policy_dim)
        self.critic_norm = EmpiricalNormalization(critic_dim)
        # Per-step bounds of each summed reward group; without an MDP, rewards are at most one.
        ranges = reward_ranges if reward_ranges is not None else ((-math.inf, 1.0),) * len(reward_groups)
        if len(ranges) != len(reward_groups):
            raise ValueError("Reward ranges must match reward groups")
        if not all(math.isfinite(high) for _, high in ranges):
            raise ValueError("Qflex requires finite reward upper bounds")
        # One vectorized normalizer with a column per reward group.
        self.return_norm = RewardNormalization(
            cfg.gamma, tuple(max(high, 0.0) or 1.0 for _, high in ranges),
        ) if cfg.normalize_reward else None
        # One column for the summed reward of all groups, so groups keep their true weights.
        self.value_norm = RewardNormalization(
            cfg.gamma, sum(max(high, 0.0) for _, high in ranges) or 1.0,
        ) if cfg.normalize_policy_value else None
        # Values of discounted rewards lie between the smallest and largest of zero
        # (termination) and the per-step bounds. The entropy head adapts at both ends.
        self.value_support = None if cfg.critic == "scalar" else ValueSupport(
            [(min(low, 0.0), max(high, 0.0)) for low, high in ranges] + [(-math.inf, math.inf)],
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
        self.flow_optimizer = build_optimizer(
            self.flow, lr=cfg.lr, kind=optimizer_kind, capturable=capture,
        ) if self.flow is not None else None
        self.alpha_optimizer = torch.optim.Adam(
            [self.log_alpha], lr=cfg.alpha_lr, capturable=capture,
        ) if cfg.entropy_strategy == "adam" else None
        self.target_entropy = 0.5 * action_dim * math.log(
            2 * math.pi * math.e * cfg.target_entropy_sigma ** 2
        )
        self.entropy_scale = 1 / math.sqrt(action_dim)
        self.replay = None
        self.episode_stats = EpisodeStats()
        self.prior = None
        self._critic_update = CapturedUpdate(
            self._update_critic_batch, self, self.critic_optimizer, capture, label="Qflex critic",
        )
        actor_optimizers = [self.actor_optimizer]
        if cfg.entropy and self.alpha_optimizer is not None:
            actor_optimizers.append(self.alpha_optimizer)
        if self.flow_optimizer is not None:
            actor_optimizers.append(self.flow_optimizer)
        self._actor_update = CapturedUpdate(
            self._update_actor_batch, self, actor_optimizers, capture, label="Qflex actor/flow",
        )

    @property
    def device(self) -> torch.device:
        return self.log_alpha.device

    def _support(self) -> torch.Tensor | None:
        return None if self.value_support is None else self.value_support()

    def _alpha(self) -> torch.Tensor:
        """Detached entropy temperature; zero when entropy regularization is disabled."""
        alpha = self.log_alpha.exp().detach()
        return alpha if self.cfg.entropy else torch.zeros_like(alpha)

    def training_state_dict(self) -> dict:
        state = {"policy": self.state_dict(), "actor_optimizer": self.actor_optimizer.state_dict(),
                 "critic_optimizer": self.critic_optimizer.state_dict(),
                 **({"alpha_optimizer": self.alpha_optimizer.state_dict()}
                   if self.alpha_optimizer is not None else {})}
        if self.flow_optimizer is not None:
            state["flow_optimizer"] = self.flow_optimizer.state_dict()
        return state

    def load_training_state_dict(self, state: dict) -> None:
        self.load_state_dict(state["policy"])
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        if self.flow_optimizer is not None:
            self.flow_optimizer.load_state_dict(state["flow_optimizer"])
        if self.alpha_optimizer is not None:
            self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        self._critic_update.reset()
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
        if self.flow is not None:
            action = self.flow.integrate(normalized, action, self.cfg.flow_steps)
        elif self.cfg.exploration == "ascent" and not deterministic:
            critic_obs = self.critic_norm.normalize(stack_groups(tensordict["observation"], self.cfg.critic_obs_keys))
            action = self._improve_actions(critic_obs, action)
        tensordict["action"] = action
        return tensordict

    @torch.no_grad()
    def collect(self, env: "StatefulEnvironment", carry: TensorDict) -> tuple[TensorDict, CollectionStats]:
        return self._collect(env, self.cfg.update_every, carry)

    def _collect(self, env: "StatefulEnvironment", steps: int, carry: TensorDict) -> tuple[TensorDict, CollectionStats]:
        if self.replay is None:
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
        carry, stats = collect_rollout(env, self, steps, carry, self.episode_stats)
        for norm, moments in zip((self.policy_norm, self.critic_norm), self._observation_moments, strict=True):
            norm.sum.mul_(norm.decay).add_(moments[0])
            norm.sum_sq.mul_(norm.decay).add_(moments[1])
            norm.count.mul_(norm.decay).add_(steps * env.num_envs)
        return carry, stats

    def warmup(self, env: "StatefulEnvironment", carry: TensorDict) -> tuple[TensorDict, CollectionStats]:
        return self._collect(env, max(self.cfg.warmup_steps, self.cfg.n_steps), carry)

    @torch.no_grad()
    def record(self, transition: TensorDict) -> None:
        row = transition.select(
            "observation", "action", ("mdp_state", "episode_step"),
            ("next", "observation"), ("next", "reward"), ("next", "terminated"), ("next", "done"),
        )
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

    def _update(self, *, diagnostics: bool = False) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        batch, online_count = sample_replay_mix(
            self.replay, self.prior, cfg.batch_size, cfg.prior_data_ratio, cfg.n_steps,
        )
        noise_shape = (batch.shape[0], self.action_dim)
        batch["target_action_noise"] = torch.randn(noise_shape, device=self.device).unsqueeze(1).expand(-1, cfg.n_steps, -1)
        batch["target_smoothing_noise"] = torch.randn(noise_shape, device=self.device).unsqueeze(1).expand(-1, cfg.n_steps, -1)
        metrics = dict(self._critic_update(batch).items())
        if diagnostics and cfg.n_steps > 1 and online_count:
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

        def value(sample: torch.Tensor) -> torch.Tensor:
            return (self._policy_value(critic_obs, sample)[..., :-1] * to_raw).sum(-1)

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
        discounted averages of raw reward per step and lie within the reward
        group's per-step bounds, where categorical supports anchor. With
        normalize_reward (scalar critics only), D is the running std of
        discounted real returns. The actor converts every task head back with
        Q * D * (1 - gamma), as do the logged values.
        """
        if not self.cfg.normalize_reward:
            return torch.full((len(self.reward_groups),), 1 / (1 - self.cfg.gamma), device=self.device)
        return self.return_norm.scale()

    def _policy_value(self, critic_obs: torch.Tensor, action: torch.Tensor, critic: Critic | None = None) -> torch.Tensor:
        """Critic-unit values of ``critic`` (default online), ensemble-reduced: [batch, groups + 1].

        The last column is the entropy-bonus head.
        """
        critic = self.critic if critic is None else critic
        return aggregate_critics(critic.values(critic(critic_obs, action), self._support()), self.cfg.policy_q_aggregation)

    def _soft_value(self, critic_obs: torch.Tensor, action: torch.Tensor, critic: Critic | None = None) -> torch.Tensor:
        """Soft value [batch, 1] in the actor's units (see _value_scale)."""
        return (self._policy_value(critic_obs, action, critic) * self._value_scale()).sum(-1, keepdim=True)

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

    def _update_critic_batch(self, batch: TensorDict) -> TensorDict:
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
        with torch.no_grad():
            distribution = self.actor_target.distribution(policy_next)
            action_next = distribution.mean + distribution.stddev * batch["target_action_noise"][:, 0]
            log_prob = distribution.log_prob(action_next).sum(-1, keepdim=True)
            entropy = -self._alpha() * log_prob * self.entropy_scale
            bonus = torch.cat((torch.zeros_like(reward[..., :-1]), entropy), -1)
            noise = batch["target_smoothing_noise"][:, 0].clamp(-3, 3) * cfg.target_action_noise
            predictions = self.critic_target(critic_next, action_next + noise)
            target, scalar_target = self.critic_target.target(
                predictions, reward + discount * bonus, discount, support,
            )
        predictions = self.critic(obs, batch["action"][:, 0])
        loss_q = self.critic.loss(predictions, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss_q.backward()
        average_gradients(self.critic.parameters())
        critic_grad = nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
        self.critic_optimizer.step()
        with torch.no_grad():
            for source, target_param in zip(self.critic.parameters(), self.critic_target.parameters(), strict=True):
                target_param.lerp_(source, cfg.tau_critic)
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
            "reward/scale": divisor.mean(),
        }
        if self.value_support is not None:
            # Fraction of scalar targets outside the support that built them, then the updated ends.
            # Windows ending in termination do not bootstrap; the support covers all of them.
            metrics["critic/support_clip"] = self.value_support.update(scalar_target, discount == 0)
            edges = self.value_support.edges()
            for index, name in enumerate((*self.reward_groups, "entropy")):
                metrics[f"critic/support_low/{name}"] = edges[index, 0]
                metrics[f"critic/support_high/{name}"] = edges[index, 1]
        return TensorDict(metrics, batch_size=[])

    def _improve_actions(self, critic_obs: torch.Tensor, initial: torch.Tensor) -> torch.Tensor:
        """Scale-free gradient ascent on the actor objective, projected to max_displacement.

        ``torch.func.grad`` differentiates only the actions, never accumulates
        parameter gradients, and works under ``no_grad`` and ``torch.compile``.
        """
        cfg = self.cfg
        critic_obs, initial = critic_obs.detach(), initial.detach()

        def objective(action: torch.Tensor) -> torch.Tensor:
            return self._soft_value(critic_obs, action).sum()

        action = initial
        for _ in range(cfg.ascent_steps):
            gradient = torch.func.grad(objective)(action)
            rms = gradient.square().sum(-1).mean().sqrt().clamp_min(1e-12)
            displacement = action + cfg.ascent_step_size * gradient / rms - initial
            norm = displacement.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            action = initial + displacement * (cfg.max_displacement / norm).clamp_max(1)
        return action

    def _update_actor(self, *, diagnostics: bool = False) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        batch, online_count = sample_replay_mix(self.replay, self.prior, cfg.batch_size, cfg.prior_data_ratio, 1)
        batch = batch[:, 0]
        batch["policy_noise"] = torch.randn(batch.shape[0], self.action_dim, device=self.device)
        batch["flow_time"] = torch.rand(batch.shape[0], 1, device=self.device)
        result = self._actor_update(batch)
        metrics = {key: value for key, value in result.items() if key != "executed_action"}
        if diagnostics and self.prior is not None and online_count < batch.shape[0]:
            with torch.no_grad():
                critic_obs = self.critic_norm.normalize(stack_groups(batch["observation"], cfg.critic_obs_keys))
                # Evaluate the executed policy: the flow transport of the Gaussian sample.
                action = result["executed_action"]
                group_q = self._policy_value(critic_obs[online_count:], action[online_count:])
                # Raw reward units times 1 - gamma, like the critic value logs.
                returns = batch["return_to_go"][online_count:] * (1 - cfg.gamma)
                complete = batch["return_complete"][online_count:].float()
                advantage = group_q[..., :-1] * self._reward_divisor() * (1 - cfg.gamma) - returns
                denominator = complete.sum().clamp_min(1)
                metrics["prior/return_complete_fraction"] = complete.mean()
                metrics["prior/online_advantage"] = (advantage.sum(-1, keepdim=True) * complete).sum() / denominator
                for index, name in enumerate(self.reward_groups):
                    metrics[f"prior/online_advantage/{name}"] = (
                        advantage[:, index:index + 1] * complete
                    ).sum() / denominator
        return metrics

    def _update_actor_batch(self, batch: TensorDict) -> TensorDict:
        cfg = self.cfg
        policy_obs = self.policy_norm.normalize(stack_groups(batch["observation"], cfg.policy_obs_keys))
        critic_obs = self.critic_norm.normalize(stack_groups(batch["observation"], cfg.critic_obs_keys))
        distribution = self.actor.distribution(policy_obs)
        action = distribution.mean + distribution.stddev * batch["policy_noise"]
        log_prob = distribution.log_prob(action).sum(-1, keepdim=True)
        entropy = distribution.entropy().sum(-1, keepdim=True).mean()
        # Ascent and diagnostics keep the online critic; only the actor loss can use the target.
        critic = self.critic if cfg.policy_q_source == "online" else self.critic_target
        with hold_out_net(critic):
            values = self._soft_value(critic_obs, action, critic)
            mean = distribution.mean
            loss = (self._alpha() * log_prob * self.entropy_scale - values
                    + 0.01 * (mean / cfg.soft_bound).pow(6).sum(-1, keepdim=True)
                    + std_ceiling_penalty(distribution.stddev, cfg.max_std)).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            average_gradients(self.actor.parameters())
            actor_grad = nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.max_grad_norm)
            self.actor_optimizer.step()
        # Per-dimension gap between the exact Gaussian entropy and its target.
        entropy_gap = (entropy.detach() - self.target_entropy) / self.action_dim
        metrics = {"actor/loss": loss.detach(), "actor/alpha": self._alpha(),
                   "actor/entropy": entropy.detach(), "actor/entropy_gap": entropy_gap,
                   "actor/grad_norm": actor_grad}
        if self.value_norm is not None:
            # S, the raw discounted-return std dividing the actor's task values.
            metrics["actor/value_scale"] = self.value_norm.scale()[0]
        # Guided exploration uses the same pre-update Gaussian sample and mean.
        metrics.update(self._explore(policy_obs.detach(), critic_obs.detach(), mean.detach(),
                                     action.detach(), batch["flow_time"]))
        if cfg.entropy and cfg.entropy_strategy == "adam":
            alpha_loss = -(self.log_alpha.exp() * (log_prob.detach() + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            average_gradients([self.log_alpha])
            self.alpha_optimizer.step()
        elif cfg.entropy:
            with torch.no_grad():
                self.log_alpha.sub_(cfg.alpha_gain * entropy_gap)
        with torch.no_grad():
            for source, target_param in zip(self.actor.parameters(), self.actor_target.parameters(), strict=True):
                target_param.lerp_(source, cfg.tau_actor)
        return TensorDict(metrics, batch_size=[])

    def _explore(self, policy_obs: torch.Tensor, critic_obs: torch.Tensor, mean: torch.Tensor,
                 initial: torch.Tensor, time: torch.Tensor) -> dict[str, torch.Tensor]:
        """Fit the flow when enabled and report the guided-exploration diagnostics.

        Values use the logging units, raw reward times 1 - gamma summed over groups.
        ``executed_action`` is the action this mode would execute for ``initial``.
        """
        cfg = self.cfg
        metrics = {}
        executed = initial
        if cfg.exploration != "gaussian":
            endpoint = self._improve_actions(critic_obs, initial)
            executed = endpoint
        if self.flow is not None:
            # Straight-line flow matching from Gaussian samples to their ascent endpoints.
            velocity = self.flow(policy_obs, initial.lerp(endpoint, time), time)
            loss = (velocity - (endpoint - initial)).square().sum(-1).mean()
            self.flow_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            average_gradients(self.flow.parameters())
            metrics["flow/grad_norm"] = nn.utils.clip_grad_norm_(self.flow.parameters(), cfg.max_grad_norm)
            self.flow_optimizer.step()
            metrics["flow/loss"] = loss.detach()
        with torch.no_grad():
            to_raw = self._reward_divisor() * (1 - cfg.gamma)

            def logged(action: torch.Tensor) -> torch.Tensor:
                return (self._policy_value(critic_obs, action)[..., :-1] * to_raw).sum(-1)

            base = logged(initial)
            # Value the Gaussian noise gives up relative to the mean.
            metrics["explore/noise_cost"] = (logged(mean) - base).mean()
            if cfg.exploration != "gaussian":
                metrics["explore/ascent_gain"] = (logged(endpoint) - base).mean()
                metrics["explore/ascent_displacement"] = (endpoint - initial).norm(dim=-1).mean()
            if self.flow is not None:
                executed = self.flow.integrate(policy_obs, initial, cfg.flow_steps)
                metrics["explore/flow_gain"] = (logged(executed) - base).mean()
                metrics["explore/flow_displacement"] = (executed - initial).norm(dim=-1).mean()
        metrics["executed_action"] = executed
        return metrics

    def train_op(self) -> dict[str, float]:
        updates = self.cfg.update_every * self.cfg.utd_ratio
        for index in range(updates):
            metrics = self._update(diagnostics=index == updates - 1)
        for iteration in range(self.cfg.update_every):
            metrics.update(self._update_actor(diagnostics=iteration == self.cfg.update_every - 1))
        values = torch.stack(tuple(metrics.values())).cpu().tolist()
        return {**dict(zip(metrics, values, strict=True)), "replay/steps": float(self.replay.filled)}
