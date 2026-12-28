"""Online soft actor-critic with per-reward-group ensemble critics."""

import copy
import math
from dataclasses import dataclass
from functools import partial
from typing import ClassVar, Literal, TYPE_CHECKING

import torch
from tensordict import TensorDict
from torch import nn

from newrl.algos.common.actor_loss import ActorLossOutput, CriticFeedback, build_actor_loss, validate_actor_loss
from newrl.algos.common.batch import group_width, stack_groups
from newrl.algos.common.capture import CapturedUpdate
from newrl.algos.common.critics import CRITICS, build_critic
from newrl.algos.common.experience import OffPolicyExperience
from newrl.algos.common.noise import ColoredNoise, ColoredNoiseConfig
from newrl.algos.common.modules import (
    BODY_ARCHITECTURES, RESIDUAL_NORMS, BodyArchitecture, GaussianActor, ResidualNorm, hold_out_net,
)
from newrl.algos.common.normalization import EmpiricalNormalization
from newrl.algos.common.optimizer import build_optimizer
from newrl.algos.common.policy_evaluation import CRITIC_AGGREGATIONS, CriticAggregation, n_step_return
from newrl.core.learners import CollectionStats
from newrl.algos.common.prior import prior_advantages
from newrl.algos.common.replay import replay_value_means
from newrl.algos.common.reward_units import RewardUnits
from newrl.algos.common.support import ValueSupport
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
    # Actor optimizer steps per sampled batch, all with the same policy noise.
    actor_epochs: int = 1
    # Zero differentiates the critic again at every step. A positive value evaluates it once and regresses the sampled
    # actions onto targets this RMS distance along its gradient, in action units.
    actor_target_step: float = 0.0
    critic: Literal["scalar", "c51", "classification", "quantile"] = "c51"
    num_critics: int = 2
    # Ensemble reduction for Bellman targets and for the actor objective.
    target_q_aggregation: CriticAggregation = "min"
    policy_q_aggregation: CriticAggregation = "mean"
    # Critic differentiated by the actor loss: the live critic, or its Polyak-averaged target.
    policy_q_source: Literal["online", "target"] = "online"
    # Categorical atoms, or predicted quantiles, per head. The quantile loss compares all pairs; use about 32 there.
    num_atoms: int = 101
    # Uniform categorical support per head, in raw reward per step (see RewardUnits.divisor).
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
    actor_architecture: BodyArchitecture = "residual"
    critic_architecture: BodyArchitecture = "residual"
    residual_norm: ResidualNorm = "rms"
    actor_hidden: tuple[int, ...] = (384, 384)
    critic_hidden: tuple[int, ...] = (512, 512)
    # Scale scalar-critic rewards by the running return std. Categorical critics
    # use fixed units so their anchored supports stay put.
    normalize_reward: bool = False
    # Divide the actor's task values by the running std of the discounted total
    # return, which makes alpha dimensionless (see RewardUnits.actor_scale).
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
        if self.critic not in CRITICS:
            raise ValueError("Unknown SAC critic")
        if self.policy_q_source not in ("online", "target"):
            raise ValueError(f"{self.algo_id} policy_q_source must be online or target")
        if self.target_q_aggregation not in CRITIC_AGGREGATIONS:
            raise ValueError("target_q_aggregation must be min or mean")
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
        validate_actor_loss(self)
        init_std = self.max_std if self.init_std is None else self.init_std
        if not 0 < self.min_std < init_std <= self.max_std:
            raise ValueError(f"{self.algo_id} requires 0 < min_std < init_std <= max_std")
        for architecture, hidden in ((self.actor_architecture, self.actor_hidden),
                                     (self.critic_architecture, self.critic_hidden)):
            if architecture not in BODY_ARCHITECTURES:
                raise ValueError("Unknown SAC network architecture")
            if not hidden or min(hidden) < 1:
                raise ValueError("SAC networks require positive hidden widths")
            if architecture != "mlp" and len(set(hidden)) != 1:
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


class SAC(nn.Module):
    def __init__(self, cfg: SACConfig, policy_dim: int, critic_dim: int, action_dim: int,
                 reward_groups: tuple[str, ...], num_envs: int,
                 return_bounds: tuple[tuple[float, float], ...] | None = None,
                 device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.cfg, self.reward_groups, self.num_envs = cfg, reward_groups, num_envs
        self.action_dim = action_dim
        self.noise = None if cfg.noise is None else ColoredNoise(cfg.noise, action_dim, num_envs, device)
        self.actor = GaussianActor(
            policy_dim, action_dim, cfg.actor_hidden, cfg.actor_architecture, cfg.residual_norm,
            min_std=cfg.min_std, init_std=cfg.max_std if cfg.init_std is None else cfg.init_std,
        )
        # One head per reward group plus a final head for the soft entropy bonus.
        self.critic = build_critic(cfg, critic_dim, action_dim, len(reward_groups) + 1)
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.policy_norm = EmpiricalNormalization(policy_dim)
        self.critic_norm = EmpiricalNormalization(critic_dim)
        self.units = RewardUnits(
            reward_groups, return_bounds, cfg.gamma, normalize_reward=cfg.normalize_reward,
            normalize_policy_value=cfg.normalize_policy_value, device=device,
        )
        self.return_norm, self.value_norm = self.units.return_norm, self.units.value_norm
        self.value_support = None if cfg.critic in ("scalar", "quantile") else ValueSupport(
            self.units.critic_bounds, cfg.num_atoms, margin=cfg.support_margin, quantile=cfg.support_quantile,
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
        self.actor_loss = build_actor_loss(cfg, self.entropy_scale)
        self.experience = OffPolicyExperience(
            num_envs, action_dim, window=cfg.n_steps, buffer_steps=cfg.buffer_steps,
            policy_norm=self.policy_norm, critic_norm=self.critic_norm,
            policy_obs_keys=cfg.policy_obs_keys, critic_obs_keys=cfg.critic_obs_keys,
            device=self.device, symmetry_augmentation=cfg.symmetry_augmentation, units=self.units,
            her_ratio=cfg.her_ratio,
            prior_data=cfg.prior_data, prior_data_ratio=cfg.prior_data_ratio,
            prior_reset_probability=cfg.prior_reset_probability,
            prior_fraction=cfg.prior_fraction, prior_fraction_seed=cfg.prior_fraction_seed,
        )
        self.episode_stats = self.experience.episode_stats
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

    def use_ema_actor(self) -> None:
        """Act with the Polyak-averaged actor, for playback and evaluation."""
        self.actor.load_state_dict(self.actor_target.state_dict())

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
        return self.experience.collect(env, self, self.cfg.update_every, carry)

    def warmup(self, env: "StatefulEnvironment", carry: TensorDict) -> tuple[TensorDict, CollectionStats]:
        return self.experience.collect(env, self, max(self.cfg.warmup_steps, self.cfg.n_steps), carry)

    @torch.no_grad()
    def record(self, transition: TensorDict) -> None:
        self.experience.record(transition)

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
        to_raw = self.units.divisor() * (1 - cfg.gamma)

        support = self._support()

        def value(sample: torch.Tensor) -> torch.Tensor:
            q = self.actor_loss.aggregate(self.critic.values(self.critic(critic_obs, sample), support))
            return (q[..., :-1] * to_raw).sum(-1)

        advantage = value(action) - value(distribution.sample())
        discount = cfg.gamma ** torch.arange(1, cfg.n_steps, device=self.device, dtype=advantage.dtype)
        bias = (advantage * discount * valid).sum(-1)
        return {
            "critic/action_mismatch_z": (mismatch * valid).sum() / valid.sum().clamp_min(1),
            "critic/nstep_bias": bias.mean(),
            "critic/nstep_bias_abs": bias.abs().mean(),
        }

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
        return self.critic.loss(predictions, target).mean(), predictions.detach(), scalar_target, clipped

    def _update_critic_batch(self, batch: TensorDict, *, diagnostics: bool = True) -> TensorDict:
        """Take one critic step. ``diagnostics=False`` returns only the loss; the learned state is identical."""
        cfg = self.cfg
        divisor = self.units.divisor()
        support = self._support()
        reward = self.units.critic_rewards(batch["next", "reward"])
        reward, discount, index = n_step_return(
            reward, batch["next", "terminated"], batch["next", "done"], batch["valid"],
            gamma=cfg.gamma,
        )
        rows = torch.arange(batch.shape[0], device=self.device)
        # Index only the successor observations; indexing the whole batch copies fields the update never reads.
        last = batch.select(("next", "observation"))[rows, index]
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
        head_names = (*self.reward_groups, "entropy")
        # The critic body is shared, so the output projection is the cheapest stable
        # proxy for which head drives clipping.
        head_grad_norms = self.critic.head_norms(head_names, "critic/grad_norm", gradient=True) if diagnostics else {}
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
            head_weight_norms = self.critic.weight_norms(head_names)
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
            **replay_value_means(value, cfg.batch_size, self.experience.prior_ratio),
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
        result = self._actor_update(batch)
        metrics = {key: value for key, value in result.items() if key != "action"}
        if self.value_norm is not None:
            # S, the raw discounted-return std dividing the actor's task values.
            metrics["actor/value_scale"] = self.value_norm.scale()[0]
        if diagnostics and self.experience.prior is not None and online_count < batch.shape[0]:
            metrics.update(prior_advantages(
                self, batch[online_count:], result["action"][online_count:], self.actor_loss.aggregate,
            ))
        return metrics

    def _actor_loss(
        self,
        policy_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        policy_noise: torch.Tensor,
        support: torch.Tensor | None,
        value_scale: torch.Tensor,
        feedback: CriticFeedback | None = None,
    ) -> ActorLossOutput:
        cfg = self.cfg
        critic = self.critic if cfg.policy_q_source == "online" else self.critic_target
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_bf16):
            mean, std = self.actor(policy_obs)

        def critic_values(action: torch.Tensor) -> torch.Tensor:
            """``[batch, critics, heads]``: each task head at its true weight, then the entropy head."""
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self._use_bf16):
                predictions = critic(critic_obs, action, per_critic=cfg.critic_agreement)
            return critic.values(predictions.float(), support) * value_scale

        return self.actor_loss(mean.float(), std.float(), policy_noise, self.log_alpha.exp().detach(),
                               critic_values, feedback)

    def _step_actor(self, loss: torch.Tensor) -> torch.Tensor:
        """Take one clipped optimizer step and return the gradient norm before clipping."""
        self.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        average_gradients(self.actor.parameters())
        norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
        self.actor_optimizer.step()
        self._post_actor_update()
        return norm

    def _update_actor_batch(self, batch: TensorDict) -> TensorDict:
        cfg = self.cfg
        policy_obs = self.policy_norm.normalize(stack_groups(batch["observation"], cfg.policy_obs_keys))
        critic_obs = self.critic_norm.normalize(stack_groups(batch["observation"], cfg.critic_obs_keys))
        critic = self.critic if cfg.policy_q_source == "online" else self.critic_target
        inputs = policy_obs, critic_obs, batch["policy_noise"], self._support(), self.units.actor_scale()
        with hold_out_net(critic):
            first = self._actor_loss_fn(*inputs)
            actor_grad = self._step_actor(first.loss)
            last = first
            for _ in range(cfg.actor_epochs - 1):
                feedback = first.feedback if self.actor_loss.reuses_feedback else None
                last = self._actor_loss_fn(*inputs, feedback)
                self._step_actor(last.loss)
        # The temperature update and metrics describe the policy before its first step.
        loss, log_prob, entropy, action, _ = first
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
        metrics = {"actor/loss": loss.detach(), "actor/alpha": self.log_alpha.exp().detach(),
                   "actor/entropy": entropy, "actor/entropy_gap": entropy_gap, "actor/grad_norm": actor_grad}
        if cfg.actor_epochs > 1:
            # RMS movement of the sampled actions, up to the last step.
            metrics["actor/action_shift"] = (last.action - action).square().mean().sqrt()
        return TensorDict({**metrics, "action": action}, batch_size=[])

    def train_op(self) -> dict[str, float]:
        cfg = self.cfg
        her_metrics = {}
        updates = cfg.update_every * cfg.utd_ratio
        critic_batches, critic_online = self.experience.sample(
            cfg.batch_size, cfg.n_steps, updates, metrics=her_metrics,
        )
        action_noises = torch.randn(updates, critic_batches[0].shape[0], 1, self.action_dim, device=self.device)
        smoothing_noises = torch.randn(updates, critic_batches[0].shape[0], 1, self.action_dim, device=self.device)
        for index, critic_batch in enumerate(critic_batches):
            critic_batch["target_action_noise"] = action_noises[index].expand(-1, cfg.n_steps, -1)
            critic_batch["target_smoothing_noise"] = smoothing_noises[index].expand(-1, cfg.n_steps, -1)
            metrics = self._update_critic(
                critic_batch, critic_online, diagnostics=index == updates - 1,
            )
        metrics.update(her_metrics)
        actor_batches, actor_online = self.experience.sample(cfg.batch_size, 1, cfg.update_every)
        policy_noises = torch.randn(cfg.update_every, actor_batches[0].shape[0], self.action_dim, device=self.device)
        for iteration, actor_batch in enumerate(actor_batches):
            actor_batch = actor_batch[:, 0]
            actor_batch["policy_noise"] = policy_noises[iteration]
            metrics.update(self._update_actor(
                actor_batch, actor_online, diagnostics=iteration == cfg.update_every - 1,
            ))
        values = torch.stack(tuple(metrics.values())).cpu().tolist()
        return {**dict(zip(metrics, values, strict=True)), "replay/steps": float(self.experience.replay.filled)}
