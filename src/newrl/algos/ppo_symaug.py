"""Clipped PPO with mirror-equivariant Gaussian policy regularization.

The batch schema lives in ``algos.common.batch``. The trainer owns collection.
"""

from contextlib import nullcontext
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import ClassVar, TYPE_CHECKING

import torch
from tensordict import TensorDict
from torch import nn
from torch.nn import functional as F

from newrl.core.learners import CollectionStats, EncoderConfig
from .common.replay import ReplayBuffer
from .common.batch import (
    ACTION,
    ACTION_LOG_PROB,
    BATCH_KEYS,
    CRITIC_OBSERVATION,
    DONE,
    NEXT_VALUE,
    VALUE,
    record_values,
    POLICY_OBSERVATION,
    TERMINATED,
    aggregate_reward,
    collect_metrics,
    group_width,
    minibatches,
    paired_minibatch,
    stack_groups,
)
from .common.capture import CapturedUpdate
from .common.encoders import ExteroEncoder, default_encoders, spatial_shapes
from .common.modules import NormalActor, PPOBackbone, Value
from .common.normalization import EmpiricalNormalization, ReturnNormalization
from .common.optimizer import build_optimizer
from .common.policy_evaluation import clip_bounds, generalized_advantage
from newrl.utils.config import cs  # noqa: E402
from newrl.utils.profiling import StageProfiler
from newrl.algos.rollout import EpisodeStats, collect_rollout
from newrl.algos.common.gradient_snr import GradientSNR
from newrl.utils.distributed import average_gradients, average_metrics
from newrl.utils.symmetry import SymmetryTransform

if TYPE_CHECKING:
    from newrl.core.env import StatefulEnvironment

_ACTIVATIONS = {
    "mish": nn.Mish,
    "relu": nn.ReLU,
    "elu": nn.ELU,
    "silu": nn.SiLU,
}


@dataclass
class PPOSymAugConfig:
    # Registry identifier used to select the algorithm.
    algo_id: ClassVar[str] = "ppo_symaug"
    # Display name for runs and logs.
    name: str = "ppo_symaug"
    # Environment steps per world collected before each update.
    update_every: int = 32
    observation_decay: float = 0.9999
    gradient_snr: bool = True
    # Passes over the rollout per update.
    num_epochs: int = 2
    # Minibatches per epoch.
    num_minibatches: int = 8
    # Learning rate for the actor and critic optimizer.
    lr: float = 5e-4
    # Optimizer weight decay.
    weight_decay: float = 0.01
    # Use Muon for eligible matrices and AdamW for the remaining parameters.
    muon: bool = False
    # Capture each CUDA minibatch after warmup.
    capture_update: bool = True
    # Compile the forward pass and loss of each CUDA minibatch.
    compile_update: bool = True
    # Precision of the actor and critic trunks on CUDA: "bf16" or "none". Output layers stay FP32.
    amp: str | None = "bf16"
    # Per-step reward discount.
    gamma: float = 0.99
    # Generalized advantage estimation trace decay.
    lam: float = 0.95
    # Ratio clip around one, as a symmetric width or (lower, upper) widths.
    clip_eps: float | tuple[float, float] = 0.2
    # Coefficient of the entropy bonus in the actor loss.
    entropy_coef: float = 0.002
    # Weight of the critic regression loss.
    value_coef: float = 1.0
    # Maximum gradient norm, applied separately to actor and critic.
    max_grad_norm: float = 1.0
    # Floor the summed per-step reward at zero before computing returns.
    clamp_reward: bool = False
    # Scale rewards by the RMS of real discounted returns.
    normalize_reward: bool = False
    backbone: PPOBackbone = field(default_factory=PPOBackbone)
    # Hidden layer widths of the actor.
    actor_hidden: tuple[int, ...] = (512, 512, 256)
    # Hidden layer widths of the critic.
    critic_hidden: tuple[int, ...] = (512, 512, 256)
    # Hidden layer activation name.
    activation: str = "mish"
    # Lower bound on the Gaussian standard deviation.
    min_std: float = 1e-2
    # Upper bound on the Gaussian standard deviation.
    max_std: float = 1.0

    # Observation groups concatenated in order for the actor.
    policy_obs_keys: tuple[str, ...] = ("proprio", "privileged", "command")
    # Observation groups concatenated in order for the critic.
    critic_obs_keys: tuple[str, ...] = ("proprio", "privileged", "command")
    # Only spatial groups present in the task are built, in mapping order.
    policy_encoders: dict[str, EncoderConfig] = field(
        default_factory=default_encoders, metadata={"item_preset_group": "policy_encoder"},
    )
    critic_encoders: dict[str, EncoderConfig] = field(
        default_factory=default_encoders, metadata={"item_preset_group": "critic_encoder"},
    )
    # Collect timing metrics for the learner update.
    profile: bool = False
    # Mirror augmentation is always applied. This only weights the optional equivariance loss.
    symmetry_coef: float = 0.1

    def __post_init__(self) -> None:
        if not 0 < self.observation_decay <= 1:
            raise ValueError("observation_decay must be in (0, 1]")
        if self.update_every < 1 or self.num_epochs < 1 or self.num_minibatches < 1:
            raise ValueError(
                "update_every, num_epochs, and num_minibatches must be positive"
            )
        if not 0.0 <= self.gamma < 1.0 or not 0.0 <= self.lam <= 1.0:
            raise ValueError("gamma must be in [0, 1) and lam in [0, 1]")
        if self.activation not in _ACTIVATIONS:
            raise ValueError(
                f"Unknown activation {self.activation!r}; expected one of {tuple(_ACTIVATIONS)}"
            )
        if self.amp is None:
            self.amp = "none"
        if self.amp not in ("none", "bf16"):
            raise ValueError("amp must be 'none' or 'bf16'")
        clip_bounds(self.clip_eps)
        if not isfinite(self.symmetry_coef) or self.symmetry_coef < 0.0:
            raise ValueError("symmetry_coef must be finite and nonnegative")

    def build(self, env: "StatefulEnvironment") -> "PPOSymAug":
        return PPOSymAug(
            self,
            policy_dim=group_width(env.mdp, self.policy_obs_keys),
            critic_dim=group_width(env.mdp, self.critic_obs_keys),
            policy_extero=spatial_shapes(env.mdp, self.policy_encoders),
            critic_extero=spatial_shapes(env.mdp, self.critic_encoders),
            action_dim=env.action_dim,
            env=env,
            observation_mirror=env.observation_symmetry_transform(self.policy_obs_keys),
            critic_observation_mirror=env.observation_symmetry_transform(self.critic_obs_keys),
            extero_mirrors={
                name: env.observation_symmetry_transform((name,))
                for name in (spatial_shapes(env.mdp, self.policy_encoders) | spatial_shapes(env.mdp, self.critic_encoders))
            },
            action_mirror=env.scene.action_symmetry_transform(),
            device=env.device,
        )


cs.store(PPOSymAugConfig.algo_id, PPOSymAugConfig(), group="algo")


# Batch key holding raw spatial observation groups in compact dtypes.
EXTERO = "extero"


class PPOSymAug(nn.Module):
    def __init__(
        self,
        cfg: PPOSymAugConfig,
        *,
        policy_dim: int,
        critic_dim: int,
        action_dim: int,
        env: "StatefulEnvironment | None" = None,
        policy_extero: Mapping[str, torch.Size] | None = None,
        critic_extero: Mapping[str, torch.Size] | None = None,
        observation_mirror: SymmetryTransform,
        critic_observation_mirror: SymmetryTransform,
        action_mirror: SymmetryTransform,
        extero_mirrors: Mapping[str, SymmetryTransform] | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.rollout: ReplayBuffer | None = None
        self.episode_stats = EpisodeStats()
        self.observation_mirror = observation_mirror
        self.critic_observation_mirror = critic_observation_mirror
        self.action_mirror = action_mirror
        activation = _ACTIVATIONS[cfg.activation]
        self.clip_eps = clip_bounds(cfg.clip_eps)
        policy_extero, critic_extero = dict(policy_extero or {}), dict(critic_extero or {})
        self.policy_extero = ExteroEncoder(
            policy_extero, cfg.policy_encoders, vector_dim=policy_dim, obs_keys=cfg.policy_obs_keys, env=env,
        )
        self.critic_extero = ExteroEncoder(
            critic_extero, cfg.critic_encoders, vector_dim=critic_dim, obs_keys=cfg.critic_obs_keys, env=env,
        )
        self.actor = NormalActor(
            policy_dim + self.policy_extero.width,
            action_dim,
            cfg.actor_hidden,
            activation,
            backbone=cfg.backbone,
            min_std=cfg.min_std,
            max_std=cfg.max_std,
            bf16=cfg.amp == "bf16",
        )
        self.critic = Value(critic_dim + self.critic_extero.width, cfg.critic_hidden, activation,
                            backbone=cfg.backbone, bf16=cfg.amp == "bf16")
        mirrors = dict(extero_mirrors or {})
        if set(mirrors) != set(policy_extero) | set(critic_extero):
            raise ValueError("PPO SymAug needs a width reflection for every spatial group")
        self.extero_mirrors = nn.ModuleDict(mirrors)
        # Raw spatial groups stored once per transition for both encoders.
        self._extero_names = tuple(dict.fromkeys((*self.policy_extero.names, *self.critic_extero.names)))
        decay = cfg.observation_decay**cfg.update_every
        self.policy_norm = EmpiricalNormalization(policy_dim, decay=decay)
        self.critic_norm = EmpiricalNormalization(critic_dim, decay=decay)
        self.return_norm = ReturnNormalization(cfg.gamma)
        self.to(device)
        capture = cfg.capture_update and self.device.type == "cuda"
        self.optimizer = build_optimizer(
            nn.ModuleList([self.actor, self.policy_extero]),
            nn.ModuleList([self.critic, self.critic_extero]), lr=cfg.lr,
            kind="muon" if cfg.muon else "adamw",
            weight_decay=cfg.weight_decay, muon_weight_decay=cfg.weight_decay,
            capturable=capture,
        )
        self.gradient_snr = GradientSNR(
            cfg.num_minibatches if cfg.gradient_snr else 0,
            actor=(self.actor, self.policy_extero),
            critic=(self.critic, self.critic_extero),
        )
        self._loss_fn = self._loss
        if cfg.compile_update and self.device.type == "cuda":
            self._loss_fn = torch.compile(self._loss, dynamic=False, options={"triton.cudagraphs": False})
        self._update = CapturedUpdate(
            self._update_batch, self, self.optimizer, capture, label="PPO SymAug minibatch",
        )

    @property
    def device(self) -> torch.device:
        return self.policy_norm.sum.device

    def training_state_dict(self) -> dict:
        """Return model, normalizer, and optimizer state for a checkpoint."""
        return {"policy": self.state_dict(), "optimizer": self.optimizer.state_dict()}

    def load_training_state_dict(self, state: dict) -> None:
        """Restore a checkpoint into a PPOSymAug instance with the same configuration."""
        policy_state, optimizer_state = state["policy"], state["optimizer"]
        self.load_state_dict(policy_state)
        self.optimizer.load_state_dict(optimizer_state)
        self._update.reset()

    @torch.no_grad()
    def act(self, tensordict: TensorDict, *, deterministic: bool = False) -> TensorDict:
        """Read observation groups and write the action and the stored features.

        Vector statistics stay fixed until the end of training on this rollout.
        """
        observation = tensordict["observation"]
        policy_observation = stack_groups(observation, self.cfg.policy_obs_keys)
        critic_observation = stack_groups(observation, self.cfg.critic_obs_keys)
        normalized = self.policy_norm.normalize(policy_observation.to(self.device))
        # Spatial statistics stay frozen while acting; train_op refreshes them after the update.
        distribution = self.actor.distribution(self.policy_extero.fuse(normalized, observation))
        action = distribution.mean if deterministic else distribution.rsample()
        tensordict[POLICY_OBSERVATION] = normalized
        tensordict["mirrored_policy_observation"] = self.policy_norm.normalize(
            self.observation_mirror(policy_observation.to(self.device))
        )
        tensordict[CRITIC_OBSERVATION] = critic_observation
        if self.cfg.policy_obs_keys != self.cfg.critic_obs_keys:
            tensordict["raw_policy"] = policy_observation
        for name in self._extero_names:
            tensordict[EXTERO, name] = observation[name]
        tensordict[ACTION] = action
        tensordict[ACTION_LOG_PROB] = distribution.log_prob(action).sum(
            -1, keepdim=True
        )
        return tensordict

    def collect(self, env: "StatefulEnvironment", carry: TensorDict) -> tuple[TensorDict, CollectionStats]:
        if self.rollout is None:
            self.rollout = ReplayBuffer(self.cfg.update_every, env.num_envs, self.device)
        self.rollout.ptr = self.rollout.filled = 0
        return collect_rollout(env, self, self.cfg.update_every, carry.exclude(VALUE), self.episode_stats)

    @torch.no_grad()
    def record(self, transition: TensorDict) -> None:
        def evaluate(observation: TensorDict) -> torch.Tensor:
            vector = self.critic_norm.normalize(stack_groups(observation, self.cfg.critic_obs_keys))
            return self.critic(self.critic_extero.fuse(vector, observation))

        record_values(transition, evaluate)
        row = transition.exclude("observation", "physical_state", ("next", "observation"), ("next", "physical_state"), ("next", "mdp_state"), ("next", "metrics"))
        if self.rollout.storage is None:
            self.rollout.build(row)
        self.rollout.add(row)

    def train_op(self) -> dict[str, float]:
        if self.rollout is None or self.rollout.filled != self.rollout.capacity:
            raise RuntimeError("Collect a complete rollout before training")
        return self._train_batch(self.rollout.storage.transpose(0, 1))

    def _train_batch(self, batch: TensorDict) -> dict[str, float]:
        missing = [key for key in BATCH_KEYS if key not in batch.keys(include_nested=True)]
        if missing:
            raise KeyError(f"On-policy batch is missing {missing}")
        scalar_shape = (*batch.batch_size, 1)
        for key in (TERMINATED, DONE, ACTION_LOG_PROB, VALUE, NEXT_VALUE):
            if batch[key].shape != scalar_shape:
                raise ValueError(
                    f"Expected {key!r} shape {scalar_shape}, got {tuple(batch[key].shape)}"
                )
        batch = batch.to(self.device)
        profiler = StageProfiler(self.device) if self.cfg.profile else None
        raw_reward = aggregate_reward(batch)
        reward = raw_reward.clamp_min(0.0) if self.cfg.clamp_reward else raw_reward
        if self.cfg.normalize_reward:
            self.return_norm.update(reward, batch[DONE], distributed=True)
            reward = reward / self.return_norm.scale()
        reward = reward * (1.0 - self.cfg.gamma)
        if self.critic_extero.names:
            self.critic_extero.update(batch[EXTERO], distributed=True)
        with self.critic_norm.freeze():
            with torch.no_grad():
                value = batch[VALUE]
                next_value = batch[NEXT_VALUE]
                advantage, returns = generalized_advantage(
                    reward,
                    batch[TERMINATED],
                    batch[DONE],
                    value,
                    next_value,
                    gamma=self.cfg.gamma,
                    lam=self.cfg.lam,
                )
                advantage_mean = advantage.mean()
                advantage_std = advantage.std().clamp_min(1e-7)
            normalized = (advantage - advantage_mean) / advantage_std
            training = TensorDict(
                {
                    POLICY_OBSERVATION: batch[POLICY_OBSERVATION],
                    CRITIC_OBSERVATION: batch[CRITIC_OBSERVATION],
                    ACTION: batch[ACTION],
                    ACTION_LOG_PROB: batch[ACTION_LOG_PROB],
                    "adv": normalized,
                    "raw_advantage": advantage,
                    "ret": returns,
                },
                batch_size=batch.batch_size,
                device=self.device,
            )
            if self._extero_names:
                training[EXTERO] = batch[EXTERO]
            last_epoch: list[TensorDict] = []
            training["mirrored_policy_observation"] = batch["mirrored_policy_observation"]
            stage = nullcontext if profiler is None else profiler.stage
            for _ in range(self.cfg.num_epochs):
                self.gradient_snr.reset()
                last_epoch = []
                for minibatch in minibatches(training, self.cfg.num_minibatches):
                    with stage("update"):
                        last_epoch.append(self._update(minibatch))

        rollout_metrics = {
            "critic/neg_rew_ratio": (raw_reward <= 0).float().mean(),
            "critic/adv_mean": advantage_mean,
            "critic/adv_std": advantage_std,
        }
        rollout_metrics["critic/explained_var"] = (
            1.0 - torch.stack([info["critic/value_loss"] for info in last_epoch]).mean()
            / returns.var().clamp_min(1e-7)
        )
        # Refresh spatial policy statistics only now, so acting and every update
        # of this batch used the same ones and the first PPO ratio is exactly one.
        if self.policy_extero.names:
            self.policy_extero.update(batch[EXTERO], distributed=True)
        raw = batch[CRITIC_OBSERVATION] if self.cfg.policy_obs_keys == self.cfg.critic_obs_keys else batch["raw_policy"]
        self.policy_norm.update(raw, distributed=True)
        self.critic_norm.update(batch[CRITIC_OBSERVATION], distributed=True)
        rollout_metrics.update(self.gradient_snr.metrics())
        metrics = average_metrics(collect_metrics(last_epoch, rollout_metrics), self.device)
        metrics["actor/lr"] = self.optimizer.param_groups[0]["lr"]
        if profiler is not None:
            # The metric transfer above already waited for this stream.
            for stage, (stream_ms, host_ms, calls) in profiler.totals(synchronize=False).items():
                prefix = f"profile/ppo_symaug/{stage}"
                metrics[f"{prefix}/host_ms"] = host_ms
                metrics[f"{prefix}/calls"] = calls
                if self.device.type == "cuda":
                    metrics[f"{prefix}/stream_ms"] = stream_ms
        return dict(sorted(metrics.items()))

    def _loss(self, batch: TensorDict) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the minibatch loss and its detached diagnostics."""
        batch = paired_minibatch(batch, self.critic_observation_mirror, self.action_mirror, self.extero_mirrors)
        spatial = batch.get(EXTERO)
        vector = batch[POLICY_OBSERVATION]
        distribution = self.actor.distribution(self.policy_extero.fuse(vector, spatial))
        log_prob = distribution.log_prob(batch[ACTION]).sum(-1, keepdim=True)
        log_ratio = log_prob - batch[ACTION_LOG_PROB]
        ratio = log_ratio.exp()
        advantage = batch["adv"]
        lower, upper = self.clip_eps
        clipped = ratio.clamp(1.0 - lower, 1.0 + upper)
        policy_loss = -torch.min(ratio * advantage, clipped * advantage).mean()
        entropy = distribution.entropy().sum(-1, keepdim=True).mean()
        value = self.critic(self.critic_extero.fuse(
            self.critic_norm.normalize(batch[CRITIC_OBSERVATION]), spatial,
        ))
        value_loss = (value - batch["ret"]).square().mean()
        symmetry_loss = distribution.loc.new_zeros(())
        if self.cfg.symmetry_coef:
            mean, mirrored_mean = distribution.mean.chunk(2)
            scale = self.actor.scale()
            symmetry_loss = F.mse_loss(mirrored_mean, self.action_mirror(mean)) + F.mse_loss(
                scale, self.action_mirror.permute(scale)
            )
        loss = (
            policy_loss
            + self.cfg.value_coef * value_loss
            - self.cfg.entropy_coef * entropy
            + self.cfg.symmetry_coef * symmetry_loss
        )
        detached_ratio = ratio.detach()
        detached_log_ratio = log_ratio.detach()
        return loss, {
            "actor/policy_loss": policy_loss.detach(),
            "actor/policy_gain": (detached_log_ratio * batch["raw_advantage"]).mean(),
            "actor/symmetry_loss": symmetry_loss.detach(),
            "actor/entropy": entropy.detach(),
            "actor/approx_kl": ((detached_ratio - 1.0) - detached_log_ratio).mean(),
            "actor/clamp_pos": (detached_ratio > 1.0 + upper).float().mean(),
            "actor/clamp_neg": (detached_ratio < 1.0 - lower).float().mean(),
            "critic/value_loss": value_loss.detach(),
            "critic/value_mean": value.mean().detach(),
        }

    def _update_batch(self, batch: TensorDict) -> TensorDict:
        loss, metrics = self._loss_fn(batch)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        average_gradients(self.parameters())
        self.gradient_snr.record()
        actor_grad = torch.nn.utils.clip_grad_norm_(
            [*self.actor.parameters(), *self.policy_extero.parameters()], self.cfg.max_grad_norm
        )
        critic_grad = torch.nn.utils.clip_grad_norm_(
            [*self.critic.parameters(), *self.critic_extero.parameters()], self.cfg.max_grad_norm
        )
        self.optimizer.step()
        return TensorDict({
            **metrics,
            "actor/grad_norm": actor_grad,
            "critic/grad_norm": critic_grad,
        }, batch_size=[])
