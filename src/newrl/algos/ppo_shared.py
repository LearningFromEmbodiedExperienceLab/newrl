"""Memoryless PPO with a joint trunk, private head inputs and optional mirror loss.

The batch schema lives in ``algos.common.batch``. The trainer owns collection.
"""

from contextlib import nullcontext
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

if TYPE_CHECKING:
    from newrl.core.env import StatefulEnvironment

_ACTIVATIONS = {
    "mish": nn.Mish,
    "relu": nn.ReLU,
    "elu": nn.ELU,
    "silu": nn.SiLU,
}


@dataclass
class PPOSharedConfig:
    # Registry identifier used to select the algorithm.
    algo_id: ClassVar[str] = "ppo_shared"
    # Display name for runs and logs.
    name: str = "ppo_shared"
    # Environment steps per world collected before each update.
    update_every: int = 32
    # Passes over the rollout per update.
    num_epochs: int = 2
    # Minibatches per epoch.
    num_minibatches: int = 8
    # Learning rate for the actor and critic optimizer.
    lr: float = 5e-4
    # Per-step retention for vector observation moments. 1 gives cumulative statistics.
    observation_decay: float = 0.9999
    gradient_snr: bool = True
    # Optimizer weight decay.
    weight_decay: float = 0.01
    # Use Muon for eligible matrices and AdamW for the remaining parameters.
    muon: bool = False
    # Capture each CUDA minibatch after warmup.
    capture_update: bool = True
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
    # One global clip after accumulating both objectives.
    max_grad_norm: float = 1.0
    # Floor the summed per-step reward at zero before computing returns.
    clamp_reward: bool = False
    # Scale rewards by the RMS of real discounted returns.
    normalize_reward: bool = False
    backbone: PPOBackbone = field(default_factory=PPOBackbone)
    shared_hidden: tuple[int, ...] = (512, 512)
    actor_hidden: tuple[int, ...] = (256,)
    critic_hidden: tuple[int, ...] = (256,)
    # Hidden layer activation name.
    activation: str = "mish"
    # Lower bound on the Gaussian standard deviation.
    min_std: float = 1e-2
    # Upper bound on the Gaussian standard deviation.
    max_std: float = 1.0

    # Common groups enter the trunk in policy order. Private groups enter each head.
    policy_obs_keys: tuple[str, ...] = ("proprio", "privileged", "command")
    critic_obs_keys: tuple[str, ...] = ("proprio", "privileged", "command")
    # Private mappings route a sensor to just that head, overriding the shared default.
    shared_encoders: dict[str, EncoderConfig] = field(
        default_factory=default_encoders, metadata={"item_preset_group": "policy_encoder"},
    )
    policy_encoders: dict[str, EncoderConfig] = field(
        default_factory=dict, metadata={"item_preset_group": "policy_encoder"},
    )
    critic_encoders: dict[str, EncoderConfig] = field(
        default_factory=dict, metadata={"item_preset_group": "critic_encoder"},
    )
    # Collect timing metrics for the learner update.
    profile: bool = False
    # Mirror augmentation is always applied. This only weights the optional equivariance loss.
    symmetry_coef: float = 0.1

    def __post_init__(self) -> None:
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
        if not 0 < self.observation_decay <= 1:
            raise ValueError("observation_decay must be in (0, 1]")
        clip_bounds(self.clip_eps)
        if not isfinite(self.symmetry_coef) or self.symmetry_coef < 0:
            raise ValueError("symmetry_coef must be finite and nonnegative")
        for groups in (self.policy_obs_keys, self.critic_obs_keys):
            if len(set(groups)) != len(groups):
                raise ValueError("Duplicate vector observation group")
        for widths in (self.shared_hidden, self.actor_hidden, self.critic_hidden):
            if not widths or min(widths) < 1:
                raise ValueError("Each network needs positive hidden widths")

    @property
    def extra_obs_keys(self) -> tuple[str, ...]:
        return tuple(self.shared_encoders)

    def build(self, env: "StatefulEnvironment") -> "PPOShared":
        return PPOShared(self, env)


cs.store(PPOSharedConfig.algo_id, PPOSharedConfig(), group="algo")

EXTERO = "extero"


class PPOShared(nn.Module):
    def __init__(self, cfg: PPOSharedConfig, env: "StatefulEnvironment") -> None:
        super().__init__()
        self.cfg = cfg
        self.rollout: ReplayBuffer | None = None
        self.episode_stats = EpisodeStats()
        activation = _ACTIVATIONS[cfg.activation]
        self.clip_eps = clip_bounds(cfg.clip_eps)
        # Canonical common prefix, including for encoders that build queries from vectors.
        common = tuple(k for k in cfg.policy_obs_keys if k in cfg.critic_obs_keys)
        if not common:
            raise ValueError("Shared PPO requires at least one common vector group")
        self.policy_keys = common + tuple(k for k in cfg.policy_obs_keys if k not in common)
        self.critic_keys = common + tuple(k for k in cfg.critic_obs_keys if k not in common)
        self.common_dim = group_width(env.mdp, common)
        policy_dim = group_width(env.mdp, self.policy_keys)
        critic_dim = group_width(env.mdp, self.critic_keys)
        self.policy_norm = EmpiricalNormalization(policy_dim, decay=cfg.observation_decay**cfg.update_every)
        self.critic_norm = EmpiricalNormalization(critic_dim, decay=cfg.observation_decay**cfg.update_every) if (
            critic_dim > self.common_dim or cfg.critic_encoders
        ) else None
        self.return_norm = ReturnNormalization(cfg.gamma)

        def encoder(configs, keys, dim):
            return ExteroEncoder(spatial_shapes(env.mdp, configs), configs, vector_dim=dim, obs_keys=keys, env=env)

        shared = {k: v for k, v in cfg.shared_encoders.items()
                  if k not in cfg.policy_encoders and k not in cfg.critic_encoders}
        self.shared_extero = encoder(shared, common, self.common_dim)
        self.policy_extero = encoder(cfg.policy_encoders, self.policy_keys, policy_dim)
        self.critic_extero = encoder(cfg.critic_encoders, self.critic_keys, critic_dim)
        self._extero_names = tuple(dict.fromkeys((
            *self.shared_extero.names, *self.policy_extero.names, *self.critic_extero.names,
        )))
        self.trunk = cfg.backbone.build(
            self.common_dim + self.shared_extero.width, cfg.shared_hidden, activation,
        )
        width = cfg.shared_hidden[-1]
        self.actor = NormalActor(
            width + policy_dim - self.common_dim + self.policy_extero.width, env.action_dim,
            cfg.actor_hidden, activation, min_std=cfg.min_std, max_std=cfg.max_std,
        )
        self.critic = Value(width + critic_dim - self.common_dim + self.critic_extero.width,
                            cfg.critic_hidden, activation)
        self.observation_mirror = env.observation_symmetry_transform(self.policy_keys)
        self.critic_observation_mirror = env.observation_symmetry_transform(self.critic_keys)
        self.action_mirror = env.scene.action_symmetry_transform()
        self.extero_mirrors = nn.ModuleDict({
            name: env.observation_symmetry_transform((name,))
            for name in self._extero_names
        })
        self.to(env.device)
        capture = cfg.capture_update and self.device.type == "cuda"
        self.optimizer = build_optimizer(
            self, lr=cfg.lr,
            kind="muon" if cfg.muon else "adamw",
            weight_decay=cfg.weight_decay, muon_weight_decay=cfg.weight_decay,
            capturable=capture,
        )
        self.gradient_snr = GradientSNR(
            cfg.num_minibatches if cfg.gradient_snr else 0,
            actor=(self.actor, self.policy_extero),
            critic=(self.critic, self.critic_extero),
            trunk=(self.trunk, self.shared_extero),
        )
        self._update = CapturedUpdate(
            self._update_batch, self, self.optimizer, capture, label="Shared PPO minibatch",
        )

    @property
    def device(self) -> torch.device:
        return self.policy_norm.sum.device

    def training_state_dict(self) -> dict:
        """Return model, normalizer, and optimizer state for a checkpoint."""
        return {"policy": self.state_dict(), "optimizer": self.optimizer.state_dict()}

    def load_training_state_dict(self, state: dict) -> None:
        """Restore a checkpoint into a PPOShared instance with the same configuration."""
        policy_state, optimizer_state = state["policy"], state["optimizer"]
        self.load_state_dict(policy_state)
        self.optimizer.load_state_dict(optimizer_state)
        self._update.reset()

    def _shared(self, vector, spatial, mirrors=None):
        return self.trunk(self.shared_extero.fuse(vector[..., :self.common_dim], spatial, mirrors))

    def _head_input(self, shared, encoder, vector, spatial, mirrors=None):
        if not encoder.names and vector.shape[-1] == self.common_dim:
            return shared
        private = encoder.fuse(vector, spatial, mirrors)[..., self.common_dim:]
        return torch.cat((shared, private), dim=-1)

    def _value(self, shared, critic_raw, spatial):
        if self.critic_norm is None:
            vector = critic_raw[..., :self.common_dim]
        else:
            vector = self.critic_norm.normalize(critic_raw)
        return self.critic(self._head_input(shared, self.critic_extero, vector, spatial))

    @torch.no_grad()
    def act(self, tensordict: TensorDict, *, deterministic: bool = False) -> TensorDict:
        observation = tensordict["observation"]
        raw = stack_groups(observation, self.policy_keys)
        vector = self.policy_norm.normalize(raw)
        shared = self._shared(vector, observation)
        distribution = self.actor.distribution(
            self._head_input(shared, self.policy_extero, vector, observation)
        )
        action = distribution.mean if deterministic else distribution.rsample()
        tensordict[ACTION] = action
        tensordict[ACTION_LOG_PROB] = distribution.log_prob(action).sum(-1, keepdim=True)
        # Playback can omit every critic-only observation.
        if not self.training:
            return tensordict
        critic = raw if self.critic_keys == self.policy_keys else stack_groups(observation, self.critic_keys)
        tensordict[VALUE] = self._value(shared, critic, observation)
        tensordict[POLICY_OBSERVATION] = vector
        tensordict[CRITIC_OBSERVATION] = critic
        tensordict["mirrored_policy_observation"] = self.policy_norm.normalize(self.observation_mirror(raw))
        for name in self._extero_names:
            tensordict[EXTERO, name] = observation[name]
        return tensordict

    def collect(self, env: "StatefulEnvironment", carry: TensorDict) -> tuple[TensorDict, CollectionStats]:
        if self.rollout is None:
            self.rollout = ReplayBuffer(self.cfg.update_every, env.num_envs, self.device)
        self.rollout.ptr = self.rollout.filled = 0
        return collect_rollout(env, self, self.cfg.update_every, carry, self.episode_stats)

    @torch.no_grad()
    def record(self, transition: TensorDict) -> None:
        # For continuing worlds the next action computes exactly the required value.
        # Evaluate endings before reset and the last step before weights/stats change.
        buffer = self.rollout
        if buffer.ptr:
            previous = buffer.storage[buffer.ptr - 1]
            previous[NEXT_VALUE].copy_(torch.where(previous[DONE], previous[NEXT_VALUE], transition[VALUE]))
        last = buffer.ptr == buffer.capacity - 1
        ids = None if last else transition[DONE].squeeze(-1).nonzero().flatten()
        successor = transition["next", "observation"]
        next_value = torch.zeros_like(transition[VALUE])
        if last or ids.numel():
            obs = successor if last else successor[ids]
            vector = self.policy_norm.normalize(stack_groups(obs, self.policy_keys))
            value = self._value(self._shared(vector, obs), stack_groups(obs, self.critic_keys), obs)
            if last:
                next_value = value
            else:
                next_value[ids] = value
        row = transition.exclude("observation", "physical_state", ("next", "observation"),
                                 ("next", "physical_state"), ("next", "mdp_state"), ("next", "metrics"))
        row[NEXT_VALUE] = next_value
        if self.policy_keys != self.critic_keys:
            row["raw_policy"] = stack_groups(transition["observation"], self.policy_keys)
        if buffer.storage is None:
            buffer.build(row)
        buffer.add(row)
        # Expose the newly evaluated predictions to the collector's finite check
        # without carrying a partly filled next.value into the following act.
        transition["bootstrap_value"] = next_value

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
        # Keep every statistic fixed from the first decision through the last epoch.
        raw = batch[CRITIC_OBSERVATION] if self.policy_keys == self.critic_keys else batch["raw_policy"]
        self.policy_norm.update(raw, distributed=True)
        if self.critic_norm is not None:
            self.critic_norm.update(batch[CRITIC_OBSERVATION], distributed=True)
        for encoder in (self.shared_extero, self.policy_extero, self.critic_extero):
            if encoder.names:
                encoder.update(batch[EXTERO], distributed=True)
        rollout_metrics.update(self.gradient_snr.metrics())
        metrics = average_metrics(collect_metrics(last_epoch, rollout_metrics), self.device)
        metrics["actor/lr"] = self.optimizer.param_groups[0]["lr"]
        if profiler is not None:
            # The metric transfer above already waited for this stream.
            for stage, (stream_ms, host_ms, calls) in profiler.totals(synchronize=False).items():
                prefix = f"profile/ppo_shared/{stage}"
                metrics[f"{prefix}/host_ms"] = host_ms
                metrics[f"{prefix}/calls"] = calls
                if self.device.type == "cuda":
                    metrics[f"{prefix}/stream_ms"] = stream_ms
        return dict(sorted(metrics.items()))

    def _update_batch(self, batch: TensorDict) -> TensorDict:
        batch = paired_minibatch(batch, self.critic_observation_mirror, self.action_mirror, self.extero_mirrors)
        spatial = batch.get(EXTERO)
        vector = batch[POLICY_OBSERVATION]
        shared = self._shared(vector, spatial)
        distribution = self.actor.distribution(self._head_input(shared, self.policy_extero, vector, spatial))
        log_prob = distribution.log_prob(batch[ACTION]).sum(-1, keepdim=True)
        log_ratio = log_prob - batch[ACTION_LOG_PROB]
        ratio = log_ratio.exp()
        advantage = batch["adv"]
        lower, upper = self.clip_eps
        clipped = ratio.clamp(1.0 - lower, 1.0 + upper)
        policy_loss = -torch.min(ratio * advantage, clipped * advantage).mean()
        entropy = distribution.entropy().sum(-1, keepdim=True).mean()
        value = self._value(shared, batch[CRITIC_OBSERVATION], spatial)
        value_loss = (value - batch["ret"]).square().mean()
        loss = policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * entropy
        symmetry_loss = loss.new_zeros(())
        if self.cfg.symmetry_coef:
            mean, mirrored_mean = distribution.mean.chunk(2)
            scale = self.actor.scale()
            symmetry_loss = F.mse_loss(
                mirrored_mean, self.action_mirror(mean)
            ) + F.mse_loss(scale, self.action_mirror.permute(scale))
            loss = loss + self.cfg.symmetry_coef * symmetry_loss
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        average_gradients(self.parameters())
        self.gradient_snr.record()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()
        detached_ratio = ratio.detach()
        detached_log_ratio = log_ratio.detach()
        return TensorDict({
            "actor/policy_loss": policy_loss.detach(),
            "actor/policy_gain": (detached_log_ratio * batch["raw_advantage"]).mean(),
            "actor/symmetry_loss": symmetry_loss.detach(),
            "actor/entropy": entropy.detach(),
            "shared/grad_norm": grad_norm,
            "actor/approx_kl": ((detached_ratio - 1.0) - detached_log_ratio).mean(),
            "actor/clamp_pos": (detached_ratio > 1.0 + upper).float().mean(),
            "actor/clamp_neg": (detached_ratio < 1.0 - lower).float().mean(),
            "critic/value_loss": value_loss.detach(),
            "critic/value_mean": value.mean().detach(),
        }, batch_size=[])
