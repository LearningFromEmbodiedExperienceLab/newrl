"""GenPO++ with a reversible, history-augmented action flow."""

from contextlib import nullcontext
from dataclasses import dataclass
from math import isfinite, log, pi
from typing import ClassVar, TYPE_CHECKING

import torch
from tensordict import TensorDict
from torch import nn
from torch.nn import functional as F

from newrl.core.learners import CollectionStats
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
from .common.modules import MLP, Value
from .common.normalization import EmpiricalNormalization, ReturnNormalization
from .common.optimizer import build_optimizer
from .common.policy_evaluation import clip_bounds, generalized_advantage
from newrl.utils.config import cs
from newrl.utils.profiling import StageProfiler
from newrl.algos.rollout import EpisodeStats, collect_rollout
from newrl.algos.common.gradient_snr import GradientSNR
from newrl.utils.distributed import average_gradients, average_metrics, reduce_sum, world_size
from newrl.utils.symmetry import SymmetryTransform

if TYPE_CHECKING:
    from newrl.core.env import StatefulEnvironment

_ACTIVATIONS = {
    "mish": nn.Mish,
    "relu": nn.ReLU,
    "elu": nn.ELU,
    "silu": nn.SiLU,
}


FLOW_HIST = "flow_hist"


@dataclass
class GenPOConfig:
    # Registry identifier used to select the algorithm.
    algo_id: ClassVar[str] = "genpo"
    # Display name for runs and logs.
    name: str = "genpo"
    # Environment steps per world collected before each update.
    update_every: int = 32
    observation_decay: float = 0.9999
    gradient_snr: bool = True
    # Passes over the rollout per update.
    num_epochs: int = 4
    # Minibatches per epoch.
    num_minibatches: int = 4
    # Learning rate for the actor and critic optimizer.
    lr: float = 5e-4
    # Optimizer weight decay.
    weight_decay: float = 0.01
    # Use Muon for eligible matrices and AdamW for the remaining parameters.
    muon: bool = False
    # Per-step reward discount.
    gamma: float = 0.99
    # Generalized advantage estimation trace decay.
    lam: float = 0.95
    # Ratio clip around one, as a symmetric width or (lower, upper) widths.
    clip_eps: float | tuple[float, float] = 0.2
    # Coefficient of the augmented-flow entropy bonus in the actor loss.
    entropy_coef: float = 0.0
    # Weight of the critic regression loss.
    value_coef: float = 1.0
    # Maximum gradient norm, applied separately to actor and critic.
    max_grad_norm: float = 1.0
    # Floor the summed per-step reward at zero before computing returns.
    clamp_reward: bool = False
    # Scale rewards by the RMS of real discounted returns.
    normalize_reward: bool = False
    # Hidden layer widths of the actor.
    actor_hidden: tuple[int, ...] = (256, 256, 256)
    # Hidden layer widths of the critic.
    critic_hidden: tuple[int, ...] = (512, 256, 256)
    # Hidden layer activation name.
    activation: str = "mish"
    # Retained for config round trips with the earlier GenPO preset.
    # Legacy lower standard-deviation bound retained for config compatibility.
    min_std: float = 1e-2
    # Legacy upper standard-deviation bound retained for config compatibility.
    max_std: float = 1.0

    # Observation groups concatenated in order for the actor.
    policy_obs_keys: tuple[str, ...] = ("proprio", "privileged", "command")
    # Observation groups concatenated in order for the critic.
    critic_obs_keys: tuple[str, ...] = ("proprio", "privileged", "command")
    # Collect timing metrics for the learner update.
    profile: bool = False
    # Width of the flow timestep embedding.
    timestep_embed_dim: int = 8
    # Number of reversible flow steps used to generate each action.
    flow_steps: int = 5
    # History mixing coefficient in the reversible flow. Must be nonzero.
    sigma: float = 0.75
    # Target augmented KL for adapting the actor learning rate. None disables adaptation.
    desired_kl: float | None = 0.04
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
        clip_bounds(self.clip_eps)
        if not isfinite(self.sigma) or self.sigma == 0:
            raise ValueError("GenPO sigma must be finite and nonzero")
        if self.flow_steps < 1:
            raise ValueError("GenPO flow_steps must be positive")
        if self.timestep_embed_dim < 2 or self.timestep_embed_dim % 2:
            raise ValueError("GenPO timestep_embed_dim must be a positive even integer")
        if not self.actor_hidden or not self.critic_hidden:
            raise ValueError("GenPO actor_hidden and critic_hidden must be nonempty")
        if self.desired_kl is not None and (
            not isfinite(self.desired_kl) or self.desired_kl <= 0.0
        ):
            raise ValueError("GenPO desired_kl must be finite and positive, or None")
        if not isfinite(self.symmetry_coef) or self.symmetry_coef < 0.0:
            raise ValueError("symmetry_coef must be finite and nonnegative")

    def build(self, env: "StatefulEnvironment") -> "GenPO":
        mirrors = (
            env.observation_symmetry_transform(self.policy_obs_keys),
            env.observation_symmetry_transform(self.critic_obs_keys),
            env.scene.action_symmetry_transform(),
        )
        return GenPO(
            self,
            policy_dim=group_width(env.mdp, self.policy_obs_keys),
            critic_dim=group_width(env.mdp, self.critic_obs_keys),
            action_dim=env.action_dim,
            mirrors=mirrors,
        ).to(env.device)


def _base_log_prob(noise: torch.Tensor) -> torch.Tensor:
    return -0.5 * (
        noise.square().sum(dim=-1, keepdim=True) + noise.shape[-1] * log(2.0 * pi)
    )


class ReversibleFlowActor(nn.Module):
    """Integrate an augmented Gaussian and invert the resulting action/history pair."""

    def __init__(
        self,
        policy_dim: int,
        action_dim: int,
        activation: type[nn.Module],
        cfg: GenPOConfig,
    ) -> None:
        super().__init__()
        if action_dim < 1:
            raise ValueError("action_dim must be positive")
        self.action_dim = action_dim
        self.flow_steps = cfg.flow_steps
        self.sigma = cfg.sigma
        self.dt = 1.0 / cfg.flow_steps
        self.backbone = MLP(
            (policy_dim + cfg.timestep_embed_dim + action_dim, *cfg.actor_hidden),
            activation=activation,
            first_non_muon=True,
        ).orth(gain=0.01)
        self.velocity_head = nn.Linear(cfg.actor_hidden[-1], action_dim)
        self.velocity_head.weight._non_muon = True
        nn.init.orthogonal_(self.velocity_head.weight, gain=0.01)
        nn.init.zeros_(self.velocity_head.bias)
        self.register_buffer(
            "time_freqs",
            2.0 ** torch.arange(cfg.timestep_embed_dim // 2, dtype=torch.float32),
            persistent=False,
        )

    def velocity(
        self, observation: torch.Tensor, x: torch.Tensor, step: int
    ) -> torch.Tensor:
        time = self.time_freqs.to(dtype=x.dtype) * (step * self.dt)
        embedding = torch.cat((time.cos(), time.sin())).expand(*x.shape[:-1], -1)
        features = torch.cat((observation, embedding, x), dim=-1)
        return self.velocity_head(self.backbone(features))

    def integrate(
        self, observation: torch.Tensor, x: torch.Tensor, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sigma = self.sigma
        for step in range(self.flow_steps):
            velocity = self.velocity(observation, x, step)
            next_x = (
                (1.0 - sigma) * x
                + sigma * history
                + (1.0 + sigma) * self.dt * velocity
            )
            x, history = next_x, x
        return x, history

    def invert(
        self, observation: torch.Tensor, action: torch.Tensor, history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Recover the noise and retain the final forward velocity for symmetry."""
        sigma = self.sigma
        next_x, x = action, history
        for step in reversed(range(self.flow_steps)):
            velocity = self.velocity(observation, x, step)
            if step == self.flow_steps - 1:
                final_velocity = velocity
            previous_x = (
                next_x - (1.0 - sigma) * x - (1.0 + sigma) * self.dt * velocity
            ) / sigma
            next_x, x = x, previous_x
        return torch.cat((next_x, x), dim=-1), final_velocity

    def sample(
        self, observation: torch.Tensor, *, deterministic: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = (*observation.shape[:-1], 2 * self.action_dim)
        noise = (
            observation.new_zeros(shape)
            if deterministic
            else torch.randn(shape, device=observation.device, dtype=observation.dtype)
        )
        x, history = noise.chunk(2, dim=-1)
        action, flow_hist = self.integrate(observation, x, history)
        return action, flow_hist, _base_log_prob(noise)

    def log_prob(
        self, observation: torch.Tensor, action: torch.Tensor, history: torch.Tensor
    ) -> torch.Tensor:
        # The constant log determinant cancels in the PPO likelihood ratio.
        noise, _ = self.invert(observation, action, history)
        return _base_log_prob(noise)


cs.store(GenPOConfig.algo_id, GenPOConfig(), group="algo")


class GenPO(nn.Module):
    def __init__(
        self,
        cfg: GenPOConfig,
        *,
        policy_dim: int,
        critic_dim: int,
        action_dim: int,
        mirrors: tuple[SymmetryTransform, SymmetryTransform, SymmetryTransform],
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.rollout: ReplayBuffer | None = None
        self.episode_stats = EpisodeStats()
        self.observation_mirror, self.critic_observation_mirror, self.action_mirror = mirrors
        activation = _ACTIVATIONS[cfg.activation]
        self.clip_eps = clip_bounds(cfg.clip_eps)
        self.actor = ReversibleFlowActor(policy_dim, action_dim, activation, cfg)
        self.augmented_entropy = (
            action_dim * (1.0 + log(2.0 * pi))
            + cfg.flow_steps * action_dim * log(abs(cfg.sigma))
        )
        self.critic = Value(critic_dim, cfg.critic_hidden, activation)
        decay = cfg.observation_decay**cfg.update_every
        self.policy_norm = EmpiricalNormalization(policy_dim, decay=decay)
        self.critic_norm = EmpiricalNormalization(critic_dim, decay=decay)
        self.return_norm = ReturnNormalization(cfg.gamma)
        self.optimizer = build_optimizer(
            self.actor, self.critic, lr=cfg.lr,
            kind="muon" if cfg.muon else "adamw",
            weight_decay=cfg.weight_decay, muon_weight_decay=cfg.weight_decay,
        )
        self.gradient_snr = GradientSNR(
            cfg.num_minibatches if cfg.gradient_snr else 0,
            actor=(self.actor,),
            critic=(self.critic,),
        )

    @property
    def device(self) -> torch.device:
        return self.policy_norm.sum.device

    def training_state_dict(self) -> dict:
        """Return model, normalizer, and optimizer state for a checkpoint."""
        return {"policy": self.state_dict(), "optimizer": self.optimizer.state_dict()}

    def load_training_state_dict(self, state: dict) -> None:
        """Restore a checkpoint into a GenPO instance with the same configuration."""
        policy_state, optimizer_state = state["policy"], state["optimizer"]
        self.load_state_dict(policy_state)
        self.optimizer.load_state_dict(optimizer_state)

    @torch.no_grad()
    def act(self, tensordict: TensorDict, *, deterministic: bool = False) -> TensorDict:
        """Read observation groups and write the action and the stored features.

        Vector statistics stay fixed until the end of training on this rollout.
        """
        observation = tensordict["observation"]
        policy_observation = stack_groups(observation, self.cfg.policy_obs_keys)
        critic_observation = stack_groups(observation, self.cfg.critic_obs_keys)
        normalized = self.policy_norm.normalize(policy_observation.to(self.device))
        action, history, log_prob = self.actor.sample(
            normalized, deterministic=deterministic
        )
        tensordict[POLICY_OBSERVATION] = normalized
        tensordict["mirrored_policy_observation"] = self.policy_norm.normalize(
            self.observation_mirror(policy_observation.to(self.device))
        )
        tensordict[CRITIC_OBSERVATION] = critic_observation
        if self.cfg.policy_obs_keys != self.cfg.critic_obs_keys:
            tensordict["raw_policy"] = policy_observation
        tensordict[ACTION] = action
        tensordict[FLOW_HIST] = history
        tensordict[ACTION_LOG_PROB] = log_prob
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
            return self.critic(vector)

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
        missing = [key for key in (*BATCH_KEYS, FLOW_HIST) if key not in batch.keys(include_nested=True)]
        if missing:
            raise KeyError(f"On-policy batch is missing {missing}")
        scalar_shape = (*batch.batch_size, 1)
        for key in (TERMINATED, DONE, ACTION_LOG_PROB, VALUE, NEXT_VALUE):
            if batch[key].shape != scalar_shape:
                raise ValueError(
                    f"Expected {key!r} shape {scalar_shape}, got {tuple(batch[key].shape)}"
                )
        if batch[FLOW_HIST].shape != batch[ACTION].shape:
            raise ValueError("flow_hist must match the action shape")
        batch = batch.to(self.device)
        profiler = StageProfiler(self.device) if self.cfg.profile else None
        raw_reward = aggregate_reward(batch)
        reward = raw_reward.clamp_min(0.0) if self.cfg.clamp_reward else raw_reward
        if self.cfg.normalize_reward:
            self.return_norm.update(reward, batch[DONE], distributed=True)
            reward = reward / self.return_norm.scale()
        reward = reward * (1.0 - self.cfg.gamma)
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
                    FLOW_HIST: batch[FLOW_HIST],
                    ACTION_LOG_PROB: batch[ACTION_LOG_PROB],
                    "adv": normalized,
                    "raw_advantage": advantage,
                    "ret": returns,
                },
                batch_size=batch.batch_size,
                device=self.device,
            )
            last_epoch: list[dict[str, torch.Tensor]] = []
            training["mirrored_policy_observation"] = batch["mirrored_policy_observation"]
            for _ in range(self.cfg.num_epochs):
                self.gradient_snr.reset()
                last_epoch = [
                    self._update(minibatch, profiler=profiler)
                    for minibatch in minibatches(training, self.cfg.num_minibatches)
                ]

        rollout_metrics = {
            "critic/neg_rew_ratio": (raw_reward <= 0).float().mean(),
            "critic/adv_mean": advantage_mean,
            "critic/adv_std": advantage_std,
        }
        rollout_metrics["critic/explained_var"] = (
            1.0 - torch.stack([info["critic/value_loss"] for info in last_epoch]).mean()
            / returns.var().clamp_min(1e-7)
        )
        raw = batch[CRITIC_OBSERVATION] if self.cfg.policy_obs_keys == self.cfg.critic_obs_keys else batch["raw_policy"]
        self.policy_norm.update(raw, distributed=True)
        self.critic_norm.update(batch[CRITIC_OBSERVATION], distributed=True)
        rollout_metrics.update(self.gradient_snr.metrics())
        metrics = average_metrics(collect_metrics(last_epoch, rollout_metrics), self.device)
        metrics["actor/lr"] = self.optimizer.param_groups[0]["lr"]
        metrics["actor/entropy"] = self.augmented_entropy
        if profiler is not None:
            # The metric transfer above already waited for this stream.
            for stage, (stream_ms, host_ms, calls) in profiler.totals(synchronize=False).items():
                prefix = f"profile/genpo/{stage}"
                metrics[f"{prefix}/host_ms"] = host_ms
                metrics[f"{prefix}/calls"] = calls
                if self.device.type == "cuda":
                    metrics[f"{prefix}/stream_ms"] = stream_ms
        return dict(sorted(metrics.items()))

    def _update(
        self, batch: TensorDict, *, profiler: StageProfiler | None = None
    ) -> dict[str, torch.Tensor]:
        stage = nullcontext if profiler is None else profiler.stage
        with stage("forward_loss"):
            batch = paired_minibatch(batch, self.critic_observation_mirror, self.action_mirror)
            observation = batch[POLICY_OBSERVATION]
            noise, final_velocity = self.actor.invert(observation, batch[ACTION], batch[FLOW_HIST])
            log_prob = _base_log_prob(noise)
            log_ratio = log_prob - batch[ACTION_LOG_PROB]
            ratio = log_ratio.exp()
            advantage = batch["adv"]
            lower, upper = self.clip_eps
            clipped = ratio.clamp(1.0 - lower, 1.0 + upper)
            policy_loss = -torch.min(ratio * advantage, clipped * advantage).mean()
            value = self.critic(self.critic_norm(batch[CRITIC_OBSERVATION]))
            value_loss = (value - batch["ret"]).square().mean()
            loss = (
                policy_loss
                + self.cfg.value_coef * value_loss
                - self.cfg.entropy_coef * self.augmented_entropy
            )
            symmetry_loss = None
            if self.cfg.symmetry_coef:
                velocity, mirrored_velocity = final_velocity.chunk(2)
                symmetry_loss = F.mse_loss(
                    mirrored_velocity, self.action_mirror(velocity)
                )
                loss = loss + self.cfg.symmetry_coef * symmetry_loss
        with stage("backward"):
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
        with stage("gradient_sync"):
            average_gradients(self.parameters())
            self.gradient_snr.record()
        with stage("grad_clip"):
            actor_grad = torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), self.cfg.max_grad_norm
            )
            critic_grad = torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.cfg.max_grad_norm
            )
        with stage("optimizer_step"):
            self.optimizer.step()
        with stage("metrics"):
            detached_ratio = ratio.detach()
            detached_log_ratio = log_ratio.detach()
            augmented_kl = -detached_log_ratio.mean()
            target = self.cfg.desired_kl
            if target is not None:
                augmented_kl = reduce_sum(augmented_kl) / world_size()
                # The optimizers consume a host learning rate on the next step.
                kl = float(augmented_kl)
                factor = 1.0
                if kl > 2.0 * target:
                    factor = 1.0 / 1.5
                elif 0.0 < kl < 0.5 * target:
                    factor = 1.5
                if factor != 1.0:
                    # AdamW and Muon keep separate actor groups. Use the live groups
                    # so this also works after loading the optimizer checkpoint.
                    actor_params = {id(param) for param in self.actor.parameters()}
                    for group in self.optimizer.param_groups:
                        if group["params"] and id(group["params"][0]) in actor_params:
                            group["lr"] = min(1e-3, max(1e-5, group["lr"] * factor))
            metrics = {
                "actor/policy_loss": policy_loss.detach(),
                "actor/policy_gain": (detached_log_ratio * batch["raw_advantage"]).mean(),
                "actor/aug_kl": augmented_kl,
                "actor/grad_norm": actor_grad,
                "actor/approx_kl": ((detached_ratio - 1.0) - detached_log_ratio).mean(),
                "actor/clamp_pos": (detached_ratio > 1.0 + upper).float().mean(),
                "actor/clamp_neg": (detached_ratio < 1.0 - lower).float().mean(),
                "critic/value_loss": value_loss.detach(),
                "critic/value_mean": value.mean().detach(),
                "critic/grad_norm": critic_grad,
            }
            if symmetry_loss is not None:
                metrics["actor/symmetry_loss"] = symmetry_loss.detach()
            return metrics


