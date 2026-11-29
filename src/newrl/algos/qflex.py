"""Q-guided flow exploration, ported from LNSGroup/Qflex (Apache-2.0).

The reference Gaussian maximizes Q without entropy regularization. Critics use
CrossQ-style joint current/successor batch renormalization; their Bellman target
uses the reference Gaussian, not the exploration flow. Policy improvement uses
previous-update critic parameters with current critic normalization statistics.
The flow fits detached endpoints constructed by action-gradient ascent at next
observations. Only first derivatives are needed, and normalization is frozen
while differentiating actions. Reference Euler sampling evaluates times 1/N,...,1
and clips each velocity component to [-N,N]. Neither ascent nor integration
projects actions. The default unbounded mode uses an unsquashed Gaussian and
passes actions unchanged to the environment. Its ascent displacement has an
explicit norm cap, independent of any action box. Official mode restores tanh,
final [-1,1] clipping, the diameter-based ascent cap and uniform warmup.
Both modes retain the Euler velocity guard; it bounds increments, not actions.

NewRL extensions: asymmetric observations, per-reward-group scalar critic heads,
explicit terminal bootstrapping, replay/prior integration and CUDA capture.
Deterministic playback integrates from the reference mean (zero latent noise).
"""

import copy
import math
from dataclasses import dataclass
from typing import ClassVar, Literal

import torch
from torch import nn
from tensordict import TensorDict

from newrl.algos.common.batch import group_width, stack_groups
from newrl.algos.common.capture import CapturedUpdate
from newrl.algos.common.optimizer import build_optimizer
from newrl.algos.common.replay import ReplayBuffer, sample_replay_mix
from newrl.algos.rollout import collect_rollout
from newrl.utils.config import cs
from newrl.utils.distributed import average_gradients


@dataclass
class QflexConfig:
    algo_id: ClassVar[str] = "qflex"
    name: str = "qflex"
    update_every: int = 1
    warmup_steps: int = 200
    buffer_steps: int = 2000
    batch_size: int = 256
    utd_ratio: int = 1
    gamma: float = 0.99
    reward_scale: float = 1.0
    lr: float = 3e-4
    tau: float = 1.0
    grad_step_size: float = 0.01
    grad_step_num: int = 20
    flow_steps: int = 20
    action_mode: Literal["unbounded", "official"] = "unbounded"
    max_action_update_norm: float = 2.0  # Per ascent step; unbounded mode only.
    warmup_std: float = 1.0  # Zero-mean Gaussian; unbounded mode only.
    hidden: tuple[int, ...] = (256, 256, 256)
    policy_obs_keys: tuple[str, ...] = ("proprio", "privileged", "command")
    critic_obs_keys: tuple[str, ...] = ("proprio", "privileged", "command")
    capture_updates: bool = False
    prior_data: str | None = None
    prior_data_ratio: float = 0.4
    prior_fraction: float = 1.0
    prior_fraction_seed: int = 0

    def __post_init__(self):
        if min(self.update_every, self.warmup_steps, self.buffer_steps, self.batch_size,
               self.utd_ratio, self.grad_step_num, self.flow_steps) < 1:
            raise ValueError("Qflex sizes and iteration counts must be positive")
        if self.action_mode not in ("unbounded", "official"):
            raise ValueError("Unknown Qflex action mode")
        if any(not math.isfinite(x) or x <= 0 for x in (self.max_action_update_norm, self.warmup_std)):
            raise ValueError("Qflex ascent norm cap and warmup std must be finite and positive")
        if not self.hidden or min(self.hidden) < 1:
            raise ValueError("Qflex requires positive hidden widths")
        if not 0 <= self.gamma < 1 or not 0 < self.tau <= 1:
            raise ValueError("Invalid Qflex discount or target update rate")
        if any(not math.isfinite(x) or x <= 0 for x in (self.lr, self.grad_step_size, self.reward_scale)):
            raise ValueError("Qflex learning rate, ascent step and reward scale must be positive")
        if not 0 <= self.prior_data_ratio <= 1 or not 0 < self.prior_fraction <= 1:
            raise ValueError("Invalid Qflex prior sampling settings")

    def build(self, env):
        groups = tuple(env.mdp.rewards)
        if not groups:
            raise ValueError("Qflex requires rewards")
        return Qflex(self, group_width(env.mdp, self.policy_obs_keys),
                     group_width(env.mdp, self.critic_obs_keys), env.action_dim,
                     groups, env.num_envs, device=env.device)


cs.store(QflexConfig.algo_id, QflexConfig(), group="algo")


class BatchRenorm(nn.Module):
    """Reference batch renormalization with explicit statistic updates.

    EMA estimates are zero-debiased, corrections are detached and enabled after
    ten training calls. Use the reference's corrected-mean/variance formula,
    including its epsilon placement. Inference never changes statistics.
    """

    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("variance", torch.ones(width))
        self.register_buffer("mean_ema", torch.zeros(width))
        self.register_buffer("variance_ema", torch.zeros(width))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    def forward(self, x: torch.Tensor, *, update_stats: bool = False):
        eps = 1e-5
        if update_stats:
            mean = x.mean(0)
            variance = (x.square().mean(0) - mean.square()).clamp_min(eps)
            r = ((variance + eps).sqrt() / (self.variance + eps).sqrt()).detach().clamp(1/3, 3)
            d = ((mean - self.mean) / (self.variance + eps).sqrt()).detach().clamp(-5, 5)
            warmed = self.count >= 10
            norm_mean = torch.where(warmed, mean - d * variance.sqrt() / r, mean)
            norm_var = torch.where(warmed, variance / r.square(), variance)
            # Clone inference buffers above through arithmetic before updating them.
            with torch.no_grad():
                self.count.add_(1)
                self.mean_ema.lerp_(mean.detach(), 0.01)
                self.variance_ema.lerp_(variance.detach(), 0.01)
                correction = 1 - 0.99 ** self.count
                self.mean.copy_(self.mean_ema / correction)
                self.variance.copy_(self.variance_ema / correction)
        else:
            norm_mean, norm_var = self.mean, self.variance
        return (x - norm_mean) * torch.rsqrt(norm_var + eps) * self.weight + self.bias


class RenormMLP(nn.Module):
    def __init__(self, inputs: int, outputs: int, hidden: tuple[int, ...]):
        super().__init__()
        widths = (inputs, *hidden)
        self.norms = nn.ModuleList(BatchRenorm(width) for width in widths)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(widths[:-1], widths[1:]))
        self.head = nn.Linear(widths[-1], outputs)

    def forward(self, x, *, update_stats=False):
        x = self.norms[0](x, update_stats=update_stats)
        for layer, norm in zip(self.layers, self.norms[1:]):
            x = norm(torch.relu(layer(x)), update_stats=update_stats)
        return self.head(x)


class ReferencePolicy(nn.Module):
    def __init__(self, inputs, actions, hidden, *, squash: bool):
        super().__init__()
        self.squash = squash
        self.net = RenormMLP(inputs, 2 * actions, hidden)

    def forward(self, obs, noise, *, update_stats=False):
        mean, log_std = self.net(obs, update_stats=update_stats).chunk(2, -1)
        action = mean + log_std.clamp(-20, 2).exp() * noise
        return action.tanh() if self.squash else action


class Critics(nn.Module):
    def __init__(self, inputs, actions, groups, hidden):
        super().__init__()
        self.nets = nn.ModuleList(RenormMLP(inputs + actions, groups, hidden) for _ in range(2))

    def forward(self, obs, action, *, update_stats=False):
        x = torch.cat((obs, action), -1)
        return torch.stack([net(x, update_stats=update_stats) for net in self.nets], dim=-2)


class Qflex(nn.Module):
    def __init__(self, cfg: QflexConfig, policy_dim: int, critic_dim: int,
                 action_dim: int, reward_groups: tuple[str, ...], num_envs: int,
                 device: torch.device | str = "cpu"):
        super().__init__()
        self.cfg, self.reward_groups, self.num_envs = cfg, reward_groups, num_envs
        self.policy_dim, self.critic_dim, self.action_dim = policy_dim, critic_dim, action_dim
        self.reference = ReferencePolicy(policy_dim, action_dim, cfg.hidden, squash=cfg.action_mode == "official")
        self.critic = Critics(critic_dim, action_dim, len(reward_groups), cfg.hidden)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.flow = RenormMLP(policy_dim + action_dim + 1, action_dim, cfg.hidden)
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))
        self.to(device)
        capture = cfg.capture_updates and self.device.type == "cuda"
        self.critic_optimizer = build_optimizer(self.critic, lr=cfg.lr, kind="adam", adam_betas=(0.5, 0.999), capturable=capture)
        self.reference_optimizer = build_optimizer(self.reference, lr=cfg.lr, kind="adam", adam_betas=(0.5, 0.999), capturable=capture)
        self.flow_optimizer = build_optimizer(self.flow, lr=cfg.lr, kind="adam", adam_betas=(0.5, 0.999), capturable=capture)
        self._critic_update = CapturedUpdate(self._update_critic, self, self.critic_optimizer, capture, label="Qflex critic")
        self._reference_update = CapturedUpdate(self._update_reference, self, self.reference_optimizer, capture, label="Qflex reference")
        self._flow_update = CapturedUpdate(self._update_flow, self, self.flow_optimizer, capture, label="Qflex flow")
        self.replay = self.prior = None
        self._warming_up = False

    @property
    def device(self):
        return self.updates.device

    def training_state_dict(self):
        return {"policy": self.state_dict(), **{name + "_optimizer": getattr(self, name + "_optimizer").state_dict()
                                               for name in ("critic", "reference", "flow")}}

    def load_training_state_dict(self, state):
        self.load_state_dict(state["policy"])
        for name in ("critic", "reference", "flow"):
            getattr(self, name + "_optimizer").load_state_dict(state[name + "_optimizer"])
            getattr(self, "_" + name + "_update").reset()

    def _integrate(self, obs, initial):
        action = initial
        for i in range(self.cfg.flow_steps):
            time = torch.full_like(action[..., :1], (i + 1) / self.cfg.flow_steps)
            velocity = self.flow(torch.cat((obs, action, time), -1))
            action = action + velocity.clamp(-self.cfg.flow_steps, self.cfg.flow_steps) / self.cfg.flow_steps
        return action

    @torch.no_grad()
    def act(self, tensordict, *, deterministic=False):
        obs = stack_groups(tensordict["observation"], self.cfg.policy_obs_keys)
        shape = (*obs.shape[:-1], self.action_dim)
        if self._warming_up:
            tensordict["action"] = (
                torch.empty(shape, device=self.device).uniform_(-1, 1)
                if self.cfg.action_mode == "official"
                else torch.randn(shape, device=self.device) * self.cfg.warmup_std
            )
            return tensordict
        noise = torch.zeros(shape, device=self.device) if deterministic else torch.randn(shape, device=self.device)
        initial = self.reference(obs, noise)
        flow_action = self._integrate(obs, initial)
        # Reference exp_prob is zero initially and becomes one after the first update.
        action = torch.where(self.updates > 0, flow_action, initial)
        tensordict["action"] = action.clamp(-1, 1) if self.cfg.action_mode == "official" else action
        return tensordict

    @torch.no_grad()
    def collect(self, env, steps, carry):
        if self.replay is None:
            self.replay = ReplayBuffer(self.cfg.buffer_steps, self.num_envs, self.device)
            if self.cfg.prior_data is not None:
                self.prior = ReplayBuffer.from_rollout(self.cfg.prior_data)
                data = self.prior.storage
                if data["action"].shape[-1] != self.action_dim:
                    raise ValueError("Prior action dimension does not match Qflex")
                for key in ("observation", ("next", "observation")):
                    if (stack_groups(data[key], self.cfg.policy_obs_keys).shape[-1] != self.policy_dim
                            or stack_groups(data[key], self.cfg.critic_obs_keys).shape[-1] != self.critic_dim):
                        raise ValueError("Prior observation dimensions do not match Qflex")
                if set(data["next", "reward"].keys()) != set(self.reward_groups):
                    raise ValueError("Prior reward groups do not match Qflex")
                self.prior.subsample_envs(self.cfg.prior_fraction, self.cfg.prior_fraction_seed)
                self.prior.compute_return(self.cfg.gamma, lambda rewards: torch.cat([
                    rewards[key].sum(-1, keepdim=True) for key in self.reward_groups
                ], -1))
                self.prior.to(self.device)
        return collect_rollout(env, self, steps, carry)

    def warmup(self, env, carry):
        # Keep the collector/reset lifecycle while using the configured exploration distribution.
        self._warming_up = True
        try:
            return self.collect(env, self.cfg.warmup_steps, carry)
        finally:
            self._warming_up = False

    @torch.no_grad()
    def record(self, transition):
        self.replay.add(transition.select("observation", "action", ("mdp_state", "episode_step"),
                        ("next", "observation"), ("next", "reward"), ("next", "terminated"), ("next", "done")))
        return transition.exclude("physical_state", ("next", "physical_state"))

    def _update_critic(self, batch):
        cfg = self.cfg
        with torch.no_grad():
            next_action = self.reference(batch["policy_next"], batch["noise"])
        predictions = self.critic(torch.cat((batch["critic_obs"], batch["critic_next"])),
                                  torch.cat((batch["action"], next_action)), update_stats=True)
        current, successor = predictions.chunk(2, 0)
        target = batch["reward"] * cfg.reward_scale + cfg.gamma * (~batch["terminated"]) * successor.detach().min(-2).values
        loss = (current - target.unsqueeze(-2)).square().mean((0, 2)).sum()
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        average_gradients(self.critic.parameters())
        self.critic_optimizer.step()
        with torch.no_grad():
            for source, target_buffer in zip(self.critic.buffers(), self.critic_target.buffers(), strict=True):
                target_buffer.copy_(source)
        return TensorDict({"critic/loss": loss.detach()}, [])

    def _update_reference(self, batch):
        action = self.reference(batch["policy_obs"], batch["noise"], update_stats=True)
        loss = -self.critic_target(batch["critic_obs"], action).min(-2).values.sum(-1).mean()
        self.reference_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        average_gradients(self.reference.parameters())
        self.reference_optimizer.step()
        return TensorDict({"reference/loss": loss.detach()}, [])

    def _improve_actions(self, obs, initial):
        action = initial.detach()
        max_update = (2 * math.sqrt(self.action_dim) if self.cfg.action_mode == "official"
                      else self.cfg.max_action_update_norm)
        for _ in range(self.cfg.grad_step_num):
            action = action.detach().requires_grad_(True)
            value = self.critic_target(obs, action).min(-2).values.sum()
            gradient, = torch.autograd.grad(value, action)
            step = (max_update / (gradient.norm(dim=-1, keepdim=True) + 1e-6)).clamp_max(self.cfg.grad_step_size)
            action = action + step * gradient
        return action.detach()

    def _update_flow(self, batch):
        with torch.no_grad():
            initial = self.reference(batch["policy_next"], batch["noise"])
        endpoint = self._improve_actions(batch["critic_next"], initial)
        time = batch["time"]
        interpolated = initial.lerp(endpoint, time)
        velocity = self.flow(torch.cat((batch["policy_next"], interpolated, time), -1), update_stats=True)
        loss = (velocity - (endpoint - initial)).square().mean()
        self.flow_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        average_gradients(self.flow.parameters())
        self.flow_optimizer.step()
        with torch.no_grad():
            gain = (self.critic_target(batch["critic_next"], endpoint).min(-2).values
                    - self.critic_target(batch["critic_next"], initial).min(-2).values).sum(-1).mean()
            for source, target in zip(self.critic.parameters(), self.critic_target.parameters(), strict=True):
                target.lerp_(source, self.cfg.tau)
            self.updates.add_(1)
        return TensorDict({"flow/loss": loss.detach(), "flow/q_gain": gain,
                           "flow/displacement": (endpoint - initial).norm(dim=-1).mean()}, [])

    def train_op(self, batch):
        cfg = self.cfg
        for _ in range(cfg.update_every * cfg.utd_ratio):
            rows, _ = sample_replay_mix(self.replay, self.prior, cfg.batch_size, cfg.prior_data_ratio, 1)
            rows = rows[:, 0]
            inputs = TensorDict({
                "policy_obs": stack_groups(rows["observation"], cfg.policy_obs_keys),
                "policy_next": stack_groups(rows["next", "observation"], cfg.policy_obs_keys),
                "critic_obs": stack_groups(rows["observation"], cfg.critic_obs_keys),
                "critic_next": stack_groups(rows["next", "observation"], cfg.critic_obs_keys),
                "action": rows["action"], "terminated": rows["next", "terminated"],
                "reward": torch.cat([rows["next", "reward", key].sum(-1, keepdim=True) for key in self.reward_groups], -1),
                "noise": torch.randn(cfg.batch_size, self.action_dim, device=self.device),
                "time": torch.rand(cfg.batch_size, 1, device=self.device),
            }, [cfg.batch_size])
            metrics = dict(self._critic_update(inputs).items())
            metrics.update(dict(self._reference_update(inputs).items()))
            metrics.update(dict(self._flow_update(inputs).items()))
        values = torch.stack(tuple(metrics.values())).cpu().tolist()
        return {**dict(zip(metrics, values, strict=True)), "replay/steps": float(self.replay.filled)}
