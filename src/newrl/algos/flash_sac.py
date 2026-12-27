"""FlashSAC-style SAC with bounded linear weights.

This keeps NewRL's replay, prior-reset, hindsight, reward-group and diagnostic
interfaces while adding the most relevant FlashSAC stabilization mechanism.
Actions remain samples from an ordinary Gaussian. The existing soft action
bound penalty is retained, so this algorithm does not use a squashed policy.
"""

from dataclasses import dataclass
import math
from typing import ClassVar, TYPE_CHECKING, override

import torch
from torch import nn
import torch.nn.functional as F

from newrl.algos.sac import SAC, SACConfig
from newrl.algos.common.batch import group_width
from newrl.utils.config import cs

if TYPE_CHECKING:
    from newrl.core.env import StatefulEnvironment


@torch.no_grad()
def _normalize_linear_weights(module: nn.Module) -> None:
    """Project hidden linear rows onto the unit sphere.

    The SAC actor's final projection is intentionally skipped. FlashSAC's
    original tanh policy can normalize its output projection to unit rows because
    tanh bounds actions. NewRL deliberately uses an unsquashed Gaussian with a
    soft action penalty, so the existing zero-initialized SAC output head is the
    appropriate parameterization.
    """
    for name, layer in module.named_modules():
        if name in {"head", "predictor"}:
            continue
        if isinstance(layer, nn.Linear):
            layer.weight.copy_(F.normalize(layer.weight, dim=-1, eps=1e-8))


@dataclass
class FlashSACConfig(SACConfig):
    algo_id: ClassVar[str] = "flash_sac"
    name: str = "flash_sac"
    capture_update: bool = True
    compile_update: bool = True
    muon: bool = False
    actor_architecture: str = "residual"
    critic_architecture: str = "residual"
    actor_hidden: tuple[int, ...] = (384, 384)
    critic_hidden: tuple[int, ...] = (384, 384)
    weight_normalization: bool = True
    lr_schedule: bool = False
    lr_warmup_steps: int = 100
    lr_decay_steps: int = 20_000
    lr_end_ratio: float = 0.5

    def build(self, env: "StatefulEnvironment") -> "FlashSAC":
        groups = tuple(env.mdp.rewards)
        if not groups:
            raise ValueError("FlashSAC requires at least one reward group")
        return FlashSAC(
            self, group_width(env.mdp, self.policy_obs_keys),
            group_width(env.mdp, self.critic_obs_keys), env.action_dim, groups,
            env.num_envs, tuple(env.mdp.rewards[name].discounted_bounds(self.gamma) for name in groups),
            device=env.device,
        )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.lr_warmup_steps < 0 or self.lr_decay_steps < 1 or not 0 < self.lr_end_ratio <= 1:
            raise ValueError("Invalid FlashSAC learning-rate schedule")


class FlashSAC(SAC):
    """SAC with FlashSAC's per-step weight projection."""

    cfg: FlashSACConfig

    def __init__(self, cfg: FlashSACConfig, *args, **kwargs) -> None:
        super().__init__(cfg, *args, **kwargs)
        self._flash_critic_step = 0
        self._flash_actor_step = 0
        self._flash_critic_scheduler = None
        self._flash_actor_scheduler = None
        if cfg.lr_schedule:
            if cfg.capture_update:
                raise ValueError("FlashSAC lr_schedule is incompatible with CUDA graph capture")
            self._flash_critic_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.critic_optimizer, lr_lambda=self._lr_multiplier,
            )
            self._flash_actor_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.actor_optimizer, lr_lambda=self._lr_multiplier,
            )
        if cfg.weight_normalization:
            _normalize_linear_weights(self.actor)
            _normalize_linear_weights(self.critic)
            _normalize_linear_weights(self.actor_target)
            _normalize_linear_weights(self.critic_target)

    def _lr_multiplier(self, step: int) -> float:
        cfg = self.cfg
        if step < cfg.lr_warmup_steps:
            return (step + 1) / max(cfg.lr_warmup_steps, 1)
        progress = min((step - cfg.lr_warmup_steps) / cfg.lr_decay_steps, 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.lr_end_ratio + (1.0 - cfg.lr_end_ratio) * cosine

    @override
    def training_state_dict(self) -> dict:
        state = super().training_state_dict()
        if self.cfg.lr_schedule:
            state["schedule_steps"] = {"critic": self._flash_critic_step, "actor": self._flash_actor_step}
        return state

    @override
    def load_training_state_dict(self, state: dict) -> None:
        super().load_training_state_dict(state)
        if self.cfg.lr_schedule:
            steps = state["schedule_steps"]
            self._flash_critic_step, self._flash_actor_step = steps["critic"], steps["actor"]
            for scheduler, step in ((self._flash_critic_scheduler, self._flash_critic_step),
                                    (self._flash_actor_scheduler, self._flash_actor_step)):
                scheduler.last_epoch = step
                for group, base in zip(scheduler.optimizer.param_groups, scheduler.base_lrs, strict=True):
                    group["lr"] = base * self._lr_multiplier(step)

    def _post_critic_update(self) -> None:
        if self.cfg.weight_normalization:
            _normalize_linear_weights(self.critic)
        if self._flash_critic_scheduler is not None:
            self._flash_critic_scheduler.step()
            self._flash_critic_step += 1

    def _post_actor_update(self) -> None:
        if self.cfg.weight_normalization:
            _normalize_linear_weights(self.actor)
        if self._flash_actor_scheduler is not None:
            self._flash_actor_scheduler.step()
            self._flash_actor_step += 1


cs.store(FlashSACConfig.algo_id, FlashSACConfig(), group="algo")
cs.store("flash_sac_agree_clip", FlashSACConfig(
    name="flash_sac_agree_clip", action_grad_clip=3.0, critic_agreement=True,
), group="algo")
