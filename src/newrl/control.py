"""Load a trained policy as a frozen low-level controller."""

from typing import TYPE_CHECKING

import torch

from newrl.core.learners import LearnerConfig
from newrl.utils.config import load
from newrl.utils.wandb import CHECKPOINT_CACHE_DIR, resolve_checkpoint

if TYPE_CHECKING:
    from newrl.core.env import StatefulEnvironment


def load_controller(checkpoint: str, env: "StatefulEnvironment") -> torch.nn.Module:
    """Build the learner a checkpoint was trained with and freeze its weights.

    ``env`` must present the controller's own observation groups and action
    layout. The state dict shapes are that contract: a downstream task whose
    observations have drifted from the task the controller trained on fails
    here instead of silently feeding the policy a wrong vector.

    The returned module is in eval mode with gradients disabled, so its
    observation normalizer no longer tracks statistics. Call ``act`` with
    ``deterministic=True`` to drive it.
    """
    path = resolve_checkpoint(checkpoint, CHECKPOINT_CACHE_DIR)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["config"]
    version = config.get("version")
    if version != 1:
        raise ValueError(f"Unsupported checkpoint config version {version!r}")
    algo = load(config["algo"])
    if not isinstance(algo, LearnerConfig):
        raise ValueError(f"Unsupported checkpoint algorithm {type(algo).__name__}")
    controller = algo.build(env)
    controller.load_state_dict(saved["policy"])
    controller.eval()
    controller.requires_grad_(False)
    return controller
