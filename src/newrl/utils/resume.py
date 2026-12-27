"""Continue training from a saved checkpoint in a new run."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from newrl.algos.common.normalization import ReturnNormalization
from newrl.utils.checkpoints import resolve_checkpoint
from newrl.utils.config import ConfigError, dump, load

if TYPE_CHECKING:
    from newrl.core.env import StatefulEnvironment
    from newrl.core.learners import TrainingConfig, TrainingLearner


def load_training_checkpoint(path: Path, *, mmap: bool = False) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)
    version = checkpoint["config"].get("version")
    if version != 1:
        raise ConfigError(f"Unsupported checkpoint config version {version!r}")
    return checkpoint


def resumed_config(config_cls: type, overrides: Sequence[str]) -> Any | None:
    """Return the checkpoint's own configuration when ``resume=`` is given."""
    specs = [token.partition("=")[2] for token in overrides if token.startswith("resume=")]
    if not specs or specs[-1].lower() in ("none", "null"):
        return None
    if any(token.startswith("+exp") for token in overrides):
        raise ValueError("resume= starts from the checkpoint's configuration and cannot be combined with +exp=")
    try:
        saved = load_training_checkpoint(resolve_checkpoint(specs[-1]), mmap=True)["config"]
    except OSError as error:
        raise ConfigError(str(error)) from error
    config = config_cls(**{name: load(value) for name, value in saved.items() if name != "version"})
    # The parent's display name would label two different runs.
    return replace(config, logger=replace(config.logger, name=None))


def _optimizer_groups(policy: "TrainingLearner") -> list[dict[str, Any]]:
    return [group for value in vars(policy).values() if hasattr(value, "param_groups")
            for group in value.param_groups]


def restore_learner(
    policy: "TrainingLearner", checkpoint: dict[str, Any],
    algo: "TrainingConfig", env: "StatefulEnvironment",
) -> None:
    """Load training state while keeping the optimizer settings that ``algo`` changes.

    Optimizer state includes settings such as the learning rate, so loading it
    would silently undo an override like ``algo.lr=1e-4``. Building the parent's
    learner tells such an override apart from a rate that adapted during training.
    """
    saved = checkpoint["config"]["algo"]
    parent = load(saved)
    if parent.algo_id != algo.algo_id:
        raise ConfigError(f"Checkpoint contains {parent.algo_id}, requested {algo.algo_id}")
    missing = policy.training_state_dict().keys() - checkpoint.keys()
    if missing:
        raise ConfigError(f"Checkpoint has no {', '.join(sorted(missing))}. Resume from a numbered checkpoint "
                          "of a run with the same optimizers.")
    changed = []
    if dump(algo) != saved:
        groups = _optimizer_groups(policy)
        reference = _optimizer_groups(parent.build(env))
        if len(groups) != len(reference):
            raise ConfigError("The overrides change the optimizer layout, so its state cannot be resumed")
        changed = [
            # A learner with a schedule derives its rate from the restored step.
            {key: value for key, value in group.items()
             if key != "params" and not (key == "lr" and "initial_lr" in group) and value != old.get(key)}
            for group, old in zip(groups, reference, strict=True)
        ]
    policy.load_training_state_dict(checkpoint)
    # Loading replaces the group dicts, so look them up again.
    for group, settings in zip(_optimizer_groups(policy), changed):
        group.update(settings)
    # Every world restarts, so the parent's partial episodes must not carry over.
    for module in policy.modules():
        if isinstance(module, ReturnNormalization):
            module.returns.zero_()
