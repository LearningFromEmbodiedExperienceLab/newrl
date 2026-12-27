"""Resuming training from a checkpoint."""

import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from newrl.algos.flash_sac import FlashSAC, FlashSACConfig
from newrl.algos.sac import SAC, SACConfig
from newrl.commands import train as module
from newrl.commands.train import TrainConfig
from newrl.utils.config import ConfigError, dump, resolve
from newrl.utils.resume import _optimizer_groups, restore_learner, resumed_config


def _learner(cfg, kind=SAC):
    return kind(cfg, 4, 4, 2, ("task",), 3, ((-1.0, 1.0),), device=torch.device("cpu"))


class ResumeTests(unittest.TestCase):
    def _saved(self, root, overrides=()):
        cfg = resolve(TrainConfig, ["task=AnymalLocoFlat", "algo=sac", "logger.name=parent", *overrides])
        policy = SimpleNamespace(training_state_dict=lambda: {"policy": {}})
        return module._save_checkpoint(Path(root), policy, cfg, 250, 1000)

    def test_checkpoint_supplies_config_and_overrides_apply(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._saved(root, ["task.num_envs=7", "algo.gamma=0.9", "seed=5", "iterations=400"])
            tokens = [f"resume={path}", "algo.lr=0.001"]
            cfg = resolve(TrainConfig, tokens, base=resumed_config(TrainConfig, tokens))
            self.assertEqual((cfg.task.num_envs, cfg.algo.gamma, cfg.seed, cfg.iterations), (7, 0.9, 5, 400))
            self.assertEqual((cfg.algo.lr, cfg.resume, cfg.logger.name), (0.001, str(path), None))
            with self.assertRaisesRegex(ValueError, "exp="):
                resumed_config(TrainConfig, [*tokens, "+exp=any"])
            with self.assertRaisesRegex(ConfigError, "already completed 250"), redirect_stdout(StringIO()):
                module.train([f"resume={path}", "iterations=250", "status=false"])
            with self.assertRaises(ConfigError):
                module.train([f"resume={root}/missing.pt"])
        self.assertIsNone(resumed_config(TrainConfig, ["task=AnymalLocoFlat", "algo=sac"]))

    def _checkpoint(self, cfg, policy):
        return {**policy.training_state_dict(), "config": {"version": 1, "algo": dump(cfg)}}

    def test_optimizer_overrides_survive_loading(self):
        cfg = SACConfig(compile_update=False, capture_update=False)
        parent = _learner(cfg)
        with torch.no_grad():
            parent.actor.head.bias.add_(1)
        # A rate that moved during training is state, not configuration.
        for group in _optimizer_groups(parent):
            group["lr"] = 0.123
        parent.value_norm.returns = torch.ones(3, 1)
        checkpoint = self._checkpoint(cfg, parent)
        with patch.object(SACConfig, "build", lambda self, env: _learner(self)):
            for changed, lr in ((cfg, 0.123), (replace(cfg, action_grad_clip=3.0), 0.123), (replace(cfg, lr=0.5), 0.5)):
                policy = _learner(changed)
                restore_learner(policy, checkpoint, changed, None)
                self.assertEqual({group["lr"] for group in policy.actor_optimizer.param_groups}, {lr})
                torch.testing.assert_close(policy.actor.head.bias, parent.actor.head.bias)
                self.assertFalse(policy.value_norm.returns.any())
        with self.assertRaisesRegex(ConfigError, "actor_optimizer"):
            restore_learner(_learner(cfg), {"policy": {}, "config": checkpoint["config"]}, cfg, None)
        with self.assertRaisesRegex(ConfigError, "requested flash_sac"):
            restore_learner(parent, checkpoint, FlashSACConfig(), None)

    def test_flash_schedule_continues(self):
        cfg = FlashSACConfig(compile_update=False, capture_update=False, lr_schedule=True,
                             lr_warmup_steps=2, lr_decay_steps=20)
        parent = _learner(cfg, FlashSAC)
        for _ in range(9):
            parent.critic_optimizer.step()
            parent._post_critic_update()
        checkpoint = self._checkpoint(cfg, parent)
        changed = replace(cfg, lr=2 * cfg.lr)
        with patch.object(FlashSACConfig, "build", lambda self, env: _learner(self, FlashSAC)):
            for config, factor in ((cfg, 1), (changed, 2)):
                policy = _learner(config, FlashSAC)
                restore_learner(policy, checkpoint, config, None)
                self.assertAlmostEqual(policy.critic_optimizer.param_groups[0]["lr"],
                                       factor * parent.critic_optimizer.param_groups[0]["lr"])


if __name__ == "__main__":
    unittest.main()
