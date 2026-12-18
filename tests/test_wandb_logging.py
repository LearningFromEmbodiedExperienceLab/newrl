"""W&B metric axes and profiling payloads without a network connection."""

import unittest
from types import SimpleNamespace
from unittest.mock import call, patch

from newrl.utils.logging import RunLogger, WandbConfig


class WandbLoggingTests(unittest.TestCase):
    def test_axes_and_sampled_performance(self) -> None:
        with patch("wandb.init") as init:
            logger = RunLogger(WandbConfig(), {})
            run = init.return_value
            run.define_metric.assert_has_calls(
                [
                    call("learning/*", step_metric="env_frames", step_sync=False),
                    call("performance/*", step_metric="iteration", step_sync=False),
                    call("diagnostics/*", step_metric="iteration", step_sync=False),
                ]
            )

            for section in ("reward_episode", "reward_active", "metric_episode", "metric_active",
                            "episode_native", "episode_prior", "endings"):
                run.define_metric.assert_any_call(f"{section}/*", step_metric="env_frames", step_sync=False)
            logger.log(
                {
                    "env_frames": 128,
                    "train/return": 2.5,
                    "timing/mdp_ms": 0.5,
                    "timing_share/mdp": 10.0,
                    "train/reward_episode/task/tracking": 0.6,
                    "train/reward_active/task/tracking": 1.0,
                    "train/metric_episode/success": 1.0,
                    "train/metric_active/success": 1.0,
                    "train/episode_prior/length": 1.0,
                    "train/episode_native/return": 1.0,
                    "train/termination/fall": 0.2,
                    "actor/kl": 0.01,
                    "performance/rollout_time": 0.02,
                    "performance/training_time": 0.03,
                    "performance/train_steps_per_s": 2560,
                    "memory/rollout/torch_peak_mib": 48.5,
                    "memory/rollout/device_used_mib": 64,
                    "performance/replay_mib": 1536.0,
                },
                iteration=1,
            )
            run.log.assert_called_once_with(
                {
                    "iteration": 1,
                    "env_frames": 128,
                    "learning/return": 2.5,
                    "timing/mdp_ms": 0.5,
                    "timing_share/mdp": 10.0,
                    "reward_episode/task/tracking": 0.6,
                    "reward_active/task/tracking": 1.0,
                    "metric_episode/success": 1.0,
                    "metric_active/success": 1.0,
                    "episode_prior/length": 1.0,
                    "episode_native/return": 1.0,
                    "endings/termination/fall": 0.2,
                    "diagnostics/actor/kl": 0.01,
                    "performance/rollout_ms": 20,
                    "performance/update_ms": 30,
                    "performance/train_steps_per_s": 2560,
                    "performance/rollout_peak_allocated_mib": 48.5,
                    "performance/rollout_device_used_mib": 64,
                    "performance/replay_mib": 1536.0,
                },
                commit=True,
            )

            logger.log({"env_frames": 256, "train/return": 3}, iteration=2)
            logger.finish()
            self.assertEqual(run.log.call_count, 2)
            run.log.assert_called_with(
                {"iteration": 2, "env_frames": 256, "learning/return": 3},
                commit=True,
            )

    def test_finish_flushes_profile_details_as_table_rows(self) -> None:
        with patch("wandb.init") as init:
            logger = RunLogger(WandbConfig(), {})
            run = init.return_value
            logger.log(
                {
                    "env_frames": 128,
                    "profile/ppo/update/host_ms": 7.5,
                    "profile/ppo/update/calls": 4,
                    "memory/buffers/optimizer_mib": 32,
                    "performance/world_model_time": 0.04,
                },
                iteration=1,
            )
            run.log.assert_called_once_with({"iteration": 1, "env_frames": 128}, commit=True)
            logger.finish()

            table = run.log.call_args.args[0]["performance/profile"]
            self.assertEqual(table.columns, ["iteration", "env_frames", "metric", "value", "unit"])
            self.assertEqual(
                table.data,
                [
                    [1, 128, "profile/ppo/update/host_ms", 7.5, "ms"],
                    [1, 128, "profile/ppo/update/calls", 4, "count"],
                    [1, 128, "memory/buffers/optimizer_mib", 32, "MiB"],
                    [1, 128, "performance/world_model_time", 40, "ms"],
                ],
            )
