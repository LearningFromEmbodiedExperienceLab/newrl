"""Terminal status rows stay readable on a TTY and in a pipe."""

import io
import unittest
from types import SimpleNamespace
from typing import override

from newrl.utils.training_status import TrainingStatus
from newrl.utils.status import (
    StatusBoard, format_count, format_rate, gpu_memory_row, playback_rows, quiet_simulator_logs, viewer_url,
)


class _TTY(io.StringIO):
    @override
    def isatty(self) -> bool:
        return True


class TrainingStatusTests(unittest.TestCase):
    def setUp(self):
        self.display = TrainingStatus("AS2LocoFlat", "ppo", 4090, 1000, 500)
        self.metrics = {
            "env_frames": 4090 * 1050, "performance/train_steps_per_s": 200000,
            "performance/rollout_fps": 300000, "performance/rollout_time": 0.2,
            "performance/training_time": 0.1, "performance/iter_time": 0.3,
            "actor/approx_kl": 0.01, "custom/loss": 0.3,
        }
        self.window = {
            "train/episodes_in_window": 3, "train/episodes": 8, "train/return": 12,
            "train/reward_mean": 0.25, "train/episode_len": 48,
            "train/termination_rate": 1 / 3, "train/truncation_rate": 2 / 3,
            "train/termination/tilt": 1 / 3, "train/truncation/timeout": 2 / 3,
            "train/reward_episode/g/small": 0.03, "train/reward_episode/g/large": -0.8,
            "train/metric_active/speed_error": 0.12,
        }

    def render(self, size=(100, 25)):
        return self.display.rows(self.metrics, completed=100, eta="00:01:00", size=size,
                                 gpu="gpu 4.0/24.0 GiB", trackio_path="team/project/run")

    def test_independent_windows_and_timing(self):
        self.display.record_window(500 * 4090, self.window | {"train/return": 9})
        self.display.record_profile(550 * 4090, {
            "timing/rollout_ms": 8, "timing/physics_graph_ms": 4, "timing_share/physics_graph": 50,
        })
        self.display.record_window(1000 * 4090, self.window)
        text = "\n".join(self.render())
        for item in ("step 1,050", "ending at 1,000", "return 12 (+3)", "term/tilt", "trunc/timeout",
                     "speed_error", "actor/approx_kl", "custom/loss", "reported at step 550",
                     "physics_graph", "4.00 ms 50.0%"):
            self.assertIn(item, text)
        self.assertLess(text.index("large"), text.index("small"))

    def test_reward_labels_keep_groups_only_for_duplicate_terms(self):
        self.display.record_window(1000 * 4090, self.window | {"train/reward_episode/another/large": 0.1})
        text = " ".join(self.render())
        self.assertIn("g/large", text)
        self.assertIn("another/large", text)
        self.assertIn("small", text)
        self.assertNotIn("g/small", text)

    def test_empty_window_replaces_old_returns(self):
        self.assertIn("First episode window", " ".join(self.render()))
        self.display.record_window(500 * 4090, self.window)
        self.display.record_window(1000 * 4090, {
            "train/episodes_in_window": 0, "train/episodes": 8, "train/reward_mean": 0.3,
        })
        text = " ".join(self.render())
        self.assertIn("No completed episodes", text)
        self.assertIn("reward/step 0.3", text)
        for key in ("return", "terminated", "truncated", "nan", "inf"):
            self.assertNotIn(key, text)

    def test_terminal_bounds_and_pipe(self):
        self.display.record_window(1000 * 4090, self.window)
        self.metrics.update({f"model/very_long_metric_name_{i}": i for i in range(100)})
        for width, height in ((32, 6), (55, 14), (79, 23), (119, 30)):
            rows = self.render((width, height))
            self.assertLessEqual(len(rows), height)
            self.assertTrue(all(len(row) <= width for row in rows))
        stream = io.StringIO()
        StatusBoard(stream).update(self.render(None))
        self.assertEqual(stream.getvalue().count("\n"), 1)
        self.assertIn("large", stream.getvalue())
        self.assertNotIn("\x1b", stream.getvalue())


class StatusBoardTests(unittest.TestCase):
    def test_tty_rewrites_rows_in_place(self):
        stream = _TTY()
        board = StatusBoard(stream)
        board.update(["one", "two"])
        board.update(["three", "four"])
        text = stream.getvalue()
        self.assertIn("\x1b[2F", text)
        self.assertIn("\x1b[2Kthree\n\x1b[2Kfour\n", text)
        self.assertTrue(text.endswith("four\n"))

    def test_event_scrolls_above_the_rows(self):
        stream = _TTY()
        board = StatusBoard(stream)
        board.update(["status"])
        board.event("saved checkpoint")
        text = stream.getvalue()
        self.assertIn("saved checkpoint\n", text)
        self.assertTrue(text.endswith("status\n"))

    def test_pipe_prints_a_compact_line(self):
        stream = io.StringIO()
        board = StatusBoard(stream)
        board.update(["iter 1", "return 2"])
        board.event("saved")
        self.assertEqual(stream.getvalue(), "iter 1 | return 2\nsaved\n")

    def test_formats_and_playback_rows(self):
        self.assertEqual(format_count(410_000_000), "410.0M")
        self.assertEqual(format_rate(18_200), "18.2k/s")
        gib = 1024**3
        self.assertEqual(
            gpu_memory_row(
                used=4 * gib, total=12 * gib, allocated=3 * gib, reserved=4 * gib, replay=gib,
            ),
            "gpu 4.0/12.0 GiB   torch 3.0   cache 1.0   other 0.0   replay 1.0",
        )
        rows = playback_rows(
            name="LYM1Hiking", worlds=4, step=12, time_s=0.24,
            paused=False, resets=1, last="tilt", url="http://127.0.0.1:8081",
        )
        self.assertIn("running", rows[0])
        self.assertIn("last tilt", rows[1])
        self.assertIn("8081", rows[2])
        rows = playback_rows(
            name="Anymal", worlds=4, step=12, time_s=0.24,
            paused=False, resets=2, last="timeout", url=None,
            episode_metrics={"train/episodes": 2, "train/reward_mean": 1.25,
                             "train/return": 12.5, "train/episode_len": 10,
                             "train/termination_rate": 0.5},
        )
        self.assertIn("episodes 2   reward/step 1.250", rows)
        self.assertIn("return 12.50   length 10.0 steps   terminated 50%", rows)
        rows = playback_rows(
            name="Anymal", worlds=4, step=12, time_s=0.24,
            paused=False, resets=2, last=None, url=None,
            episode_metrics={"train/episodes": 2, "train/return": 12.5, "train/episode_len": 10,
                             "train/termination_rate": 0.5, "train/falls_per_1000_steps": 0.25},
        )
        self.assertIn("falls 0.25 per 1000 steps", rows)
        self.assertEqual(
            viewer_url(SimpleNamespace(server=SimpleNamespace(server_port=9))),
            "http://127.0.0.1:9",
        )

    def test_quiet_simulator_logs_raises_the_default_threshold(self):
        import warp as wp

        previous = wp.config.log_level
        wp.config.log_level = wp.LOG_INFO
        try:
            quiet_simulator_logs()
            self.assertEqual(wp.config.log_level, wp.LOG_WARNING)
            wp.config.log_level = wp.LOG_DEBUG
            quiet_simulator_logs()
            self.assertEqual(wp.config.log_level, wp.LOG_DEBUG)
        finally:
            wp.config.log_level = previous


if __name__ == "__main__":
    unittest.main()
