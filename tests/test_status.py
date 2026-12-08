"""Terminal status rows stay readable on a TTY and in a pipe."""

import io
import unittest
from types import SimpleNamespace
from typing import override

from newrl.utils.status import (
    StatusBoard, format_count, format_rate, gpu_memory_row, playback_rows, quiet_simulator_logs, viewer_url,
)


class _TTY(io.StringIO):
    @override
    def isatty(self) -> bool:
        return True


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
