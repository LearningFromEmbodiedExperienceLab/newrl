"""Playback and controller checkpoint selection."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from newrl.utils.checkpoints import resolve_checkpoint
from newrl.utils.config import ConfigError


class CheckpointTests(unittest.TestCase):
    def test_local_path_latest_and_pinned(self):
        with tempfile.TemporaryDirectory() as root, patch("newrl.utils.checkpoints.TRAIN_OUTPUT_DIR", Path(root)):
            directory = Path(root) / "task/checkpoints/abc123"
            directory.mkdir(parents=True)
            first = directory / "checkpoint_000250.pt"
            first.write_bytes(b"first")
            self.assertEqual(resolve_checkpoint(str(first)), first)
            self.assertEqual(resolve_checkpoint("run:abc123"), first)
            last = directory / "checkpoint_001000.pt"
            last.write_bytes(b"last")
            (directory / "checkpoint_001500.pt").touch()
            self.assertEqual(resolve_checkpoint("run:abc123"), last)
            self.assertEqual(resolve_checkpoint("run:abc123:250"), first)
            with self.assertRaises(FileNotFoundError):
                resolve_checkpoint("run:abc123:500")
            with self.assertRaises(ConfigError):
                resolve_checkpoint("run:../abc123")
