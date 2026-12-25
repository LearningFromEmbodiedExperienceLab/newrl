import subprocess
import shlex
import sys
import tempfile
from time import monotonic, sleep
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from newrl.commands.play_attach import TrainingMonitor, run_directory
from newrl.commands.ssh_attach import RemoteRun, ssh_target
from newrl.commands.train import TrainConfig, _save_checkpoint
from newrl.core.configs import EnvironmentConfig
from newrl.algos.ppo import PPOConfig
from newrl.utils.config import ConfigError


class MonitorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.policy = torch.nn.BatchNorm1d(2)
        self.cfg = TrainConfig(EnvironmentConfig(name="test"), PPOConfig())

    def save(self, iteration, preview=True):
        self.policy.running_mean.fill_(iteration)
        if not preview:
            self.policy.training_state_dict = lambda: {"policy": self.policy.state_dict(), "optimizer": {}}
        return _save_checkpoint(self.directory, self.policy, self.cfg, iteration, 100, preview=preview)

    def test_manual_and_auto_reload_buffers_and_ignore_older_snapshots(self):
        self.save(12, False)
        self.save(10)
        monitor = TrainingMonitor(self.directory, False)
        self.assertEqual(monitor.initial()["iteration"], 12)
        other = torch.nn.BatchNorm1d(2)
        self.save(15)
        self.assertFalse(monitor.refresh(other))
        self.assertEqual(monitor.status()["latest"], 15)
        monitor.control("load", {})
        self.assertTrue(monitor.refresh(other))
        self.assertFalse(other.training)
        self.assertEqual(other.running_mean.tolist(), [15, 15])
        self.save(16)
        self.save(18, False)
        monitor.control("auto", {"enabled": True})
        self.assertTrue(monitor.refresh(other))
        self.assertEqual(other.running_mean.tolist(), [18, 18])
        monitor.control("load", {})
        self.assertFalse(monitor.refresh(other))

    def test_preview_and_request_lifecycle(self):
        monitor = TrainingMonitor(self.directory, True)
        with self.assertRaises(ValueError):
            monitor.control("request", {})
        monitor.active.touch()
        monitor.control("request", {})
        self.assertTrue(monitor.status()["pending"])
        self.save(1)
        self.save(2)
        self.assertEqual(len(list(self.directory.glob("*.pt"))), 1)
        snapshot = monitor.initial()
        self.assertEqual(snapshot["iteration"], 2)
        self.assertNotIn("optimizer", snapshot)

    def test_ssh_targets(self):
        self.assertEqual(ssh_target("alias:12345678"), ("alias", "12345678"))
        self.assertEqual(ssh_target("user@host:/some path"), ("user@host", "/some path"))
        self.assertIsNone(ssh_target("12345678"))
        with self.assertRaises(ConfigError):
            ssh_target("-option:run")

    def test_remote_reconnect_and_manual_refresh(self):
        # Execute the actual remote helper locally with pipes in place of SSH.
        popen = subprocess.Popen

        def local(command, **kwargs):
            return popen([sys.executable, *shlex.split(command[-1])[1:]], **kwargs)

        def wait(predicate):
            deadline = monotonic() + 10
            while not predicate():
                self.assertLess(monotonic(), deadline, remote.message)
                sleep(0.05)

        cache = self.directory / "cache"
        cache.mkdir()
        remote = RemoteRun("alias", str(self.directory), ".", cache)
        monitor = TrainingMonitor(cache, False, remote)
        (self.directory / ".preview-enabled").touch()
        with patch("newrl.commands.ssh_attach.subprocess.Popen", side_effect=local):
            remote.thread.start()
            try:
                wait(lambda: (self.directory / ".preview-request").exists())
                (self.directory / ".preview-request").unlink()
                self.save(5)
                self.assertTrue(remote.ready.wait(5))
                self.assertEqual(monitor.initial()["iteration"], 5)
                monitor.control("request", {})
                wait(lambda: (self.directory / ".preview-request").exists())
                remote.process.kill()
                remote.wake.set()
                wait(lambda: "Retrying" in remote.message)
                self.assertEqual(monitor.status()["loaded"], 5)
                self.save(7, False)
                wait(lambda: monitor.status()["latest"] == 7)
                self.assertFalse(monitor.refresh(self.policy))
                monitor.control("load", {})
                self.assertTrue(monitor.refresh(self.policy))
                self.assertEqual(monitor.loaded, 7)
                self.assertEqual(torch.load(cache / "latest.pt", weights_only=True)["iteration"], 7)
            finally:
                remote.close()

    def test_remote_timestamped_run_lookup(self):
        from newrl.commands.ssh_attach import _HELPER
        import json

        directory = self.directory / "outputs_train/task/checkpoints/20261226-102030Z-12345678"
        directory.mkdir(parents=True)
        proc = subprocess.run(
            [sys.executable, "-c", _HELPER],
            input=json.dumps({"target": "12345678", "workspace": str(self.directory)}) + "\n",
            text=True, capture_output=True, check=True,
        )
        self.assertEqual(json.loads(proc.stdout)["run"], directory.name)

    def test_run_id_resolution(self):
        with patch("newrl.utils.checkpoints.TRAIN_OUTPUT_DIR", self.directory):
            path = self.directory / "a/checkpoints/12345678"
            path.mkdir(parents=True)
            self.assertEqual(run_directory("12345678"), path)
            self.assertEqual(run_directory(str(path)), path)
            (self.directory / "b/checkpoints/12345678").mkdir(parents=True)
            with self.assertRaises(ConfigError):
                run_directory("12345678")
