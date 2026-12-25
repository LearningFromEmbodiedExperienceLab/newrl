"""CLI environment selection from project and installation metadata."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from newrl import projects
from newrl.cli import main


class ProjectRoutingTests(unittest.TestCase):
    def setUp(self):
        self.parent = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.object(projects, "project_directory", return_value=self.parent)
        )
        self.active = self.enterContext(
            patch.object(projects, "entry_points", return_value=[])
        )

    def checkout(self, directory, namespace, *installed):
        root = self.parent / directory
        root.mkdir()
        (root / "pyproject.toml").write_text(
            f'[project.entry-points."newrl.projects"]\n{namespace} = "plugin:register"\n'
        )
        env = root / ".venv"
        if installed:
            (env / "bin").mkdir(parents=True)
            (env / "bin/newrl").touch()
            for name in installed:
                info = env / f"lib/python3.13/site-packages/{name}-1.dist-info"
                info.mkdir(parents=True)
                (info / "entry_points.txt").write_text(
                    f"[newrl.projects]\n{name} = plugin:register\n"
                )
        return env

    def test_commands_preserve_arguments_and_working_directory(self):
        env = self.checkout("my-project", "my_project", "my_project")
        cwd = Path.cwd()
        for command, args in [
            (
                "train",
                ["task=SpotLocoOffice", "algo=my_project:ppo", "algo.name=run 1"],
            ),
            ("play", ["num_envs=2", "task=my_project:Office(history=4)"]),
            ("train", ["+exp=my_project:anymal_ppo"]),
            (
                "play-timeline",
                ["task=SpotLocoFlat", "task.robots.robot=my_project:Spot"],
            ),
        ]:
            with (
                self.subTest(command=command),
                patch.object(projects.os, "execve") as launch,
            ):
                main([command, *args])
                binary, argv, environ = launch.call_args.args
                self.assertEqual(binary, env / "bin/newrl")
                self.assertEqual(argv, [str(binary), command, *args])
                self.assertEqual(environ["VIRTUAL_ENV"], str(env))
                self.assertEqual(environ["PATH"].split(os.pathsep)[0], str(env / "bin"))
                self.assertEqual(Path.cwd(), cwd)

    def test_core_and_installed_presets_do_not_dispatch(self):
        self.assertIsNone(
            projects.project_environment(
                [
                    'task=Foo(path="foo:bar")',
                    "algo=ppo",
                    "task.device=cuda:1",
                    "checkpoint=run:12345678",
                    "+exp=anymal_ppo_tuned",
                ]
            )
        )
        self.active.assert_not_called()
        ep = Mock()
        ep.name = "local"
        self.active.return_value = [ep]
        self.assertIsNone(projects.project_environment(["algo=local:ppo"]))
        ep.load.assert_not_called()

    def test_explicit_checkout_for_checkpoint(self):
        env = self.checkout("my-checkout", "local", "local")
        for selector in ("my-checkout", str(env.parent)):
            with patch.object(projects.os, "execve") as launch:
                main(["play", "--project", selector, "checkpoint=relative.pt"])
                self.assertEqual(
                    launch.call_args.args[1][1:], ["play", "checkpoint=relative.pt"]
                )

    def test_mixed_presets_need_one_environment(self):
        self.checkout("tasks", "tasks", "tasks")
        self.checkout("algos", "algos", "algos")
        args = ["task=tasks:Walk", "algo=algos:ppo"]
        with self.assertRaisesRegex(ValueError, "No single environment"):
            projects.project_environment(args)
        env = self.checkout("combined", "tasks", "tasks", "algos")
        self.assertEqual(projects.project_environment(args), env)
        with self.assertRaisesRegex(ValueError, "Multiple environments"):
            projects.project_environment(args[:1])
        self.assertEqual(projects.project_environment(args[:1], "combined"), env)

    def test_missing_checkout_or_installation(self):
        self.checkout("missing", "missing")
        with self.assertRaisesRegex(ValueError, "No NewRL environment"):
            projects.project_environment(["task=missing:Walk"])
        with self.assertRaisesRegex(ValueError, "No local project"):
            projects.project_environment(["algo=unknown:ppo"])
