import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from threading import Barrier
from unittest.mock import patch
from newrl import projects
from newrl.cli import main

class UpdateTest(unittest.TestCase):
    def test_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            for name in ("foo", "bar"):
                projects.create_project(name, parent)
            barrier = Barrier(2)
            def pull(command, *, cwd, **kwargs):
                barrier.wait(timeout=5)
                return CompletedProcess(command, int(cwd.name == "bar"), "output", "error")
            with patch.object(projects.subprocess, "run", side_effect=pull):
                with self.assertRaises(SystemExit) as error:
                    main(["project", "update", "--all", "--dir", directory])
                self.assertEqual(error.exception.code, 1)
            with patch.object(projects.subprocess, "run", return_value=CompletedProcess(
                ["git", "pull"], 0, "Already up to date.", ""
            )) as execute:
                main(["project", "update", "foo", "--dir", directory])
                self.assertEqual(execute.call_args.kwargs["cwd"], parent / "foo")
            with self.assertRaises(ValueError):
                projects.update_projects("../foo", parent)

if __name__ == "__main__":
    unittest.main()
