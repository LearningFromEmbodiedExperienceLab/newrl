import json
import tempfile
import unittest
from pathlib import Path

from newrl.history import record, recent


class HistoryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "nested" / "history.jsonl"

    def test_records_quoted_commands_and_lists_latest_last(self):
        record(["train", "task=G1JumpTurn", "name=a b"], self.path)
        record(["play", "task=AS2LocoFlat"], self.path)
        entries = recent(10, self.path)
        self.assertEqual([e["command"] for e in entries],
                         ["newrl train task=G1JumpTurn 'name=a b'", "newrl play task=AS2LocoFlat"])
        self.assertEqual(set(entries[0]), {"time", "cwd", "command"})
        self.assertEqual(len(recent(1, self.path)), 1)
        self.assertEqual(recent(1, self.path)[0]["command"], "newrl play task=AS2LocoFlat")

    def test_missing_file_and_bad_lines_are_tolerated(self):
        self.assertEqual(recent(5, self.path), [])
        record(["play"], self.path)
        with self.path.open("a") as file:
            file.write("not json\n")
        self.assertEqual([e["command"] for e in recent(5, self.path)], ["newrl play"])

    def test_unwritable_location_does_not_raise(self):
        blocker = self.path.parent.parent / "blocker"
        blocker.write_text("file, not a directory")
        record(["play"], blocker / "history.jsonl")


if __name__ == "__main__":
    unittest.main()
