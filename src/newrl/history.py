"""Local log of recently run `newrl` commands, kept in the checkout's `.cache/`."""

import json
import shlex
import time
from os import getcwd
from pathlib import Path

HISTORY_FILE = Path(__file__).resolve().parents[2] / ".cache" / "history.jsonl"


def record(argv: list[str], path: Path = HISTORY_FILE) -> None:
    """Append one invocation. A write failure never stops the command itself."""
    entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "cwd": getcwd(), "command": shlex.join(["newrl", *argv])}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")
    except OSError:
        pass


def recent(limit: int, path: Path = HISTORY_FILE) -> list[dict]:
    """The last `limit` entries, oldest first. Unreadable lines are skipped."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    entries = []
    for line in lines:
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries[-limit:] if limit > 0 else []
