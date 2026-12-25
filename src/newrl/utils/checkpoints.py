"""Local run and checkpoint lookup for playback and controllers."""

from pathlib import Path
import re

from newrl.utils.config import ConfigError

TRAIN_OUTPUT_DIR = Path(__file__).resolve().parents[3] / "outputs_train"


def run_directory(target: str) -> Path:
    path = Path(target).expanduser()
    if path.is_dir():
        return path
    if re.fullmatch(r"[\w-]+", target):
        matches = [p for p in TRAIN_OUTPUT_DIR.glob("*/checkpoints/*")
                   if p.is_dir() and (p.name == target or p.name.endswith(f"-{target}"))]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ConfigError("Ambiguous run ID. Supply the checkpoint directory.")
    raise ConfigError(f"No checkpoint directory or local run ID found for {target!r}")


def resolve_checkpoint(spec: str) -> Path:
    """Accept a file path or run:<local-id>[:<iteration>]."""
    if not spec.startswith("run:"):
        return Path(spec).expanduser()
    match = re.fullmatch(r"run:([\w-]+)(?::([0-9]+))?", spec)
    if match is None:
        raise ConfigError("Expected run:<local-id>[:<iteration>]")
    directory = run_directory(match[1])
    step = int(match[2]) if match[2] else None
    candidates = {}
    for path in directory.glob("checkpoint_*.pt"):
        number = re.fullmatch(r"checkpoint_([0-9]+)\.pt", path.name)
        if number and path.is_file() and path.stat().st_size:
            candidates[int(number[1])] = path
    if step is None and candidates:
        step = max(candidates)
    if step not in candidates:
        raise FileNotFoundError(f"No saved checkpoint for {spec}")
    return candidates[step]
