"""Record which source code a run used, including uncommitted changes."""

from hashlib import sha256
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.parse import unquote, urlsplit


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> bytes:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, check=True, timeout=60,
        # Reading the state must not contend for the user's index lock.
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0", **(env or {})},
    ).stdout


def _editable_sources() -> dict[str, Path]:
    """Source directories of the editable packages in this environment."""
    sources = {}
    for dist in distributions():
        record = json.loads(dist.read_text("direct_url.json") or "{}")
        if record.get("dir_info", {}).get("editable"):
            sources[dist.name] = Path(unquote(urlsplit(record["url"]).path))
    return dict(sorted(sources.items()))


def _uncommitted_patch(root: Path) -> bytes:
    """Diff tracked files and untracked Python files against HEAD."""
    untracked = [name for name in _git(
        root, "ls-files", "--others", "--exclude-standard", "-z", "--", "*.py",
    ).split(b"\0") if name]
    diff = ("diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color", "HEAD")
    if not untracked:
        return _git(root, *diff)
    # Mark new files on a copy of the index so that the real one stays untouched.
    with tempfile.TemporaryDirectory() as directory:
        index = Path(directory) / "index"
        shutil.copyfile(root / os.fsdecode(_git(root, "rev-parse", "--git-path", "index").strip()), index)
        environment = {"GIT_INDEX_FILE": str(index)}
        _git(root, "add", "--intent-to-add", "--", *map(os.fsdecode, untracked), env=environment)
        return _git(root, *diff, env=environment)


def code_versions(sources: dict[str, Path] | None = None) -> tuple[dict[str, dict], dict[str, bytes]]:
    """Return the version of each editable package and its uncommitted patch, if any.

    ``patch_sha256`` identifies the uncommitted changes, so runs with equal
    commits and hashes used the same code. A package whose state cannot be read
    records the reason instead of stopping the run.
    """
    versions, patches = {}, {}
    for name, source in (_editable_sources() if sources is None else sources).items():
        try:
            root = Path(os.fsdecode(_git(source, "rev-parse", "--show-toplevel").strip()))
            version = {"commit": _git(root, "rev-parse", "HEAD").decode().strip()}
            patch = _uncommitted_patch(root)
        except (OSError, subprocess.SubprocessError) as error:
            versions[name] = {"error": f"{type(error).__name__}: could not read git state"}
            continue
        version["dirty"] = bool(patch)
        if patch:
            version["patch_sha256"] = sha256(patch).hexdigest()[:16]
            patches[name] = patch
        versions[name] = version
    return versions, patches


def save_code_versions(directory: Path, versions: dict[str, dict], patches: dict[str, bytes]) -> None:
    """Write ``versions.json`` and one patch per package with uncommitted changes."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "versions.json").write_text(json.dumps(versions, indent=2) + "\n")
    for name, patch in patches.items():
        (directory / f"{name}.patch").write_bytes(patch)
