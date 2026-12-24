"""Versioned indoor scenes. Resolve scene:NAME@VERSION only when a consumer needs data."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

from filelock import FileLock

RELEASES = "https://github.com/LearningFromEmbodiedExperienceLab/newrl-scenes/releases/download"
CATALOG = json.loads(Path(__file__).with_name("scenes.json").read_text())


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _download(source: str, part: dict, path: Path) -> None:
    name = part["archive"]
    if source.startswith(("https://", "http://")):
        offset = path.stat().st_size if path.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if 0 < offset < part["size"] else {}
        with urlopen(
            Request(f"{source.rstrip('/')}/{name}", headers=headers), timeout=30
        ) as response:
            mode = "ab" if response.status == 206 else "wb"
            with path.open(mode) as dest:
                while chunk := response.read(1024 * 1024):
                    if dest.tell() + len(chunk) > part["size"]:
                        path.unlink()
                        raise ValueError(f"Oversized archive {name}")
                    dest.write(chunk)
    else:
        archive = Path(source).expanduser() / name
        if not archive.is_file():
            raise FileNotFoundError(
                f"Missing {archive}. Set NEWRL_SCENE_SOURCE to the release directory or URL."
            )
        shutil.copyfile(archive, path)
    if path.stat().st_size < part["size"]:
        raise OSError(f"Incomplete download of {name}. Retry to resume.")
    if path.stat().st_size != part["size"] or _digest(path) != part["sha256"]:
        path.unlink()
        raise ValueError(f"Checksum mismatch for {name}")


def fetch(scene: str, *, visual: bool = False, validation: bool = False) -> Path:
    if scene not in CATALOG:
        raise ValueError(f"Unknown scene {scene!r}. Run newrl scene list.")
    cache = Path(os.getenv("NEWRL_SCENE_CACHE", "~/.cache/newrl/scenes")).expanduser()
    root = cache / scene
    root.mkdir(parents=True, exist_ok=True)
    source = os.getenv("NEWRL_SCENE_SOURCE", f"{RELEASES}/v{scene.split('@')[1]}")
    with FileLock(root / ".lock"):
        for component, enabled in (
            ("core", True),
            ("visual", visual),
            ("validation", validation),
        ):
            if not enabled:
                continue
            part = CATALOG[scene][component]
            files = part["files"]
            if all(
                (root / key).is_file() and _digest(root / key) == sha
                for key, sha in files.items()
            ):
                continue
            archive = root / (part["archive"] + ".part")
            _download(source, part, archive)
            with TemporaryDirectory(dir=root) as tmp, ZipFile(archive) as bundle:
                for key, sha in files.items():
                    staged = Path(bundle.extract(key, tmp))
                    if _digest(staged) != sha:
                        raise ValueError(f"Checksum mismatch for {key}")
                for key in files:
                    (root / key).parent.mkdir(parents=True, exist_ok=True)
                    (Path(tmp) / key).replace(root / key)
            archive.unlink()
    return root


def scene_directory(directory: str) -> Path:
    return fetch(directory[6:]) if directory.startswith("scene:") else Path(directory)


def surface_path(surface: str | Path) -> Path:
    value = str(surface)
    if value.startswith("scene:"):
        return (
            fetch(value[6:].removesuffix("/optix/surface.npz"), visual=True)
            / "optix/surface.npz"
        )
    return Path(surface)
