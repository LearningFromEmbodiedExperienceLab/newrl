"""Cache 1K Poly Haven Blender assets plus ambientCG Marble006. Run from NewRL."""

import hashlib
import json
import subprocess
import sys
import zipfile
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path(".cache/archviz")
root.mkdir(parents=True, exist_ok=True)


def download(url, path, spec=None):
    def valid(p):
        return p.exists() and (
            not spec
            or (p.stat().st_size == spec["size"] and hashlib.md5(p.read_bytes()).hexdigest() == spec["md5"])
        )

    if valid(path):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--proto",
            "=https",
            "-A",
            "NewRL-Archviz/1.0",
            "--connect-timeout",
            "6",
            "--max-time",
            "45",
            "--retry",
            "1",
            url,
            "-o",
            str(tmp),
        ],
        check=True,
    )
    if not valid(tmp):
        raise ValueError(path)
    tmp.replace(path)
    return path


def asset(name):
    if name == "Marble006":
        archive = download(
            "https://ambientcg.com/get?file=Marble006_1K-JPG.zip",
            root / "Marble006.zip",
        )
        with zipfile.ZipFile(archive) as z:
            for file in z.namelist():
                if file.endswith(".jpg"):
                    (root / Path(file).name).write_bytes(z.read(file))
    else:
        if not re.fullmatch("[a-zA-Z0-9_-]+", name):
            raise ValueError(name)
        manifest = download("https://api.polyhaven.com/files/" + name, root / (name + ".json"))
        spec = json.loads(manifest.read_text())["blend"]["1k"]["blend"]
        for key, f in [(name + ".blend", spec), *spec.get("include", {}).items()]:
            if (
                Path(key).is_absolute()
                or ".." in Path(key).parts
                or not f["url"].startswith("https://dl.polyhaven.org/")
            ):
                raise ValueError(key)
            download(f["url"], root / name / key, f)
    print("verified", name, flush=True)


with ThreadPoolExecutor(5) as pool:
    list(
        pool.map(
            asset,
            sys.argv[1:]
            or "dining_chair_02 round_wooden_table_01 brass_vase_01 herringbone_parquet Marble006 marble_bust_01 lantern_chandelier_01 sofa_02".split(),
        )
    )
