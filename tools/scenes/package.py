"""Package five cooked scene directories. Only runtime and validation files enter the release."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

SCENES = (
    "aster_hall",
    "courtyard",
    "server_hall",
    "robohome_studio",
    "robohome_corridor",
)


def package(root, output, version, robohome):
    output.mkdir(parents=True, exist_ok=False)
    catalog = {}
    for name in SCENES:
        source = root / name
        with np.load(source / "navigation.npz") as graph:
            nodes = len(graph["xyz"])
            adjacency = csr_matrix(
                (graph["costs"], graph["indices"], graph["indptr"]),
                shape=(nodes, nodes),
            )
            if nodes < 2 or connected_components(adjacency, directed=False)[0] != 1:
                raise ValueError(f"Disconnected graph in {source}")
        core = ["collision.ply", "navigation.npz"]
        if name == "aster_hall":
            core.append("rooms.json")
        parts = {
            "core": core,
            "visual": ["optix/surface.npz"],
            "validation": ["path.npz", "optix/result.json", "optix/comparison.png"],
        }
        entry = catalog[f"{name}@{version}"] = {}
        for part, files in parts.items():
            path = output / f"{name}-v{version}-{part}.zip"
            contents = {key: (source / key).read_bytes() for key in files}
            if name.startswith("robohome_"):
                for key in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
                    contents[f"RoboHome/{key}"] = (robohome / key).read_bytes()
                contents["RoboHome/changes.txt"] = (
                    b"NewRL used RoboHome b57f7b3866488c800da79873db0afb6681eed9cd demo plans, "
                    b"added fixed furniture and lighting, and exported static geometry and navigation.\n"
                )
            with ZipFile(path, "w") as archive:
                for key, data in contents.items():
                    archive.writestr(ZipInfo(key), data, compress_type=ZIP_DEFLATED)
            entry[part] = {
                "archive": path.name,
                "size": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "files": {
                    k: hashlib.sha256(v).hexdigest() for k, v in contents.items()
                },
            }
        print(name, nodes, "nodes", flush=True)
    (output / "scenes.json").write_text(json.dumps(catalog, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--robohome", type=Path, default=Path("../references/RoboHome"))
    args = parser.parse_args()
    package(args.root, args.output, args.version, args.robohome)
