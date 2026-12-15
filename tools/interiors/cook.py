"""Cook and validate one static Blender scene. Use a fresh output directory per bake."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blend", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--blender", default="blender")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--robohome", action="store_true", help="Merge visible geometry, bake directly and validate OptiX"
    )
    parser.add_argument("--atlas-size", type=int, default=2048)
    mode.add_argument("--optix", action="store_true", help="Bake and benchmark OptiX surface textures")
    parser.add_argument("--newrl", action="store_true", help="Also validate NewRL terrain import")
    args, options = parser.parse_known_args()
    folder = Path(__file__).resolve().parent
    root = args.output.resolve()
    if root.exists() and any(root.iterdir()):
        parser.error("Choose a new output directory to avoid mixing bakes")
    source = args.blend.resolve(strict=True)
    root.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    (root / "source.json").write_text(
        json.dumps(dict(blend=source.name, sha256=digest, navigation_options=options), indent=2)
    )

    def blender(script, *extra):
        subprocess.run(
            [
                args.blender,
                "-b",
                "-noaudio",
                "-Y",
                source,
                "-t",
                "8",
                "--python-exit-code",
                "1",
                "-P",
                folder / script,
                "--",
                root,
                *extra,
            ],
            check=True,
        )

    if args.robohome:
        blender("bake.py", "--direct", "bake", "--atlas-size", str(args.atlas_size))
        options.append("--no-probes")
    else:
        blender("extract.py")
    subprocess.run([sys.executable, folder / "prepare.py", root, *options], check=True)
    if args.newrl or args.robohome:
        subprocess.run([sys.executable, folder / "terrain_check.py", root], check=True)
    if args.robohome:
        blender("bake.py", "--direct", "reference")
        subprocess.run([sys.executable, folder / "surface.py", root, "--direct"], check=True)
        return
    blender("bake.py")
    subprocess.run([sys.executable, folder / "validate.py", root], check=True)
    if args.optix:
        subprocess.run([sys.executable, folder / "surface.py", root], check=True)


if __name__ == "__main__":
    main()
