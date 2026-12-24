---
name: reproduce-scenes
description: Install or rebuild NewRL procedural indoor scenes on another machine, validate Newton collision and baked visuals, and package a new version. Covers Aster Hall, Courtyard, Server Hall, RoboHome Studio and Corridor, plus built-in Office.
---

# Reproduce NewRL scenes

Run from the NewRL checkout that contains this skill. Keep generated data under ignored
`benchmark-results/` and `.cache/`. Use Z-up metres throughout. For Office use
`newrl play task=SpotLocoOffice viewer=none num_envs=2 steps=3` directly. Its terrain
is generated at runtime. The five other scenes follow the workflow below.

## Install exact releases

Follow the root README for NewRL setup. The tested sibling checkout of
`https://github.com/newton-physics/newton.git` at `../newton` was
`94242b4f8472097bfbea7cfe9e900edb0ce95637`. Use Python 3.13 and activate
`.venv`. A released ZIP directory or HTTP(S) mirror is sufficient for scene data.
If neither is available, rebuild locally below.

```bash
# Optional local mirror instead of the default GitHub release
# export NEWRL_SCENE_SOURCE="$PWD/benchmark-results/scenes-v1"
export NEWRL_SCENE_CACHE="$HOME/.cache/newrl/scenes"
newrl scene list
newrl scene fetch aster_hall@1
newrl scene fetch $(newrl scene list | grep "@1$") --visual --validation
```

The source must contain the ZIP files named in `src/newrl/scenes.json`.
Keep that catalog from the trusted checkout. Interrupted HTTP transfers resume on retry.
The installer checks SHA-256 on archives and installed files, serializes writers per
scene, and reuses verified files offline. Core includes collision and navigation.
The viewer and baked OptiX camera request visual data on demand. Validation adds a
held-out path, metrics and comparison image. Prefetch before moving offline.

```bash
.venv/bin/python tools/interiors/terrain_check.py "$NEWRL_SCENE_CACHE"/*@1
newrl play task=SpotNavigateIndoor viewer=none num_envs=2 steps=3
newrl play 'task=SpotLocoIndoor(directory=scene:courtyard@1)' viewer=browser num_envs=1
```

Spot needs its own robot assets. Build the browser viewer as described in the root
README. Only Aster Hall passes the current Spot navigation spawn and route filters.
Use SpotLocoIndoor to inspect smaller scenes. Their graphs use a 0.30 m body radius.
The clearance estimator includes distance to the floor, which limits clearance to
0.50 m on level ground here. SpotNavigateIndoor requires 0.63 m.

## Rebuild from recipes

Use Linux x86-64, Blender 5.2.5 LTS on PATH, FFmpeg with libx264, DejaVu Sans,
curl, and one available NVIDIA GPU with Cycles OptiX. Run the following from
the project root. The build script uses scripts/optix.sh for Warp CUDA 12.
See AGENTS.md for the compiler issue. Set UV_FROZEN=1 and UV_OFFLINE=1 only
after resolving and caching all dependencies on that machine.

```bash
uv sync --python 3.13 --extra interiors --extra optix --extra spatialrt --inexact
export CUDA_VISIBLE_DEVICES=0
out=benchmark-results/rebuild
bash tools/scenes/build.sh "$out" courtyard server_hall
bash tools/scenes/build.sh "$out" aster_hall
```

Choose a fresh destination for each scene. Courtyard and Server Hall use fixture
seeds 23 and 42, rough materials and 128-pixel probe faces. Aster Hall uses seed
9 and a direct radiance bake. Its fetcher uses Poly Haven and ambientCG. Check
`tools/scenes/aster.sha256` before accepting new inputs. On a slow connection
reuse the verified `.cache/archviz` tree or enable a configured proxy and retry.

For the two homes, inspect RoboHome's noncommercial license and notices. Use a
fresh checkout or set ROBOHOME_ROOT to an existing checkout at the revision below.
Keep unrelated worktrees intact. The bundled demo plans need no furniture pool.

```bash
git clone https://github.com/Roboparty/RoboHome.git ../references/RoboHome
git -C ../references/RoboHome checkout --detach b57f7b3866488c800da79873db0afb6681eed9cd
bash tools/scenes/build.sh "$out" robohome_studio robohome_corridor
```

Verify the chosen demo_1br and demo_2br_corridor plans in the generated
native_shell_preparation.json under RoboHome's src/engine/runs. The script adds
fixed furnishings before baking. See tools/interiors/README.md and
tools/mansion/README.md for individual commands.

## Verify and hand off

```bash
.venv/bin/python tools/interiors/terrain_check.py "$out"/{aster_hall,courtyard,server_hall,robohome_studio,robohome_corridor}
newrl play "task=SpotNavigateIndoor(directory=$out/aster_hall)" viewer=none num_envs=2 steps=3
```

For a subset, pass only completed directories. Expect one Newton shape and less
than 1 mm support error. Version 1 graph counts in the order above are 28653,
4196, 3639, 1536 and 3708. Compare collision and navigation hashes with the
catalog. Investigate geometry differences before training. Compare optix/result.json
and optix/comparison.png with the installed validation data using the same RGB
sample count. Report PSNR, SSIM and depth MAE. GPU bakes can differ by a texel
level. Preserve the versioned archives for exact playback.

For a new release, build all five and run the following with an unused version.

```bash
.venv/bin/python tools/scenes/package.py "$out" benchmark-results/scenes-v2 --version 2 \
  --robohome "${ROBOHOME_ROOT:-../references/RoboHome}"
```

Merge new keys from the output scenes.json into src/newrl/scenes.json without
changing published entries. Test fetch from the new folder with a fresh cache,
then disconnect the source and repeat. Keep the archives outside Git. Report
the source versions, checks performed, deviations and output directory.
