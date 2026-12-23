# Aster Hall

An original stately home for NewRL. Two rows of six rooms connect to a central gallery. All dimensions are in metres, Z up. The prototype has one static daylight bake. Openings are fixed. The windows are luminous panels. The collision mesh uses solid furniture envelopes and omits trim, books and shallow rugs. The navigation grid uses a 0.45 m radius, 1.2 m height and 0.2 m spacing. Check swept body clearance before using a route for a particular robot.

Extract Aster-runtime.zip into benchmark-results. Run from the NewRL root with the Spot asset available.

```sh
npm --prefix viewer run build
newrl play 'task=SpotLocoIndoor(directory=benchmark-results/mansion)' viewer=browser num_envs=1 viewer.paused=true
scripts/optix.sh -m newrl.cli play 'task=SpotLocoIndoor(directory=benchmark-results/mansion,cameras=(rgb,depth))' viewer=browser num_envs=1 viewer.camera_preview=true
```

The preset uses velocity tracking. The recorded flight follows graph samples independently of the robot. The optional Spot screenshots are included in the HTML tour if present.

## Rebuild

Use Blender 5.2.5, a visible OptiX GPU, FFmpeg and NewRL's interiors and optix extras. The included fetch script downloads the source models. A packed Aster.blend and geometry.npz let you skip the first two commands after setting root.

```sh
set -e
root=benchmark-results/mansion
python3 tools/mansion/fetch.py
blender -b --factory-startup --disable-autoexec -t 12 --python-exit-code 1 -P tools/mansion/build.py -- "$root"
.venv/bin/python tools/interiors/prepare.py "$root" --no-probes --bounds 0 0 -.08 60 30 .08 --cell .2 --radius .45 --height 1.2 --frames 160
.venv/bin/python tools/interiors/terrain_check.py "$root"
blender -b "$root/Aster.blend" -t 12 --python-exit-code 1 -P tools/mansion/bake.py -- "$root"
blender -b "$root/Aster.blend" -t 12 --python-exit-code 1 -P tools/interiors/bake.py -- "$root" --direct reference
scripts/optix.sh tools/mansion/pack.py "$root"
blender -b "$root/Aster.blend" -t 12 --python-exit-code 1 -P tools/mansion/gallery.py -- "$root"
.venv/bin/python tools/mansion/package.py "$root"
```

Source props and herringbone_parquet are from [Poly Haven](https://polyhaven.com/). Models used are dining_chair_02, round_wooden_table_01, brass_vase_01, marble_bust_01, lantern_chandelier_01 and sofa_02. Marble comes from [ambientCG Marble006](https://ambientcg.com/view?id=Marble006).
