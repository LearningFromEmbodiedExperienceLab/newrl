# Static Blender interiors for SpatialRT

The cooker takes a static Blender scene in Z-up coordinates, a walking region in metres and a fresh
output directory. It runs offline. Only the optional terrain check imports NewRL.
Use Blender 5.2.5 LTS with Cycles OptiX, one visible NVIDIA GPU, FFmpeg with libx264,
DejaVu Sans and a Python environment with NumPy, SciPy, Pillow, OpenEXR (tested with 3.5.5),
trimesh, Warp, CUDA PyTorch and SpatialRT (tested at 75a88d5). The existing NewRL virtual environment
has these dependencies. For a new installation add the SpatialRT extra and install OpenEXR,
trimesh and Pillow. Blender uses its own Python.

## Reproduce the five runs

Download [Classroom](https://download.blender.org/demo/test/classroom.zip),
[Flat](https://download.blender.org/demo/cycles/flat-archiviz.blend) and
[Loft](https://download.blender.org/demo/cycles/loft.blend) from Blender's demo collection.
Save the two Blender files as `flat.blend` and `loft.blend` under `.cache/interiors/`.
Extract Classroom with its linked assets intact. The commands below use the existing downloads and
write to a fresh location. Run from the repository root. Set CUDA_VISIBLE_DEVICES to a free device.

```sh
export CUDA_VISIBLE_DEVICES=0
out=benchmark-results/interiors-repeat
blender -b -noaudio -Y --python-exit-code 1 -P tools/interiors/fixtures.py -- .cache/interiors
.venv/bin/python tools/interiors/cook.py .cache/interiors/classroom/classroom.blend "$out/classroom" \
    --newrl --bounds -2.4 -4.7 -0.10 3.6 3.4 0.18 --radius 0.22
.venv/bin/python tools/interiors/cook.py .cache/interiors/flat.blend "$out/flat" \
    --newrl --bounds 0.15 -0.75 -0.02 6.85 9.75 3.15
.venv/bin/python tools/interiors/cook.py .cache/interiors/loft.blend "$out/loft" \
    --newrl --bounds -3 -2.85 -0.08 3.45 15.8 0.16
.venv/bin/python tools/interiors/cook.py .cache/interiors/courtyard.blend "$out/courtyard" \
    --newrl --bounds -3.85 -4.85 -0.09 3.85 4.85 0.1
.venv/bin/python tools/interiors/cook.py .cache/interiors/servers.blend "$out/servers" \
    --newrl --bounds -4 -5.2 -0.09 4 5.2 0.1
.venv/bin/python tools/interiors/report.py "$out"
```

Classroom tests clutter, and Flat includes a staircase between floors. Loft covers the long
ground-floor route under mixed daylight. Blender reports missing external libraries and three
missing images in the standalone Loft download. The references and probes both use that same
scene as loaded. The two deterministic scenes from `fixtures.py` isolate different challenges.
Courtyard has hard shadows, thin posts and leaves. Servers combines repeating aisles with bright
emissive strips and glossy floors, where reflections vary with viewpoint.

The overview and `summary.json` report the fraction of all Cycles pixels closer than 1 m where
SpatialRT returns more than 1.5 m, including predictions beyond the 8 m cutoff. Each run samples
one route per scene, so these rates describe the sampled views. They are not collision probabilities.

For a new scene, pass world-space bounds as xmin ymin zmin xmax ymax zmax. These restrict the
walking graph only. Without bounds the entire mesh is searched and an outdoor surface or roof
can become the largest component. Check authored units, render visibility, linked textures and
the active view layer. The extractor uses evaluated viewport instances. Render-only subdivision,
displacement, transparency and hidden collections can make collision and appearance differ.

## Outputs and checks

- `collision.ply` keeps evaluated geometry in metres with degenerate and duplicate faces removed.
  The cooker does not decimate it. Load with `MeshTerrainConfig(source=path)`. The terrain check
  finalizes a Newton model and checks support below every graph node to 1 mm.
- `navigation.npz` contains node positions `xyz`, CSR arrays `costs`, `indices`, `indptr`, approximate
  clearance, probe node indices `sites` and camera centres `probes`. Rebuild with
  `scipy.sparse.csr_matrix((costs, indices, indptr), shape=(len(xyz),)*2)`.
  The graph samples the highest surface in each 0.5 m bin on a 10 cm grid, tests a 35° slope limit
  and approximates a 90 cm body using five spheres. Eight-neighbour links allow 20 cm steps.
  Only the largest connected component survives. The default radius is 30 cm. Classroom uses
  22 cm for the narrow aisles. The check does not certify continuous robot clearance or gait feasibility.
- `path.npz` contains the node route and 96 camera positions and yaws in radians. The route follows
  a long shortest path. Probes are 72 cm above the floor with at most 75 cm graph distance to a
  site. Reference cameras vary in height and sample between path endpoints.
- `capsule.npz` loads with SpatialRT's SplitSpaceCameraCfg. Six 128² Cycles faces per site store
  radial distances from world positions in cm. Reference Z is forward depth. Both images use the same
  exposure, Reinhard curve and sRGB encoding. The 16-sample OptiX renders include denoising.
- `flight.mp4`, `comparison.png`, `frames.npz` and `metrics.json` compare 160×120, 90° horizontal
  views. Metrics use normalized RGB and mutually valid depth within 8 m. Each throughput result
  times seven groups of 24 calls after warmup, synchronized per group. Larger batches repeat path
  poses. Bake timing excludes loading Blender and the .blend file. View `index.html` offline.
- To repeat just the benchmark and comparisons, keep `cycles/`, `render.json`, `navigation.npz`
  and `path.npz` and run `validate.py` with one or more scene output directories.

## Visibility experiment

The default bake makes editable opaque Principled materials rough and nonmetallic in memory.
It preserves transmitted light, linked materials and the original Blender files. For original
shading, pass `--original-materials` to `bake.py` after the output path. This setting affects
both probes and reference images. A scene containing nested node groups can retain glossy surfaces.

To reproduce the experiment from the original geometry and navigation bundles, use this Bash
loop from the repo root with one free GPU selected. Use a fresh experiment directory so older
measurements cannot enter a new report. The original geometry must be in the sibling
`interiors` directory. The following runs serially. Independent scenes may use separate GPUs.

```bash
set -e
out=benchmark-results/visibility-repeat
for variant in rough dense high; do
  for scene in classroom courtyard servers flat loft; do
    if [[ $variant != rough && ( $scene == loft || $scene == flat ) ]]; then continue; fi
    src=$scene
    if [[ $scene == classroom ]]; then src=classroom/classroom; fi
    work=$out/$variant/$scene
    mkdir -p "$work"
    cp benchmark-results/interiors/"$scene"/{path,navigation}.npz "$work/"
    size=128
    if [[ $variant == dense ]]; then .venv/bin/python tools/interiors/densify.py "$work"; fi
    if [[ $variant == high ]]; then size=256; fi
    blender -b -noaudio -Y ".cache/interiors/$src.blend" -t 8 --python-exit-code 1 \
        -P tools/interiors/bake.py -- "$work" --face-size "$size"
    .venv/bin/python tools/interiors/validate.py "$work"
    .venv/bin/python tools/interiors/visibility.py "$work"
  done
done
.venv/bin/python tools/interiors/visibility_report.py "$out"
```

For a quick run on a prepared scene use
`tools/interiors/visibility.py benchmark-results/visibility/rough/classroom --methods stock tile4`.
The experiments use level cameras, yaw only and a 90° horizontal field of view. They are independent
of NewRL's robot cameras. They benchmark the following methods with a 1,024-image batch.

- `stock` runs SpatialRT unchanged.
- `multistart` tries four extra distances on three nearby probes and requires a second probe to confirm a nearer hit.
- `depth` replaces depth with a Warp mesh ray per pixel while keeping SpatialRT RGB.
- `hybrid` casts a Warp ray per pixel and blends colors from four nearby probes using depth residuals.
- `tile4` and `tile2` intersect the mesh once per square patch, extrapolate the hit plane to each pixel
  and replace a background prediction only if a probe supports a surface at least 8 cm closer.
  `guard4` requires two probes. These methods can introduce false surfaces at silhouettes.

Each method folder contains frames, the comparison video and result.json. The summary reports
per-scene means, weighted equally. Mesh hits use the evaluated static geometry, including glass.
The comparison measures disagreement with rendered depth, which may differ from physical contact.

## OptiX surface textures

Run these commands from the project root after cooking one or more scenes.
The surface step consumes an existing Cycles capsule, geometry, reference
frames and trajectory. It requires no live Blender process or SpatialRT runtime.

```sh
scripts/optix.sh tools/interiors/surface.py "$out/classroom"
scripts/optix.sh tools/interiors/compare_optix.py "$out/classroom"
```

If the geometry lives separately, pass `--geometry path/to/geometry.npz`
to `surface.py`. For a complete cook with the offline dependencies and
SpatialRT installed, run `scripts/optix.sh tools/interiors/cook.py` with
the same scene arguments as above and add `--optix`.

Each triangle gets a square texture tile indexed by its barycentric coordinates.
The offline projection blends samples from Cycles cubemaps using distance and
radial depth agreement. The packed `optix/surface.npz` includes the exact
triangle order, tile offsets and sizes, and RGB bytes. The camera only needs
this bundle for rendering. Bake again after geometry, lighting or material
changes. Occluded surfaces can pick up incorrect colors. Reflections stay fixed
and glass blocks rays. The bake approximates appearance from probes and does
not require artist UVs.

The flight writes a comparison video, reference frames and metrics under
`optix/`. The matched benchmark alternates both shaders on the same acceleration
structure and checks depth equality on a warmup batch. Both trace 1,024
160×120 views drawn repeatedly from 96 poses, writing uint8 RGB and FP16
forward depth. Rates below are images per second on runner-01, using median
time over seven groups of 24 launches. Timings exclude bake, upload, probe
selection, physics and readback. Depth MAE compares mutually valid pixels
within 8 m against Cycles on the rough-material flights.

| Scene | Four probes online | Baked surface | Depth MAE (cm) |
|---|---:|---:|---:|
| Classroom | 522,535 | 1,168,292 | 0.31 |
| Courtyard | 522,134 | 1,141,057 | 0.04 |
| Flat | 529,233 | 1,209,095 | 0.14 |
| Loft | 538,291 | 1,251,872 | 11.82 |
| Server hall | 528,847 | 1,233,155 | 0.03 |

## Static RoboHome homes

Use RoboHome's final Blender scene with all linked assets available. Set the doors,
lights and ceiling visibility in Blender before cooking. The saved pose stays fixed.
The importer merges evaluated visible meshes in world coordinates and omits
`99_Collision_Proxies`, door swing keepouts and `delivery_visual_only` objects.
Collision uses the same triangles with duplicate faces removed. Hidden colliders
and transparent windows need review when they differ from visible geometry.

From the NewRL root, with Blender and FFmpeg on PATH, run

```sh
uv sync --extra interiors --extra optix --inexact
scripts/optix.sh tools/interiors/cook.py home.blend benchmark-results/my-home \
  --robohome --bounds 0 0 -0.1 11 11 0.15 --frames 96
```

Adjust the bounds in metres for the actual floor. This validates Newton terrain
support and runs a held-out camera flight. Use a fresh output directory. The
runtime files are `collision.ply`, `navigation.npz` and `optix/surface.npz`.
Use `optix/flight.mp4` to compare Cycles, OptiX and depth errors.

The 128-sample Cycles bake uses a second UV layer, a single 2048² linear
radiance atlas and no probes. Increase `--atlas-size` for dense homes. The
packer resamples this atlas into the OptiX camera's triangle tiles. The
reference pass reopens the source and renders the original objects with the
same roughening policy. Check appearance for materials that depend on local
object coordinates, since merging changes them. Glass and glossy surfaces
cannot reproduce view-dependent effects.

### Reproduce the local examples

The external furniture pool is unnecessary for these two examples.
RoboHome generates the empty homes. The demo script adds fixed procedural
furniture, reveals ceilings and sets up interior lighting. Use a fresh case
inside RoboHome's engine for each shell.

```bash
export RHG_BLENDER="$(command -v blender)"
rh=../references/RoboHome
out=benchmark-results/homes-repeat
mkdir -p "$out"
for name in studio corridor; do
  description="A home with 1 bedroom, a kitchen and a living room"
  if [[ $name == corridor ]]; then
    description="A home with 2 bedrooms, a kitchen, a living room, and a balcony"
  fi
  case_dir="$rh/src/engine/runs/$name"
  .venv/bin/python "$rh/scene_workflow.py" build-shell --case "$(realpath -m "$case_dir")" \
    --description "$description" --blender "$RHG_BLENDER" --execute
  blender -b -noaudio "$case_dir"/layout/*/*.blend --python-exit-code 1 \
    -P tools/interiors/robohome_demo.py -- "$out/$name.blend"
  scripts/optix.sh tools/interiors/cook.py "$out/$name.blend" "$out/$name" \
    --robohome --bounds 0 0 -0.1 11 11 0.15 --frames 96
done
```

The furniture positions assume the bundled demo_1br and demo_2br_corridor plans.
Check the selected plan in native_shell_preparation.json when changing RoboHome versions.
