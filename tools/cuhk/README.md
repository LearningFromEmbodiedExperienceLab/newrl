# CUHK static scenes

This is an unofficial local simulation derived from [CUHK Roam by sxontheway](https://github.com/sxontheway/cuhk-roam/tree/d30707d81b1b9c5a05329a9c78d4f6262b4c4866).
See the [source acknowledgements](https://github.com/sxontheway/cuhk-roam/blob/d30707d81b1b9c5a05329a9c78d4f6262b4c4866/CREDITS.md).
The source uses artistic dimensions. The route and mesh are unsuitable for real-world localization.

## Reproduce

Run from NewRL's root on Linux x86-64 with Chromium, Node 22, Blender 5.2.5, FFmpeg, DejaVu Sans and one visible OptiX GPU. The browser step runs a pinned local HTML file and captures the selected site with WebGL. Set CHROME to the executable if needed.

```sh
set -e
uv sync --extra interiors --extra optix --inexact
root=benchmark-results/cuhk2
mkdir -p .cache/cuhk "$root"
curl -fL https://raw.githubusercontent.com/sxontheway/cuhk-roam/d30707d81b1b9c5a05329a9c78d4f6262b4c4866/index.html -o .cache/cuhk/offline.html
for site in chapel mall; do
  dir="$root/$site"
  node tools/cuhk/export.mjs .cache/cuhk/offline.html "$dir" "$site"
  .venv/bin/python tools/cuhk/geometry.py "$dir"
  if [ "$site" = chapel ]; then
    bounds="16 -12 -1.18 35.6 12 .14 --cell .10"
  else
    bounds="6 -10 -.1 206 10 .12 --cell .25"
  fi
  .venv/bin/python tools/interiors/prepare.py "$dir" --no-probes --bounds $bounds --eye 1.45
  .venv/bin/python tools/interiors/terrain_check.py "$dir"
  .venv/bin/python tools/cuhk/route.py "$dir"
  for mode in day dusk; do
    blender -b -noaudio -t 10 --python-exit-code 1 -P tools/cuhk/bake.py -- "$dir/$mode"
    scripts/optix.sh tools/cuhk/benchmark.py "$dir/$mode"
    scripts/optix.sh tools/cuhk/smoke.py "$dir/$mode"
  done
done
.venv/bin/python tools/cuhk/package.py "$root"
```

## Use in NewRL

Extract either archive. Point MeshTerrainConfig.source at the site's collision.ply and OptixCameraConfig.surface at day/optix/surface.npz or dusk/optix/surface.npz. See smoke.py for level spawn coordinates and a four-world Spot example. The visual mesh and terrain share local Z-up metres. Both lighting choices use the same navigation.npz with xyz nodes and CSR arrays indptr, indices and costs. Keep spawn points inside the sampled area and check robot clearance separately.

The Mall graph covers a central 200 × 20 m strip on a continuous deck. The chapel graph covers the entrance, steps and lower approach. The centerline descends seven 0.156 m risers. The graph checks support and connectivity. The smoke test starts on level ground.

## Validation and limits

Each mode includes a scene.blend with packed source textures in the build folder. Blender bakes 64 samples per texel and renders separate 12-sample denoised references. Each path.npz begins with six aligned 640 × 480 views followed by 96 level poses at 1.45 m and 90° horizontal FOV. The browser stills always show daylight. The review page embeds all comparisons and eight-second flights.

SSIM compares RGB with Cycles over the 96 poses. Forward depth uses mutually valid pixels within 8 m. Validity disagreement is reported separately. The median of seven groups of 24 warmed launches measures camera throughput alone, using 1,024 cameras cycling through 96 poses at 160 × 120. GPU memory is the device free-memory decrease from before renderer construction through warmup including buffers and allocator reservations. Use an idle GPU. This excludes simulation and does not measure build peaks.

The two sites are independent excerpts. The four sky panels cover level cameras and may leave gaps at steep pitches. Trees use static clusters and leaf triangles. Thin foliage and railings can shimmer. Paving and rough glass approximate browser shaders. Dynamic reflections, signs, distant campus geometry and animation are omitted. Foliage, globes and some decorations have no collision. Lighting changes require selecting a different precomputed surface.

## RGB sampling

Run this after the baseline benchmark to compare fixed subpixel samples with and without offline texture cleanup.

```sh
scripts/optix.sh tools/cuhk/sampling.py benchmark-results/cuhk2/{mall,chapel}/{day,dusk}
```

Each optix directory receives filtered.npz and sampling.json. The cleanup smooths small variations within individual charts and preserves high contrast. For training use filtered.npz as the surface with rgb_samples=2. For maximum throughput use 1, the global default. Four samples improve fine edges at higher cost. Multisampling traces a separate center ray when depth is requested. The original gallery and ZIPs retain their baseline surfaces.

## Shipping handoff

**2026-12-16 · Deferred.** University Mall and Chung Chi Chapel are validated locally in daylight and dusk. No release has been published. The proposed target is a `cuhk-v1` GitHub Release in a separate `newrl-assets` repository. Keep generated assets out of NewRL.

The four filtered surfaces and their sampling results are under `benchmark-results/cuhk2/{mall,chapel}/{day,dusk}/optix/`. With `rgb_samples=2`, the filtered scenes delivered 382–390K RGB-D images/s at 1,024 cameras × 160 × 120. Depth matched the baseline across all 24 sampling runs.

**Resume with the permissions check below.** Before packaging, update `package.py` to copy each `filtered.npz` into the archive as `surface.npz`. The existing ZIPs contain the unfiltered bake. Update `smoke.py` to test the extracted bundles with two RGB samples before release.

### Proposed scene distribution

1. Confirm permission to distribute the derived scenes and include applicable credits. The pinned source credits identify map data licenses but leave the procedural artwork and scene code unclear. Keep the local build path available.
2. Publish one immutable archive per site under a versioned release in a separate asset repository. Package collision.ply, navigation.npz, path.npz, attribution, spawn anchors, and the two filtered surfaces under day/optix/surface.npz and dusk/optix/surface.npz. Exclude Blender files, raw lightmaps, videos and reference frames.
3. Track a small manifest in NewRL with each scene ID, version, schema, upstream revision, URLs, byte size and SHA-256. Pin training runs to a version and record the selected lighting and sampling count.
4. Resolve each site lazily under SCENE_MODEL_DIR or an ignored .cache/scenes directory. Allow a local mirror and explicit prefetch for clusters. Lock per version, resume interrupted transfers, verify hashes, extract only expected files into staging, then atomically install. Reuse complete bundles offline.
5. Test from a fresh checkout with an empty cache. Run the four-world smoke test for both lights, repeat offline, verify partial downloads resume and reject corrupt archives. Confirm a simulation-only install needs neither Blender nor Chromium.
