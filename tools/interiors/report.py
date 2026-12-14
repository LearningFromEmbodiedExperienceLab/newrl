"""Build an offline report with a synchronized frame scrubber for each scene."""
import base64
import json
import sys
from html import escape
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

STYLE = """
body{max-width:1060px;margin:auto;padding:4vw;background:#101823;color:#f4f6ff;font:16px/1.55 system-ui}
h1{font-size:clamp(28px,4vw,50px);line-height:1.1;margin:12px 0}
h2{font-size:28px;margin-bottom:6px}small,output{color:#79ddcf;font-weight:600}
section{margin:40px 0;padding-top:12px;border-top:1px solid #495568}
p{max-width:850px;color:#c6d0df}img{width:100%;display:block}
input{width:100%;accent-color:#79ddcf}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:7px;text-align:right;border-bottom:1px solid #364455}td:first-child,th:first-child{text-align:left}
figure{margin:0}figcaption{font-size:14px;color:#c6d0df}
.row{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}
a{color:#79ddcf}nav{overflow:auto}nav table{min-width:690px}
nav img{width:96px;vertical-align:middle;margin-right:12px;display:inline-block}
"""
INTRO = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Interior camera validation</title><style>""" + STYLE + """</style>
<small>NEWRL &nbsp; / &nbsp; SPATIALRT &nbsp; / &nbsp; INTERIOR VALIDATION</small>
<h1>How closely does the flight match Cycles?</h1>
<p>Move each slider to compare the same held-out pose. The reference is a fresh pinhole render.
Orange marks a depth difference of 50 cm or more. Violet marks a disagreement on whether a surface
is visible within 8 m. Grey means both depths are out of range.</p>"""


def overview(root, scenes):
    """Use the same depth validity and near-field thresholds across all runs."""
    rows = []
    summary = []
    for index, folder in enumerate(scenes):
        m = json.loads((folder / "metrics.json").read_text())
        with np.load(folder / "frames.npz") as data:
            z, d = data["reference_z"], data["depth"]
            ref = data["reference"]
        near = (z > 0) & (z < 1)
        misses = int(np.count_nonzero(near & (d > 1.5)))
        rate = misses / int(near.sum()) if near.any() else None
        valid = (z > 0) & (z <= 8) & (d > 0) & (d <= 8)
        large = float((np.abs(z[valid] - d[valid]) > .5).mean())
        fps = next(b["fps"] for b in m["performance"] if b["batch"] == 1024)
        metrics = m["metrics"]
        summary.append(dict(scene=m["scene"], **metrics, near_pixels=int(near.sum()),
                            near_misses=misses, near_miss_rate=rate, over_50cm=large, fps_1024=fps))
        thumb = BytesIO()
        Image.fromarray(np.rint(ref[len(z)//6]*255).astype(np.uint8)).save(thumb, "PNG")
        uri = base64.b64encode(thumb.getvalue()).decode()
        near_text = f"{rate:.1%}" if rate is not None else "—"
        rows.append(f"""<tr><td><a href="#scene-{index}"><img alt="" src="data:image/png;base64,{uri}">
        {escape(m['scene'].title())}</a></td><td>{metrics['psnr_db']:.1f}</td>
        <td>{metrics['depth_mae_m']*100:.1f}</td><td>{large:.1%}</td><td>{near_text}</td><td>{fps:,}</td></tr>""")
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return """<nav><table><tr><th>Scene</th><th>PSNR (dB)</th><th>MAE (cm)</th>
    <th>Error &gt; 50 cm</th><th>Near misses</th><th>Images / s</th></tr>""" + "".join(rows) + """</table></nav>
    <p>Near misses show how often SpatialRT reports more than 1.5 m when Cycles sees a surface
    closer than 1 m. MAE and large errors use mutually valid pixels. Throughput uses batches of 1,024.</p>"""


def section(root, index):
    m = json.loads((root / "metrics.json").read_text())
    nav = np.load(root / "navigation.npz")
    path = np.load(root / "path.npz")
    graph = csr_matrix((nav["costs"], nav["indices"], nav["indptr"]), shape=(m["nodes"],)*2)
    coverage = dijkstra(graph, indices=nav["sites"], min_only=True)
    assert np.isfinite(coverage).all() and (graph != graph.T).nnz == 0
    assert np.all(graph[path["path"][:-1], path["path"][1:]].A1 > 0)
    data = np.load(root / "frames.npz")
    z, d = data["reference_z"], data["depth"]
    ok1, ok2 = (z > 0) & (z <= 8), (d > 0) & (d <= 8)
    both = ok1 & ok2
    err = np.abs(z-d)
    heat = np.clip(err/.5, 0, 1)
    colors = np.stack([20+235*heat, 34+68*heat, 50-25*heat], -1).astype(np.uint8)
    colors[ok1 ^ ok2] = [176, 94, 240]
    colors[~ok1 & ~ok2] = 100
    views = ""
    for label, a in zip(["Blender Cycles", "SpatialRT", "Depth error"], [data["reference"], data["rgb"], colors]):
        if a.dtype != np.uint8:
            a = np.rint(a*255).astype(np.uint8)
        buf = BytesIO()
        # One lossless sprite per panel. Scrolling the view avoids external resources.
        h, w = a.shape[1:3]
        sheet = np.vstack([np.hstack(row) for row in np.split(a, len(a)//8)])
        Image.fromarray(sheet).save(buf, "PNG")
        uri = base64.b64encode(buf.getvalue()).decode()
        views += f'<figure><figcaption>{label}</figcaption><div style="overflow:hidden;aspect-ratio:{w}/{h}"><img alt="{label}" style="width:800%" src="data:image/png;base64,{uri}"></div></figure>'
    quality = m["metrics"]
    ticks = [f'Frame {i+1} / {len(z)} · camera Z {pos[2]:.2f} m · depth MAE {e[mask].mean()*100:.1f} cm'
             for i, (pos, e, mask) in enumerate(zip(path["xyz"], err, both))]
    rows = ''.join(f'<tr><td>{b["batch"]:,}</td><td>{b["ms"]:.3f}</td><td>{b["fps"]:,}</td><td>{b["peak_torch_mib"]:.1f}</td></tr>'
                   for b in m["performance"])
    return f"""<section id="scene-{index}"><h2>{escape(m['scene'].title())}</h2>
    <p>{m['nodes']:,} graph nodes · {m['probes']} probes · {m['route_m']:.1f} m route · {m['cycles']['bake_s']:.1f} s bake</p>
    <div class=row>{views}</div><input aria-label="Camera frame" type=range min=0 max={len(z)-1} value={len(z)//6}>
    <output></output><script type="application/json">{json.dumps(ticks)}</script>
    <p>RGB PSNR {quality['psnr_db']:.2f} dB · SSIM {quality['ssim']:.3f} · temporal residual {quality['temporal_residual_mae']:.3f}<br>
    Depth MAE {quality['depth_mae_m']*100:.1f} cm · 95th percentile {quality['depth_p95_m']*100:.1f} cm ·
    {quality['within_10cm']:.1%} within 10 cm · {quality['valid_disagreement']:.2%} validity disagreement</p>
    <table><tr><th>Batch</th><th>ms / batch</th><th>Images / s</th><th>Peak Torch MiB</th></tr>{rows}</table></section>"""


if __name__ == "__main__":
    root = Path(sys.argv[1])
    scenes = [p for p in sorted(root.iterdir()) if (p / "metrics.json").exists()]
    sections = "".join(section(p, i) for i, p in enumerate(scenes))
    (root / "index.html").write_text(INTRO + overview(root, scenes) + sections + """
    <h2>Reading the measurements</h2>
    <p>Static RGB-D at 160 × 120 on one GPU. Each row shows the median of seven synchronized groups of
    24 calls. The 96 camera poses repeat for larger batches. Timing includes pose conversion and rendering.
    Scene upload, physics, dynamic robots and video encoding are excluded. Peak Torch memory covers PyTorch
    allocations during setup and rendering.</p>
    <p>Depth errors use pixels valid in both images. The temporal residual measures the mean absolute
    change in RGB reconstruction error between adjacent frames on a 0–1 scale. It includes effects of
    camera motion. The navigation graph approximates body clearance. No robot traversal was tested.</p>
    <script>for (const scene of document.querySelectorAll('section')) {
      const slider=scene.querySelector('input'), labels=JSON.parse(scene.querySelector('script').textContent);
      slider.oninput=()=>{
        const i=Number(slider.value);
        for(const image of scene.querySelectorAll('img'))
          image.style.transform='translate('+(-100*(i%8)/8)+'%,'+(-100*Math.floor(i/8)*8/labels.length)+'%)';
        scene.querySelector('output').textContent=labels[i];
      };
      slider.oninput();
    }</script>""")
