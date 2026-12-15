"""Summarize matched RGB-D flights and illustrate typical correction failures."""
import base64
import json
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(sys.argv[1])
names = dict(stock="SpatialRT", multistart="Multi-start", depth="Mesh depth only",
             hybrid="Full mesh + probe color", tile2="2×2 correction", tile4="4×4 correction",
             guard4="4×4 with two confirmations")
scenes = ["classroom", "courtyard", "flat", "loft", "servers"]
subset = ["classroom", "courtyard", "servers"]
results = {}
for folder in root.glob("*-*/*/result.json"):
    item = json.loads(folder.read_text())
    assert len(item["samples_ms"]) == 7 and item["batch"] == 1024
    results.setdefault(folder.parent.parent.name, {})[folder.parent.name] = item


def table(rows):
    html = """<table><tr><th>Method</th><th>MAE cm</th><th>Miss %</th><th>False %</th>
    <th>PSNR dB</th><th>SSIM</th><th>Images/s</th></tr>"""
    for label, entries in rows:
        def mean(key):
            return np.mean([e[key] for e in entries])
        html += f"""<tr><td>{label}</td><td>{100*mean('depth_mae_m'):.2f}</td>
        <td>{100*mean('near_miss'):.3f}</td><td>{100*mean('false_near'):.3f}</td>
        <td>{mean('psnr_db'):.2f}</td><td>{mean('ssim'):.3f}</td><td>{mean('fps'):,.0f}</td></tr>"""
    return html + "</table>"


def render_scene(scene):
    rows = [(name, [results["rough-"+key][scene]]) for key, name in names.items()]
    frames = []
    for key in ("stock", "tile4", "hybrid"):
        with np.load(root / ("rough-"+key) / scene / "frames.npz") as data:
            z, ref = data["reference_z"], data["reference"]
            if frames:
                np.testing.assert_array_equal(z, original)
            else:
                original = z
                # Show the hardest baseline frame for missed near surfaces.
                i = ((z < 1) & (z > 0) & (data["depth"] > 1.5)).sum((1, 2)).argmax()
                frames.append(np.concatenate([ref[i], np.repeat(np.clip(z[i]/5, 0, 1)[..., None], 3, -1)]))
            d = data["depth"][i]
            diff = np.clip(np.abs(d-z[i])/.5, 0, 1)
            error = np.stack([diff, .13+.3*diff, .22-.2*diff], -1)
            error[(d>8) & (z[i]>8)] = .35
            error[(d>8) ^ (z[i]>8)] = (.69,.27,.91)
            frames.append(np.concatenate([data["rgb"][i], error]))
    buf = BytesIO()
    Image.fromarray(np.rint(np.hstack(frames)*255).astype(np.uint8)).save(buf, "PNG")
    src = base64.b64encode(buf.getvalue()).decode()
    return f"""<details><summary>{scene.title()} · frame {i+1}</summary>
    <div><b>Cycles</b><b>SpatialRT</b><b>4×4 correction</b><b>Full mesh</b></div>
    <img src="data:image/png;base64,{src}" alt="RGB above depth or absolute error">
    {table(rows)}</details>"""


html = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>RGB-D visibility trials</title><style>
body{margin:4% auto;padding:0 20px;max-width:1020px;background:#101a24;color:#e9f2f8;font:16px/1.5 system-ui}
h1,h2{line-height:1.18}small,b,summary{color:#73e5cb}p{max-width:825px;color:#c8d5df}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:clamp(11px,1.5vw,15px)}
td,th{border-bottom:1px solid #374551;padding:8px 3px;text-align:right}td:first-child,th:first-child{text-align:left}
div{display:grid;grid-template-columns:repeat(4,1fr)}summary{cursor:pointer;padding:12px 0}
details{border-top:1px solid #374551}img{width:100%}tr:hover{background:#213443}</style>
<small>NEWRL &nbsp; / &nbsp; STATIC RGB-D &nbsp; / &nbsp; 480 HELD-OUT VIEWS</small>
<h1>Visibility corrections with rough materials</h1>
<p>One ray per 4×4 block offers a useful middle ground. The full mesh gives the most accurate depth
in opaque scenes. The Loft glass partition is an exception. Geometry hits and Cycles disagree there.</p>
<h2>Five-scene means</h2>
<p>Miss measures a prediction beyond 1.5 m for a reference closer than 1 m.
False measures a prediction under 1 m for a reference beyond 1.5 m. Depth MAE uses pixels valid
within 8 m in both images. Each scene has equal weight.</p>"""
html += table([(label, [results["rough-"+method][s] for s in scenes]) for method, label in names.items()])
html += """<h2>Inspect the hardest frames</h2><p>Open a scene to see the frame with the most baseline misses.
The bottom row shows reference depth in grey and prediction errors in orange, saturated at 50 cm.
Violet marks disagreement at 8 m.</p>"""
html += "".join(render_scene(scene) for scene in scenes)
html += """<h2>Probe sweep</h2><p>Only Classroom, Courtyard and Servers. Dense reduces maximum graph distance
from 75 to 40 cm. Larger faces increase resolution from 128² to 256² at the original sites.</p>"""
html += table([(label+" · "+names[k], [results[v+"-"+k][s] for s in subset])
               for k in ("stock","hybrid") for v,label in (("rough","Base"),("dense","Dense"),("high","Larger faces"))])
html += """<p>160×120 static RGB-D, 1,024 cameras, repeated 96-pose paths. Median of seven synchronized
24-call groups per scene, including pose and probe selection. No simulation or training. Material
overrides target editable opaque Principled shaders. Glass and linked assets may still reflect.</p>"""
(root / "index.html").write_text(html)
(root / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))
