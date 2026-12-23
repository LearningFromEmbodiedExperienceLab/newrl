"""Check lighting invariants and package the static environments for local use."""

import base64
import json
from pathlib import Path
import sys
import zipfile
import numpy as np

root = Path(sys.argv[1])
html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>CUHK · Static camera study</title><style>
body{background:#111e26;color:#eaf2f7;font:16px/1.6 system-ui;margin:3% auto;width:94%;max-width:1600px}
h1,h2{font:500 clamp(24px,3vw,46px) Georgia;margin:.6em 0}strong{color:#90d7bd}img,video{display:block;width:100%}
summary,label{cursor:pointer;padding:10px 0}details{border-top:1px solid #43616c}
input{accent-color:#90d7bd;margin-left:1em}article{display:none}
input[value=day]:checked~.day,input[value=dusk]:checked~.dusk{display:block}
video{max-width:960px;margin:auto}</style>
<strong>NEWRL &nbsp; / &nbsp; CUHK ROAM &nbsp; · &nbsp; 02</strong>
<h1>Two walks through campus</h1>
<p>Switch the lighting at each site. The WebGL view stays in daylight. Cycles and the robot camera use the selected lighting. The flights compare 96 matched frames. Each scene has identical day and dusk depth.</p>
<p>Throughput covers 1,024 cameras at 160 × 120. Memory is the approximate GPU increase after warmup. Depth error uses pixels valid in both views within 8 m. SSIM measures RGB agreement with Cycles.</p>"""
for key, title in [("mall", "University Mall · 百萬大道"), ("chapel", "Chung Chi Chapel · 崇基禮拜堂")]:
    site = root / key
    day, dusk = [site / m / "optix" for m in ("day", "dusk")]
    for name, fields in [("surface", ["vertices", "faces", "tiles"]), ("frames", ["depth"])]:
        with np.load(day / f"{name}.npz") as a, np.load(dusk / f"{name}.npz") as b:
            for field in fields:
                np.testing.assert_array_equal(a[field], b[field])
    print(key, "matched geometry, tile layout and depth", flush=True)
    html += f"<section><h2>{title}</h2>"
    files = ["collision.ply", "navigation.npz", "path.npz"]
    for mode in ("day", "dusk"):
        html += f"<input type=radio name={key} value={mode} id={key}{mode} {'checked' if mode == 'day' else ''}><label for={key}{mode}>{mode.title()}</label>"
    for out in (day, dusk):
        mode = out.parent.name
        m = json.loads((out / "result.json").read_text())
        html += f"""<article class={mode}><p><strong>{m["fps"]:,} RGB-D images/s</strong> · {m["gpu_delta_mib"]:.0f} MiB · SSIM {m["ssim"]:.3f} · {m["depth_mae_m"] * 1000:.2f} mm mean absolute depth error · {m["valid_disagreement"]:.2%} validity mismatch</p>"""
        for i in range(6):
            data = base64.b64encode((out / f"compare{i}.jpg").read_bytes()).decode()
            html += f'<details {"open" if i == 0 else ""}><summary>View {i + 1}</summary><img alt="WebGL, Cycles, OptiX" src="data:image/jpeg;base64,{data}"></details>'
        data = base64.b64encode((out / "flight.mp4").read_bytes()).decode()
        html += f'<details><summary>Camera flight</summary><video controls muted loop preload=none src="data:video/mp4;base64,{data}"></video></details></article>'
        files.extend([f"{mode}/optix/{f}" for f in ("surface.npz", "result.json")])
    html += "</section>"
    with zipfile.ZipFile(root / f"{key}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for file in files:
            archive.write(site / file, f"{key}/{file}")
        archive.write(Path(__file__).with_name("README.md"), f"{key}/README.md")
    with zipfile.ZipFile(root / f"{key}.zip") as archive:
        assert archive.testzip() is None
(root / "review.html").write_text(
    html + "<p>Derived from sxontheway / CUHK Roam. Artistic geometry for local simulation.</p>"
)
