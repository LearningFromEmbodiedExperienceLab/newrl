"""Check the doors, map the sampled route and package the runtime files."""

import sys, json, base64, zipfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

root = Path(sys.argv[1])
nav = np.load(root / "navigation.npz")
xyz = nav["xyz"]
g = csr_matrix((nav["costs"], nav["indices"], nav["indptr"]), shape=(len(xyz),) * 2)
assert connected_components(g)[0] == 1
tree = cKDTree(xyz[:, :2])
doors = [(x, y, 0, 1) for x in range(5, 60, 10) for y in (12.5, 17.5)] + [
    (x, y, 1, 0) for x in range(10, 60, 10) for y in (6.25, 23.75)
]
for x, y, u, v in doors:
    dist, idx = tree.query([[x + t * u, y + t * v] for t in np.arange(-0.8, 0.81, 0.1)])
    assert max(dist) < 0.16 and all(i == j or g[i, j] > 0 for i, j in zip(idx, idx[1:])), (x, y)
path = np.load(root / "path.npz")
names = json.loads((root / "rooms.json").read_text())
im = Image.new("RGB", (1500, 750), "#162634")
draw = ImageDraw.Draw(im)
font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)


def pt(p):
    return round(25 * p[0]), round(750 - 25 * p[1])


for p in xyz:
    x, y = pt(p)
    draw.rectangle((x - 2, y - 2, x + 2, y + 2), fill="#397773")
for box in np.load(root / "geometry.npz")["vertices"].reshape(-1, 8, 3):
    if box[:, 2].min() >= 1.4 or box[:, 2].max() <= 0:
        continue
    draw.polygon([pt(box[i]) for i in (0, 1, 3, 2)], fill="#c5b69b")
draw.line([pt(p) for p in xyz[path["path"]]], fill="#ffd245", width=7)
for i, name in enumerate(names):
    draw.text(
        pt((5 + 10 * (i % 6), 10.7 if i < 6 else 19.3)),
        name,
        font=font,
        anchor="mm",
        fill="white",
        stroke_width=3,
        stroke_fill="#162634",
    )
im.save(root / "plan.png")


def data(file):
    return (
        "data:image/"
        + file.suffix[1:].replace("jpg", "jpeg")
        + ";base64,"
        + base64.b64encode(file.read_bytes()).decode()
    )


html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Aster Hall</title>
<style>body{background:#10242b;color:#f6e6c9;font:17px/1.5 system-ui;margin:4% auto;width:92%;max-width:1280px}
h1,h2{font:normal 42px Georgia}img{display:block;width:100%;margin:.5em auto}summary{cursor:pointer;padding:10px 0;border-top:1px solid #407075}p{max-width:80ch}</style>
<h1>Aster Hall</h1><p>60 × 30 metres · Twelve rooms · Central gallery</p>
<p>Teal cells mark connected floor samples. The yellow line traces the robot-height camera flight. Tan shapes show simplified obstacle footprints.</p>"""
html += f'<img src="{data(root / "plan.png")}"><h2>Cycles room tour</h2>'
for i, name in enumerate(["Central gallery", *names]):
    html += f'<details {"open" if not i else ""}><summary>{name}</summary><img src="{data(root / f"view{i}.jpg")}"></details>'
html += "<h2>Robot camera</h2><p>The baked OptiX camera uses rough materials and two RGB samples per pixel. These comparisons use the same poses in Cycles.</p>"
for f in ["optix/comparison.png", "spot.png", "spot-graph.png"]:
    if (root / f).exists():
        html += f'<img src="{data(root / f)}">'
(root / "tour.html").write_text(html)
with zipfile.ZipFile(root / "Aster-runtime.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
    for name in [
        "collision.ply",
        "navigation.npz",
        "path.npz",
        "optix/surface.npz",
        "optix/result.json",
        "rooms.json",
        "plan.png",
    ]:
        z.write(root / name, "mansion/" + name)
    z.write(Path(__file__).with_name("README.md"), "mansion/README.md")
with zipfile.ZipFile(root / "Aster-runtime.zip") as z:
    assert z.testzip() is None
print("22 connected crossings", len(xyz), float(path["length"]))
