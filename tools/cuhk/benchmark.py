"""Pack the Cycles charts, replay a campus walk and benchmark NewRL's camera."""

import sys
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import warp as wp
import torch
from sky import panels

from newrl.sensors.optix_camera import StaticRenderer, OptixCameraConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "interiors"))
from validate import read, encode, compare

root = Path(sys.argv[1])
site = root.parent
model = np.load(site / "model.npz")
atlas = np.load(root / "radiance.npy", mmap_mode="r")
tri, xy, n = model["tri"], model["xy"], model["sizes"]
end = np.cumsum(n * n)
tiles = np.column_stack([end - n * n, n]).astype("i")
texels = np.empty((end[-1], 3), "uint8")
# Each lower-left half-tile is a chart. Reflect the unused half over its hypotenuse.
for size in np.unique(n):
    ids = np.flatnonzero(n == size)
    u, v = np.meshgrid(np.arange(size), np.arange(size))
    u, v = np.minimum(u, size - 1 - v).ravel(), np.minimum(v, size - 1 - u).ravel()
    for chunk in np.array_split(ids, 1 + len(ids) * size**2 // 300000):
        x, y = xy[chunk].T
        rgb = atlas[y[:, None] + v, x[:, None] + u]
        texels[tiles[chunk, 0, None] + np.arange(size**2)] = encode(rgb)
dusk = root.name == "dusk"
for file, panel in panels(site, dusk):
    x = np.asarray(Image.open(file).convert("RGB"), dtype="f") / 255
    linear = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    sky = encode(linear * (1 if dusk else 2))
    size = len(sky)
    tri = np.concatenate([tri, panel])
    tiles = np.vstack([tiles, np.array([[len(texels), size], [len(texels) + size**2, size]], dtype="i")])
    texels = np.vstack([texels, sky[::-1].reshape(-1, 3), sky[:, ::-1].reshape(-1, 3)])
out = root / "optix"
out.mkdir(exist_ok=True)
np.savez(
    out / "surface.npz",
    vertices=tri.reshape(-1, 3),
    faces=np.arange(tri.size // 3, dtype="i").reshape(-1, 3),
    tiles=tiles,
    texels=texels,
)
path = np.load(site / "path.npz")
yaw = path["yaw"] / 2
zero = np.zeros_like(yaw)
wp.set_device("cuda:0")
poses = wp.array(np.column_stack([path["xyz"], zero, zero, np.sin(yaw), np.cos(yaw)]), dtype=wp.transform)
refs = [read(root, "ref-" + str(i), dict(scale=1, exposure=0)) for i in range(len(yaw))]
for w, h, batch in [(160, 120, 1024), (640, 480, 6)]:
    cfg = OptixCameraConfig(
        surface=str(out / "surface.npz"),
        width=w,
        height=h,
        fov_y=2 * np.arctan(0.75),
        pos=(0.0, 0.0, 0.0),
        outputs=("rgb", "depth"),
    )
    free = torch.cuda.mem_get_info()[0]
    renderer = StaticRenderer(cfg, "cuda:0")
    bodies = wp.array(np.arange(batch + 24) % 96 + (6 if w == 160 else 0), dtype=int)
    rgb = wp.empty((batch, h, w), dtype=wp.vec3ub)
    depth = wp.empty((batch, h, w), dtype=wp.float16)

    def launch(i, renderer=renderer, rgb=rgb, depth=depth):
        renderer.render(poses, bodies[i : i + batch], None, rgb, depth)

    launch(0)
    if w == 640:
        font = ImageFont.truetype("DejaVuSans.ttf", 21)
        for j, pic in enumerate(rgb.numpy()):
            canvas = Image.new("RGB", (3 * w, h + 44), "#14222c")
            draw = ImageDraw.Draw(canvas)
            for i, (title, img) in enumerate(
                zip(
                    ["CUHK Roam   /   WebGL daylight", "Blender   /   Cycles", "NewRL   /   OptiX"],
                    [Image.open(site / f"view{j}.png"), Image.fromarray(refs[j][0]), Image.fromarray(pic)],
                )
            ):
                draw.text((i * w + 14, 9), title, font=font)
                canvas.paste(img, (w * i, 44))
            canvas.save(out / f"compare{j}.jpg", quality=95)
        continue
    frames = rgb[:96].numpy().astype("f") / 255
    d = depth[:96].numpy().astype("f")
    for i in range(4):
        launch(i)
    wp.synchronize()
    memory = (free - torch.cuda.mem_get_info()[0]) / 2**20
    times = []
    for _ in range(7):
        start = perf_counter()
        for i in range(24):
            launch(i)
        wp.synchronize()
        times.append((perf_counter() - start) * 1000 / 24)
    reference, z = zip(*refs[6:])
    metrics = compare(out, frames, d, np.stack(reference).astype("f") / 255, np.stack(z), renderer="OptiX")
    metrics.update(
        samples_ms=times,
        fps=round(batch * 1000 / np.median(times)),
        batch=batch,
        triangles=len(tri),
        gpu_delta_mib=memory,
    )
    (out / "result.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
    print(metrics)
    del launch, renderer, rgb, depth
