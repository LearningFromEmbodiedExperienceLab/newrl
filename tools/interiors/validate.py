"""Pack a light field, compare held-out paths and time SpatialRT on CUDA."""
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter


def encode(color):
    # Fixed tone curve on both probe and reference pixels, then sRGB encoding.
    x = np.maximum(0, color)
    x = x / (1 + x)
    rgb = np.where(x < 0.0031308, 12.92*x, 1.055*x**(1/2.4) - 0.055)
    return np.rint(rgb * 255).astype(np.uint8)


def read(root, name, settings, center=None):
    import OpenEXR

    image = OpenEXR.File(str(root / "cycles" / (name + ".exr")))
    data = {key: value for part in image.parts for key, value in part.channels.items()}
    color = data["Bake.Combined"].pixels[..., :3] * 2**settings["exposure"]
    if not np.isfinite(color).all():
        raise ValueError(f"Invalid Cycles color in {name}")
    z = data["Bake.Depth.Z"].pixels * settings["scale"]
    if center is None:
        depth = z
    else:
        points = np.stack([data["Bake.Position." + axis].pixels for axis in "XYZ"], -1)
        depth = np.linalg.norm(points * settings["scale"] - center, axis=-1)
    return encode(color), np.where(z >= 1e8, 200, depth)


def pack(root, settings, probes):
    rgb, depth = zip(*(read(root, f"probe-{i}-{f}", settings, p)
                       for i, p in enumerate(probes) for f in range(6)))
    size = depth[0].shape[0]
    shape = (len(probes), 6, size, size)
    radii = np.stack(depth).reshape(shape)
    if not np.isfinite(radii).all() or radii.min() <= 0:
        raise ValueError("Invalid radial depth")
    np.savez_compressed(root / "capsule.npz", probes_pos_m=probes.astype(np.float32),
                        probes_rgb_u8=np.stack(rgb).reshape(*shape, 3),
                        probes_rad_cm=radii.astype(np.float32)*100)


def ssim(a, b):
    def smooth(x):
        return gaussian_filter(x, sigma=(0, 1.5, 1.5, 0), truncate=3.5)
    x, y = smooth(a), smooth(b)
    c, d = 0.01**2, 0.03**2
    return float(np.mean((2*x*y+c)*(2*(smooth(a*b)-x*y)+d) /
                         ((x*x+y*y+c)*(smooth(a*a+b*b)-x*x-y*y+d))))


def compare(root, rgb, depth, ref, z, renderer="SpatialRT"):
    valid_a, valid_b = (depth > 0) & (depth <= 8), (z > 0) & (z <= 8)
    both = valid_a & valid_b
    err = abs(depth-z)
    errors = err[both]
    residual = rgb-ref
    metrics = dict(psnr_db=float(-10*np.log10(np.mean(residual**2))), ssim=ssim(rgb, ref),
                   temporal_residual_mae=float(np.abs(np.diff(residual, axis=0)).mean()),
                   depth_valid=float(both.mean()), valid_disagreement=float((valid_a ^ valid_b).mean()),
                   depth_mae_m=float(errors.mean()), depth_median_m=float(np.median(errors)),
                   depth_p95_m=float(np.percentile(errors, 95)), within_10cm=float((errors <= .1).mean()))
    np.savez_compressed(root / "frames.npz", rgb=rgb, depth=depth, reference=ref, reference_z=z)
    # Orange for large errors, violet for one-sided misses, grey for joint misses.
    heat = np.clip(err/.5, 0, 1)
    colors = np.stack([20+235*heat, 34+68*heat, 50-25*heat], -1).astype(np.uint8)
    colors[valid_a ^ valid_b] = [176, 94, 240]
    colors[~valid_a & ~valid_b] = 100
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    def panel(i):
        canvas = Image.new("RGB", (1440, 432), "#101623")
        draw = ImageDraw.Draw(canvas)
        for k, (label, array) in enumerate([
            ("Blender Cycles", np.rint(ref[i]*255).astype(np.uint8)),
            (renderer, np.rint(rgb[i]*255).astype(np.uint8)),
            ("Depth error   /   orange ≥ 50 cm", colors[i]),
        ]):
            draw.text((480*k+10, 8), label, font=font)
            canvas.paste(Image.fromarray(array).resize((480, 360)), (480*k, 34))
        draw.text((10, 402), f"{root.name.title()}     /     Frame {i+1:02d} of {len(rgb)}", font=font)
        draw.text((970, 402), "Violet   /   validity differs at 8 m", font=font, fill="#c699ff")
        return canvas
    with subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt",
                           "rgb24", "-s", "1440x432", "-r", "12", "-i", "-", "-c:v", "libx264",
                           "-threads", "4", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           str(root / "flight.mp4")], stdin=subprocess.PIPE) as writer:
        for i in range(len(rgb)):
            writer.stdin.write(panel(i).tobytes())
    if writer.returncode:
        raise RuntimeError("Video encoding failed")
    samples = [np.argmin(np.mean(residual**2, (1, 2, 3))), len(rgb)//2,
               np.argmax(np.mean(residual**2, (1, 2, 3)))]
    Image.fromarray(np.vstack([np.asarray(panel(i)) for i in samples])).save(root / "comparison.png")
    return metrics


@torch.inference_mode()
def validate(root):
    from spatialrt import SplitSpaceCameraCfg, SplitSpaceSensor

    settings = json.loads((root / "render.json").read_text())
    nav = np.load(root / "navigation.npz")
    path = np.load(root / "path.npz")
    probes = nav["probes"]
    pack(root, settings, probes)
    xyz, yaw = path["xyz"], path["yaw"]
    separation = np.linalg.norm(xyz[:, None] - probes, axis=-1).min(1)
    if separation.min() < 1e-5:
        raise ValueError("Path overlaps probe sites")
    ref, z = zip(*(read(root, f"ref-{i}", settings) for i in range(len(yaw))))
    h, w = z[0].shape
    config = SplitSpaceCameraCfg(capsule_path=root / "capsule.npz", width=w, height=h,
                                 offset_pos=(0., 0., 0.), fov_deg=settings["horizontal_fov"])
    device = torch.device("cuda:0")
    positions = torch.tensor(xyz, dtype=torch.float32, device=device)
    zero = np.zeros_like(yaw)
    rotations = torch.tensor(np.stack([np.cos(yaw/2), zero, zero, np.sin(yaw/2)], 1),
                             dtype=torch.float32, device=device)
    batches = []
    for n in (1, 32, 256, 1024):
        torch.cuda.reset_peak_memory_stats()
        sensor = SplitSpaceSensor(config, n, device=device)
        render = sensor.render_from_isaac_states
        if n == 256:
            frames = render(positions, rotations).float().cpu().numpy()
        ix = torch.arange(n + 32, device=device) % len(xyz)
        p, q = positions[ix], rotations[ix]
        for i in range(5):
            render(p[i:i+n], q[i:i+n])
        torch.cuda.synchronize()
        times = []
        for _ in range(7):
            start = perf_counter()
            for i in range(24):
                render(p[i:i+n], q[i:i+n])
            torch.cuda.synchronize()
            times.append((perf_counter()-start)*1000/24)
        ms = float(np.median(times))
        batches.append(dict(batch=n, ms=ms, fps=round(n*1000/ms), samples_ms=times,
                            peak_torch_mib=torch.cuda.max_memory_allocated()/2**20))
        print(root.name, n, ms, batches[-1]["fps"], flush=True)
        del render, sensor
    if not np.isfinite(frames).all():
        raise ValueError("Invalid SpatialRT output")
    metrics = compare(root, frames[..., :3], frames[..., 3], np.stack(ref).astype(np.float32)/255, np.stack(z))
    print(metrics)
    result = dict(scene=root.name, probes=len(probes), nodes=len(nav["xyz"]), frames=len(xyz),
                  route_m=float(path["length"]), nearest_m=float(separation.min()),
                  width=w, height=h, cycles=settings, metrics=metrics, performance=batches)
    (root / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    for directory in sys.argv[1:]:
        validate(Path(directory))
