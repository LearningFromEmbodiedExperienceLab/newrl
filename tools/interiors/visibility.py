"""Static-scene visibility experiments on the same camera paths as validate.py."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import warp as wp
from validate import compare


@wp.func
def cubemap(delta: wp.vec3, size: int):
    # SpatialRT stores the two Y faces in left-handed order.
    x, y, z = delta[0], delta[1], delta[2]
    a, b, c = wp.abs(x), wp.abs(y), wp.abs(z)
    face = int(0)
    u, v = -y, z
    if a >= b and a >= c:
        if x < 0.0:
            face, u = 1, y
    elif b >= c:
        face, u = 2, -x
        if y > 0.0:
            face, u = 3, x
    else:
        face, v = 4, -x
        if z < 0.0:
            face, v = 5, x
    half = 0.5 * float(size)
    scale = half / wp.max(1.e-6, wp.max(a, wp.max(b, c)))
    lim = float(size-1) - 0.0001
    return face, wp.clamp(half-0.5+u*scale, 0.0, lim), wp.clamp(half-0.5-v*scale, 0.0, lim)


@wp.func
def probe_color(point: wp.vec3, origin: wp.vec3, i: int, sites: wp.array[wp.vec3],
                indices: wp.array2d[wp.int64], radius: wp.array3d[float], colors: wp.array3d[wp.vec3ub]):
    acc = wp.vec3(0.0)
    total = float(0.0)
    for k in range(indices.shape[1]):
        idx = int(indices[i, k])
        delta = point - sites[idx]
        r = wp.length(delta)
        f, x, y = cubemap(delta, radius.shape[2])
        face_index = 6*idx + f
        dx, dy = x-float(int(x)), y-float(int(y))
        proximity = 1.0 / (0.03 + wp.length_sq(origin-sites[idx]))
        for j in range(4):
            u, v = j%2, j//2
            pixel_x, pixel_y = int(x)+u, int(y)+v
            err = (radius[face_index, pixel_y, pixel_x]-r) / (0.008+0.012*r)
            w = (dx if u == 1 else 1.0-dx) * (dy if v == 1 else 1.0-dy)
            weight = proximity*w / (1.0 + err*err)
            rgb = colors[face_index, pixel_y, pixel_x]
            acc += wp.vec3(float(rgb[0]), float(rgb[1]), float(rgb[2]))*weight
            total += weight
    return acc / total


@wp.func
def residual(p: wp.vec3, site: int, radius: wp.array3d[float]):
    f, x, y = cubemap(p, radius.shape[2])
    return radius[site*6+f, int(y+0.5), int(x+0.5)] - wp.length(p)


@wp.kernel(enable_backward=False)
def coarse(mesh: wp.uint64, eye: wp.array[wp.vec3], heading: wp.array[wp.vec2],
           planes: wp.array3d[wp.vec4]):
    i, row, col = wp.tid()
    half = float(planes.shape[2])*0.5
    left = (half - float(col) - 0.5) / half
    up = (float(planes.shape[1])*0.5 - float(row) - 0.5) / half
    h = heading[i]
    ray = wp.normalize(wp.vec3(h[0]-left*h[1], h[1]+left*h[0], up))
    hit = wp.mesh_query_ray(mesh, eye[i], ray, 200.0)
    plane = wp.vec4(0.0)
    if hit.result:
        n = hit.normal
        plane = wp.vec4(n[0], n[1], n[2], wp.dot(ray, n)*hit.t)
    planes[i, row, col] = plane


@wp.kernel(enable_backward=False)
def shade(mesh: wp.uint64, eye: wp.array[wp.vec3], heading: wp.array[wp.vec2],
          sites: wp.array[wp.vec3], indices: wp.array2d[wp.int64], radius: wp.array3d[float],
          colors: wp.array3d[wp.vec3ub], original: wp.array3d[wp.vec4h],
          planes: wp.array3d[wp.vec4], mode: int, out: wp.array3d[wp.vec4h]):
    i, row, col = wp.tid()
    half = float(out.shape[2]) * 0.5
    left = (half - float(col) - 0.5) / half
    up = (float(out.shape[1]) * 0.5 - float(row) - 0.5) / half
    h = heading[i]
    ray = wp.vec3(h[0]-left*h[1], h[1]+left*h[0], up)
    origin = eye[i]
    depth = float(0.0)
    if mode >= 4:
        # Only correct suspected background leaks. Keep full resolution edges
        # where none of the probe texels confirms the extrapolated surface.
        stride = out.shape[2] // planes.shape[2]
        plane = planes[i, row//stride, col//stride]
        denom = wp.dot(ray, wp.vec3(plane[0], plane[1], plane[2]))
        base = original[i, row, col]
        out[i, row, col] = base
        if wp.abs(denom) < 0.05:
            return
        depth = plane[3] / denom
        if depth <= 0.0 or depth > float(base[3])-0.08:
            return
        support = int(0)
        for k in range(indices.shape[1]):
            idx = int(indices[i, k])
            p = origin + ray*depth - sites[idx]
            if wp.abs(residual(p, idx, radius)) < 0.012 + 0.006*wp.length(p):
                support += 1
        if support < mode - 3:
            return
    elif mode == 1:
        # Search for an earlier surface. Require support from two viewpoints
        # before replacing a SpatialRT hit, to limit phantom foreground.
        depth = float(original[i, row, col][3])
        direction = wp.normalize(ray)
        best = depth * wp.length(ray)
        for k in range(3):
            idx = int(indices[i, k])
            offset = origin - sites[idx]
            for start in range(4):
                t = 0.25 * float(1 << start)
                if t >= best - 0.1:
                    continue
                for it in range(5):
                    p = offset + direction*t
                    t = wp.max(0.05, t + residual(p, idx, radius)*wp.dot(wp.normalize(p), direction))
                if t < best - 0.1 and wp.abs(residual(offset+direction*t, idx, radius)) < 0.012:
                    for j in range(3):
                        q = int(indices[i, j])
                        if q != idx and wp.abs(residual(origin+direction*t-sites[q], q, radius)) < 0.025:
                            best = t
        if best >= depth * wp.length(ray) - 0.05:
            out[i, row, col] = original[i, row, col]
            return
        depth = best / wp.length(ray)
    else:
        hit = wp.mesh_query_ray(mesh, origin, wp.normalize(ray), 200.0)
        depth = hit.t / wp.length(ray) if hit.result else 200.0 / wp.length(ray)
        if mode == 2:
            base = original[i, row, col]
            out[i, row, col] = wp.vec4h(base[0], base[1], base[2], wp.float16(depth))
            return
    # Blend only texels consistent with the recovered point. A soft weight
    # handles quantization and grazing angles without hard color transitions.
    point = origin + ray*depth
    rgb_out = probe_color(point, origin, i, sites, indices, radius, colors) / 255.0
    out[i, row, col] = wp.vec4h(wp.float16(rgb_out[0]), wp.float16(rgb_out[1]),
                                wp.float16(rgb_out[2]), wp.float16(depth))


@torch.inference_mode()
def experiment(scene, root, variant, selected):
    from spatialrt import SplitSpaceCameraCfg, SplitSpaceSensor

    source = root / variant / scene.name
    reference = np.load(source / "frames.npz")
    path = np.load(source / "path.npz")
    settings = json.loads((source / "render.json").read_text())
    if settings["horizontal_fov"] != 90:
        raise ValueError("Benchmark expects the 90 degree pinhole path")
    n, height, width = reference["depth"].shape
    geom = np.load(scene / "geometry.npz")
    mesh = wp.Mesh(wp.array(geom["vertices"], dtype=wp.vec3), wp.array(geom["faces"].ravel(), dtype=int))
    cap = np.load(source / "capsule.npz")
    sites = torch.as_tensor(cap["probes_pos_m"], device="cuda")
    radius = cap["probes_rad_cm"]
    size = radius.shape[-1]
    radii = wp.array(radius.reshape(-1, size, size)/100, dtype=float)
    colors = wp.array(cap["probes_rgb_u8"].reshape(-1, size, size, 3), dtype=wp.vec3ub)
    poses = torch.as_tensor(path["xyz"], device="cuda", dtype=torch.float32)
    yaw = path["yaw"]
    zeros = np.zeros_like(yaw)
    rotations = torch.tensor(np.stack([np.cos(yaw/2), zeros, zeros, np.sin(yaw/2)], 1),
                             device="cuda", dtype=torch.float32)
    config = SplitSpaceCameraCfg(capsule_path=source/"capsule.npz", width=width, height=height,
                                 offset_pos=(0., 0., 0.), fov_deg=90)
    batch = 1024
    sensor = SplitSpaceSensor(config, batch, device="cuda:0")
    seq = torch.arange(batch+32, device="cuda")%n
    positions, quats = poses[seq], rotations[seq]
    output = torch.empty((batch, height, width, 4), device="cuda", dtype=torch.float16)
    stream = wp.stream_from_torch(torch.cuda.current_stream())
    probe_view = wp.from_torch(sites, dtype=wp.vec3)
    target = wp.from_torch(output, dtype=wp.vec4h)
    planes = wp.empty((1, 1, 1), dtype=wp.vec4)

    def render(mode, offset, k):
        eye, q = positions[offset:offset+batch], quats[offset:offset+batch]
        frame = output
        if mode != 3:
            frame = sensor.render_from_isaac_states(eye, q)
        if mode == 0:
            return frame
        # Fixed-level flight with yaw only, in the same XY plane as validate.py.
        heading = torch.stack((1-2*q[:, 3]**2, 2*q[:, 3]*q[:, 0]), 1)
        if mode >= 4:
            wp.launch(coarse, dim=planes.shape, stream=stream, inputs=[
                mesh.id, wp.from_torch(eye, dtype=wp.vec3), wp.from_torch(heading, dtype=wp.vec2), planes])
        indices = torch.topk(((eye[:, None]-sites)**2).sum(2), k, largest=False).indices
        wp.launch(shade, dim=(batch, height, width), stream=stream, inputs=[
            mesh.id, wp.from_torch(eye, dtype=wp.vec3), wp.from_torch(heading, dtype=wp.vec2),
            probe_view, wp.from_torch(indices), radii, colors,
            wp.from_torch(frame, dtype=wp.vec4h), planes, mode, target])
        return output

    tests = [("stock", 0, 3), ("hybrid", 3, 4)]
    if variant == "rough":
        tests += [("multistart", 1, 3), ("depth", 2, 3), ("tile4", 4, 4), ("tile2", 4, 4), ("guard4", 5, 4)]
    for name, mode, count in tests:
        if selected and name not in selected:
            continue
        if mode >= 4:
            stride = int(name[-1])
            planes = wp.empty((batch, height//stride, width//stride), dtype=wp.vec4)
        folder = root / (variant+"-"+name) / scene.name
        folder.mkdir(parents=True, exist_ok=True)
        frames = render(mode, 0, count)[:n].float().cpu().numpy()
        if not np.isfinite(frames).all():
            raise ValueError(name)
        if mode == 0:
            np.testing.assert_array_equal(frames[..., 3], reference["depth"])
        for i in range(4):
            render(mode, i, count)
        torch.cuda.synchronize()
        times = []
        for _ in range(7):
            start = perf_counter()
            for i in range(24):
                render(mode, i, count)
            torch.cuda.synchronize()
            times.append((perf_counter()-start)*1000/24)
        z, d = reference["reference_z"], frames[..., 3]
        rgb = frames[..., :3]
        near = (z>0) & (z<1)
        metrics = compare(folder, rgb, d, reference["reference"], z)
        metrics.update(near_miss=float((d[near]>1.5).mean()),
                       false_near=float((d[z>1.5]<1).mean()),
                       batch=batch, samples_ms=times, fps=round(batch*1000/np.median(times)))
        print(variant, scene.name, name, metrics["fps"], metrics["depth_mae_m"],
              metrics["near_miss"], metrics["false_near"], metrics["psnr_db"], flush=True)
        (folder / "result.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--methods", nargs="+", choices=["stock", "multistart", "depth", "hybrid", "tile4", "tile2", "guard4"])
    args = parser.parse_args()
    wp.init()
    with wp.ScopedDevice("cuda:0"), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        for p in args.sources:
            experiment(p.parent.parent.parent / "interiors" / p.name, p.parent.parent, p.parent.name, args.methods)
