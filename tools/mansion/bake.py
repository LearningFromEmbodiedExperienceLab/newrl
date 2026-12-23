"""Bake the mansion into one packed set of square OptiX triangle charts."""

from pathlib import Path
import sys
import time
import bpy
import numpy as np
import bmesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "interiors"))
import direct

root = Path(sys.argv[-1]).resolve()
scene = bpy.context.scene
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.refresh_devices()
for device in prefs.devices:
    device.use = device.type == "OPTIX"
assert any(d.use for d in prefs.devices)
scene.cycles.device = "GPU"
scene.cycles.samples = 64
scene.cycles.use_denoising = False
scene.cycles.use_adaptive_sampling = False

# Keep authoring UVs for imported furniture and use separate lightmap coordinates.
out = root / "optix"
out.mkdir(exist_ok=True)
mesh, _ = direct.merge(scene, out)
bm = bmesh.new()
bm.from_mesh(mesh)
bmesh.ops.triangulate(bm, faces=list(bm.faces))
bm.to_mesh(mesh)
bm.free()
mesh.update()
v = np.empty((len(mesh.vertices), 3), "f")
mesh.vertices.foreach_get("co", v.ravel())
f = np.empty(len(mesh.loops), "i")
mesh.loops.foreach_get("vertex_index", f)
f = f.reshape(-1, 3)
a, b, c = v[f].transpose(1, 0, 2)
area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
keep = area > 1e-10
width = 8192
density = 28
while True:
    sizes = np.clip(np.ceil(np.sqrt(area) * density), 2, 1152).astype("i")
    xy = np.empty((len(f), 2), "i")
    x = y = row = 0
    for i in np.argsort(-sizes):
        n = int(sizes[i]) + 2
        if x + n > width:
            x, y, row = 0, y + row, 0
        xy[i] = x + 1, y + 1
        row = max(row, n)
        x += n
    height = ((y + row + 63) // 64) * 64
    if height <= 8192:
        break
    density -= 2
    assert density > 0
print(len(f), "faces", width, height, "density", density, "texels", np.sum(sizes**2), flush=True)
uv = mesh.uv_layers.new(name="Lightmap")
mesh.uv_layers.active = uv
coords = (xy[:, None] + np.array([[0, 0], [1, 0], [0, 1]]) * sizes[:, None, None]) / [width, height]
uv.data.foreach_set("uv", coords.astype("f").ravel())
img = bpy.data.images.new("Baked", width=width, height=height, float_buffer=True)
for m in set(mesh.materials):
    if not m:
        continue
    m.use_nodes = True
    t = m.node_tree
    for node in t.nodes:
        if node.type == "BSDF_PRINCIPLED":
            for key, value in [("Roughness", 1), ("Metallic", 0), ("Specular IOR Level", 0)]:
                pin = node.inputs[key]
                for link in list(pin.links):
                    t.links.remove(link)
                pin.default_value = value
    target = t.nodes.new("ShaderNodeTexImage")
    target.image = img
    t.nodes.active = target
start = time.monotonic()
bpy.ops.object.bake(type="COMBINED", margin=1, margin_type="EXTEND", uv_layer=uv.name)
pixels = np.empty((height, width, 4), "f")
img.pixels.foreach_get(pixels.ravel())
assert np.isfinite(pixels).all() and pixels[:, :, :3].max() > 0
np.savez(out / "geometry.npz", vertices=v, faces=f[keep], xy=xy[keep], sizes=sizes[keep])
np.save(out / "radiance.npy", pixels[:, :, :3])
print("Bake seconds", time.monotonic() - start, flush=True)
