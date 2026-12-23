"""Blender 5.2 script. Bake static lighting and render independent pinhole references."""

import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

root = Path(sys.argv[-1]).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sky import panels

assert root.name in ("day", "dusk")
root.mkdir(exist_ok=True)
dusk = root.name == "dusk"
site = root.parent
model = np.load(site / "model.npz")
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.refresh_devices()
for device in prefs.devices:
    device.use = device.type == "OPTIX"
assert any(d.use for d in prefs.devices)
scene.cycles.device = "GPU"
scene.cycles.max_bounces = 3
scene.cycles.samples = 64
scene.cycles.use_denoising = False
scene.cycles.use_adaptive_sampling = False
scene.world = bpy.data.worlds.new("Daylight")
scene.world.use_nodes = True
world = scene.world.node_tree
world.nodes.get("Background").inputs[0].default_value = (
    (0.20, 0.19, 0.36, 1) if dusk else (0.44, 0.56, 0.78, 1)
)
bpy.ops.object.light_add(type="SUN")
sun = bpy.context.object
sun.data.energy = 3.2 if dusk else 5.5
sun.data.color = (1, 0.39, 0.16) if dusk else (1, 0.89, 0.74)
sun.data.angle = 0.036
x, y, z = model["dusk" if dusk else "sun"]
sun.rotation_euler = Vector((x, y, z)).to_track_quat("Z", "Y").to_euler()
tri = model["tri"]
n = len(tri)
me = bpy.data.meshes.new(site.name)
me.vertices.add(n * 3)
me.vertices.foreach_set("co", tri.ravel())
me.loops.add(n * 3)
me.loops.foreach_set("vertex_index", np.arange(n * 3, dtype="i"))
me.polygons.add(n)
me.polygons.foreach_set("loop_start", np.arange(0, n * 3, 3, dtype="i"))
me.update()
obj = bpy.data.objects.new(site.name, me)
scene.collection.objects.link(obj)
bpy.ops.object.select_all(action="DESELECT")
obj.select_set(True)
bpy.context.view_layer.objects.active = obj
uv = me.uv_layers.new(name="Baked")
uv.data.foreach_set("uv", model["uv"].ravel())
color = me.color_attributes.new(name="Paint", type="FLOAT_COLOR", domain="POINT")
rgba = np.column_stack([model["colors"], np.ones(n)]).astype("f")
color.data.foreach_set("color", rgba.repeat(3, axis=0).ravel())
ids = model["materials"]
for i, name in enumerate(["Paint", "Aggregate", "Granite", "Pavers", "Glass", "Globes", "Leaves"]):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    me.materials.append(mat)
    if not np.any(ids == i):
        continue
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    base = nodes.get("Principled BSDF")
    base.inputs["Roughness"].default_value = 1
    base.inputs["Specular IOR Level"].default_value = 0
    paint = nodes.new("ShaderNodeVertexColor")
    paint.layer_name = "Paint"
    color = paint.outputs[0]
    coords = nodes.new("ShaderNodeTexCoord").outputs["Object"]
    if i in (1, 2, 3) or (i == 4 and str(model["site"]) == "chapel"):
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(site / ("stone.png" if i == 1 else f"material{i - 2}.png")))
        tex.image.pack()
        tex.projection = "BOX"
        scale = nodes.new("ShaderNodeVectorMath")
        scale.operation = "MULTIPLY"
        scale.inputs[1].default_value = {
            1: (1 / 24.4, 1 / 44, 1),
            2: (0.25,) * 3,
            3: (0.16,) * 3,
            4: (0.055, 0.055, 0.12),
        }[i]
        link(coords, scale.inputs[0])
        link(scale.outputs[0], tex.inputs[0])
        color = tex.outputs[0]
    elif i != 5:
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = {4: 0.26, 6: 6}.get(i, 2.8)
        link(coords, noise.inputs[0])
        gain = nodes.new("ShaderNodeMath")
        gain.operation = "MULTIPLY_ADD"
        gain.inputs[1].default_value = 1.6 if i in (4, 6) else 0.65
        gain.inputs[2].default_value = 0.28 if i in (4, 6) else 0.68
        link(noise.outputs[0], gain.inputs[0])
        mul = nodes.new("ShaderNodeVectorMath")
        mul.operation = "SCALE"
        link(color, mul.inputs[0])
        link(gain.outputs[0], mul.inputs["Scale"])
        color = mul.outputs[0]
    link(color, base.inputs[0])
    if i in (4, 6):
        link(color, base.inputs["Emission Color"])
        base.inputs["Emission Strength"].default_value = 0.09 if dusk else 0.23
    if i == 5 and dusk:
        base.inputs["Emission Color"].default_value = (1, 0.55, 0.19, 1)
        base.inputs["Emission Strength"].default_value = 6
me.polygons.foreach_set("material_index", ids)
width, height = int(model["width"]), int(model["height"])
if "--references-only" not in sys.argv:
    atlas = bpy.data.images.new("Lightmap", width=width, height=height, float_buffer=True)
    for material in me.materials:
        tree = material.node_tree
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = atlas
        tree.nodes.active = node
    start = time.monotonic()
    bpy.ops.object.bake(type="COMBINED", margin_type="EXTEND", margin=1)
    pixels = np.empty((height, width, 4), np.float32)
    atlas.pixels.foreach_get(pixels.ravel())
    assert np.isfinite(pixels).all() and pixels.max() > 0
    np.save(root / "radiance.npy", pixels[:, :, :3])
    print("Bake seconds", time.monotonic() - start, flush=True)

scene.cycles.samples = 12
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPTIX"
r = scene.render
r.use_persistent_data = True
r.resolution_percentage = 100
r.image_settings.media_type = "MULTI_LAYER_IMAGE"
r.image_settings.file_format = "OPEN_EXR_MULTILAYER"
r.image_settings.color_depth = "32"
layer = scene.view_layers[0]
layer.name = "Bake"
layer.use_pass_z = True
cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
scene.collection.objects.link(cam)
scene.camera = cam
cam.data.sensor_fit = "HORIZONTAL"
cam.data.angle = np.pi / 2
cam.data.clip_start = 0.02
cam.data.clip_end = 10000
for file, panel in panels(site, dusk):
    mesh = bpy.data.meshes.new(file.stem)
    mesh.from_pydata(panel.reshape(-1, 3).tolist(), [], [(0, 1, 2), (3, 4, 5)])
    sky = bpy.data.objects.new(file.stem, mesh)
    scene.collection.objects.link(sky)
    sky.visible_shadow = sky.visible_diffuse = sky.visible_glossy = False
    uv = mesh.uv_layers.new()
    uv.data.foreach_set("uv", np.array([0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0], dtype="f"))
    mat = bpy.data.materials.new(file.stem)
    mesh.materials.append(mat)
    mat.use_nodes = True
    mat.cycles.emission_sampling = "NONE"
    tree = mat.node_tree
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(file))
    tex.image.pack()
    tex.extension = "EXTEND"
    emission = tree.nodes.new("ShaderNodeEmission")
    emission.inputs[1].default_value = 1 if dusk else 2
    tree.links.new(tex.outputs[0], emission.inputs[0])
    tree.links.new(emission.outputs[0], tree.nodes.get("Material Output").inputs[0])
path = np.load(site / "path.npz")
for i, (pos, yaw) in enumerate(zip(path["xyz"], path["yaw"])):
    r.resolution_x, r.resolution_y = (640, 480) if i < 6 else (160, 120)
    cam.location = pos
    cam.rotation_euler = Vector((np.cos(yaw), np.sin(yaw), 0)).to_track_quat("-Z", "Y").to_euler()
    if i == 0:
        bpy.ops.wm.save_as_mainfile(filepath=str(root / "scene.blend"), compress=True)
    r.filepath = str(root / "cycles" / f"ref-{i}.exr")
    bpy.ops.render.render(write_still=True)
