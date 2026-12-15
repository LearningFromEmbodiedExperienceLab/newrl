"""Blender entry point for six-face probes and independent perspective reference images."""
import argparse
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

parser = argparse.ArgumentParser()
parser.add_argument("root", type=Path)
parser.add_argument("--face-size", type=int, default=128)
parser.add_argument("--original-materials", action="store_true")
parser.add_argument("--direct", choices=("bake","reference"))
parser.add_argument("--atlas-size",type=int,default=2048)
args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
root = args.root.resolve()
output = root / "cycles"
output.mkdir(parents=True,exist_ok=True)
scene = bpy.context.scene
if args.direct:
    sys.path.insert(0,str(Path(__file__).parent))
    import direct
    if args.direct=="bake":
        mesh, keep = direct.merge(scene,root)
    else:
        for obj in scene.objects:
            if direct.excluded(obj):
                obj.hide_render = True
changed = 0
if not args.original_materials:
    # Operate only in the unsaved bake session. Keep glass, lights and color maps.
    for material in bpy.data.materials:
        tree = material.node_tree
        if tree is None or not tree.is_editable:
            continue
        for node in tree.nodes:
            if node.type != 'BSDF_PRINCIPLED':
                continue
            transmission = node.inputs["Transmission Weight"]
            if transmission.is_linked or transmission.default_value > 0:
                continue
            for name, value in (("Roughness", 1.), ("Metallic", 0.), ("Specular IOR Level", 0.)):
                socket = node.inputs[name]
                for link in list(socket.links):
                    tree.links.remove(link)
                socket.default_value = value
            changed += 1
print("Roughened Principled shaders", changed, flush=True)
scale = scene.unit_settings.scale_length
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.refresh_devices()
selected = False
for device in prefs.devices:
    device.use = device.type == "OPTIX" and not selected
    selected |= device.use
if not selected:
    raise RuntimeError("Expose one OptiX GPU with CUDA_VISIBLE_DEVICES")
render = scene.render
render.engine = "CYCLES"
scene.cycles.device = "GPU"
scene.cycles.samples = 16
scene.cycles.use_adaptive_sampling = False
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPTIX"
render.use_persistent_data = True
render.use_border = False
render.use_compositing = False
render.use_sequencer = False
render.use_motion_blur = False
render.film_transparent = False
render.resolution_percentage = 100
render.pixel_aspect_x = render.pixel_aspect_y = 1
render.image_settings.media_type = "MULTI_LAYER_IMAGE"
render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
render.image_settings.color_depth = "32"
layer = next(layer for layer in scene.view_layers if layer.use)
layer.name = "Bake"
layer.use_pass_z = True
layer.use_pass_position = True
for key in dir(layer):
    if key.startswith("use_pass_") and key not in {"use_pass_combined", "use_pass_z", "use_pass_position"}:
        setattr(layer, key, False)
cam = bpy.data.objects.new("Probe", bpy.data.cameras.new("Probe"))
scene.collection.objects.link(cam)
scene.camera = cam
cam.data.sensor_fit = "HORIZONTAL"
cam.data.clip_start = 0.01 / scale
cam.data.clip_end = 200 / scale


def capture(name, pos, forward, up):
    f = Vector(forward)
    right = f.cross(Vector(up)).normalized()
    m = Matrix([right, right.cross(f), -f]).transposed().to_4x4()
    m.translation = Vector(pos / scale)
    cam.matrix_world = m
    render.filepath = str(output / (name + ".exr"))
    bpy.ops.render.render(write_still=True)


# Match SpatialRT's right-handed ray table, including its Y face order.
axes = [((1, 0, 0), (0, 0, 1)), ((-1, 0, 0), (0, 0, 1)),
        ((0, -1, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)),
        ((0, 0, 1), (-1, 0, 0)), ((0, 0, -1), (1, 0, 0))]
start = time.monotonic()
if args.direct=="bake":
    direct.lightmap(scene,mesh,keep,root,args.atlas_size)
    print("Surface baked",time.monotonic()-start,flush=True)
    sys.exit(0)
render.resolution_x = render.resolution_y = args.face_size
cam.data.angle = np.pi / 2
for i, pos in enumerate([] if args.direct else np.load(root / "navigation.npz")["probes"]):
    for face, (forward, up) in enumerate(axes):
        capture(f"probe-{i}-{face}", pos, forward, up)
baked = time.monotonic()
render.resolution_x, render.resolution_y = 160, 120
cam.data.angle = np.radians(90)
path = np.load(root / "path.npz")
for i, (pos, yaw) in enumerate(zip(path["xyz"], path["yaw"])):
    capture(f"ref-{i}", pos, (np.cos(yaw), np.sin(yaw), 0), (0, 0, 1))
(root / "render.json").write_text(json.dumps(dict(
    blender=bpy.app.version_string, samples=scene.cycles.samples, scale=scale,
    face_size=args.face_size, roughened=changed, original_materials=args.original_materials,
    bake_s=baked - start, reference_s=time.monotonic() - baked,
    exposure=scene.view_settings.exposure, horizontal_fov=90,
), indent=2))
