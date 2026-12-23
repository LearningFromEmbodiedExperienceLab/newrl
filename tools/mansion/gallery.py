"""Render an eye-level tour in the original authoring materials."""

import bpy
import sys
from pathlib import Path
from mathutils import Vector

root = Path(sys.argv[-1]).resolve()
scene = bpy.context.scene
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.refresh_devices()
for device in prefs.devices:
    device.use = device.type == "OPTIX"
scene.cycles.device = "GPU"
scene.render.use_persistent_data = True
scene.render.image_settings.file_format = "JPEG"
scene.render.image_settings.quality = 94
scene.camera.data.lens = 23
views = [((1.8, 15, 1.56), (50, 15, 1.55))]
for d in (-1, 1):
    for i in range(6):
        x = 5 + i * 10
        y = 15 + d * 8.75
        views.append(((x + 0.62, y - d * 5.56, 1.53), (x, y + d * 0.38, 1.78)))
for i, (p, t) in enumerate(views):
    scene.camera.location = p
    scene.camera.rotation_euler = (Vector(t) - Vector(p)).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(root / f"view{i}.jpg")
    bpy.ops.render.render(write_still=True)
