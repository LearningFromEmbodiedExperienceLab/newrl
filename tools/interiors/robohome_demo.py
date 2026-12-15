"""Add local test furnishings and interior lights to the two bundled RoboHome demo shells."""

import sys
from pathlib import Path

import bpy

output = Path(sys.argv[-1]).resolve()
large = output.stem == "corridor"
if output.stem not in {"corridor", "studio"}:
    raise ValueError("Use corridor.blend for demo_2br_corridor or studio.blend for demo_1br")
scene = bpy.context.scene
for obj in scene.objects:
    if "07_Ceiling_TopPlate" in obj.users_collection[0].name:
        obj.hide_render = False
        obj.hide_viewport = False
        obj.hide_set(False)
    if obj.type == "LIGHT":
        obj.hide_render = True
scene.view_settings.exposure = 0
scene.world = bpy.data.worlds.new("Day")
scene.world.color = (0.45, 0.56, 0.72)


def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    mat.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (*color, 1)
    return mat


def box(name, xyz, size, mat, bevel=0.02):
    bpy.ops.mesh.primitive_cube_add(size=1, location=xyz)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(mat)
    if bevel:
        mod = obj.modifiers.new("Rounded edges", "BEVEL")
        mod.width = min(bevel, min(size) * 0.2)
        mod.segments = 2


wood = material("Walnut", (0.33, 0.14, 0.055))
linen = material("Linen", (0.85, 0.76, 0.58))
fabric = material("Upholstery", (0.045, 0.26, 0.28) if large else (0.69, 0.18, 0.055))
ink = material("Midnight", (0.025, 0.043, 0.07))
gold = material("Ochre", (0.92, 0.49, 0.08))


def table(x, y, w, d, h):
    box("Tabletop", (x, y, h), (w, d, 0.07), wood)
    for i in (-1, 1):
        for j in (-1, 1):
            box("Leg", (x + i * (w / 2 - 0.085), y + j * (d / 2 - 0.085), h / 2), (0.075, 0.075, h), ink)


y = 3.55 if large else 2.0
box("Rug", (2.45, y, 0.012), (3.5, 2.65, 0.02), linen, 0)
for i in range(5):
    box("Woven stripe", (1 + i * 0.12, y, 0.023), (0.047, 2.6, 0.003), fabric, 0)
box("Sofa", (1.1, y, 0.24), (0.92, 2.28, 0.43), fabric, 0.08)
box("Back", (0.74, y, 0.65), (0.23, 2.26, 0.72), fabric, 0.09)
for i in (-1, 1):
    box("Arm", (1.1, y + i * 1.05, 0.56), (0.92, 0.18, 0.46), fabric)
    box("Seat", (1.17, y + i * 0.47, 0.51), (0.66, 0.90, 0.15), fabric)
    box("Cushion", (0.95, y + i * 0.63, 0.77), (0.21, 0.44, 0.41), gold if i > 0 else linen, 0.08)
table(2.6, y, 0.78, 1.23, 0.41)
box("Book", (2.63, y, 0.48), (0.28, 0.40, 0.065), gold)
box("Console", (4.65, y, 0.32), (0.45, 1.78, 0.61), wood)
box("Display", (4.65, y, 1.10), (0.07, 1.53, 0.89), ink)
table(6.75, 4.64 if large else 1.7, 1.38, 0.65, 0.77)
for x, y in [(3.13, 8.2), (6.45, 8.55)] if large else [(2.63, 6.4)]:
    box("Bed", (x, y, 0.23), (1.46, 2.18, 0.45), wood)
    box("Mattress", (x, y, 0.55), (1.44, 2.14, 0.25), linen, 0.06)
    box("Throw", (x, y - 0.42, 0.70), (1.45, 1.15, 0.09), fabric)
    box("Pillow", (x, y + 0.71, 0.75), (1.04, 0.47, 0.19), linen, 0.08)
x, y = (9.88, 3.3) if large else (7.75, 3.37)
box("Cabinet", (x, y, 0.46), (0.61, 2.6 if large else 1.4, 0.92), fabric)
box("Counter", (x, y, 0.95), (0.67, 2.65 if large else 1.45, 0.07), linen)
lights = (
    [(2.8, 3.7), (6.9, 3.6), (9.3, 3.5), (2, 8), (5.7, 8.6), (8.8, 8.5), (7, 6.6), (2, 0.7)]
    if large
    else [(2.9, 2.2), (6.8, 1.2), (6.8, 3.3), (1.8, 6.1), (4.6, 6.1)]
)
for x, y in lights:
    bpy.ops.object.light_add(type="AREA", location=(x, y, 2.83))
    light = bpy.context.object.data
    light.energy = 145 if x > 3 else 270
    light.color = (1, 0.91, 0.80) if large else (1, 0.78, 0.56)
    light.size = 1.2
bpy.ops.wm.save_as_mainfile(filepath=str(output))
