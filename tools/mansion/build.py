"""Build Aster Hall, a fictional single-storey mansion. Run inside Blender."""

from pathlib import Path
from mathutils import Vector
import bpy
import sys

root = Path(".cache/archviz").resolve()
out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 28
scene.cycles.use_denoising = True
scene.render.resolution_x = 1152
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
scene.world = bpy.data.worlds.new("Sky")
scene.world.color = (0.35, 0.45, 0.60)


def finish(name, color):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    m.use_nodes = True
    bs = m.node_tree.nodes.get("Principled BSDF")
    bs.inputs[0].default_value = (*color, 1)
    return m


def stone(name, files):
    m = finish(name, (0.5, 0.5, 0.5))
    t = m.node_tree
    base = t.nodes.get("Principled BSDF")
    co = t.nodes.new("ShaderNodeTexCoord")
    scale = t.nodes.new("ShaderNodeVectorMath")
    scale.operation = "SCALE"
    scale.inputs["Scale"].default_value = 0.33 if name == "Parquet" else 0.75
    t.links.new(co.outputs["Object"], scale.inputs[0])
    for key, file in zip(["Base Color", "Roughness", "Normal"], files):
        tex = t.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(file))
        tex.projection = "BOX"
        if key != "Base Color":
            tex.image.colorspace_settings.name = "Non-Color"
        t.links.new(scale.outputs[0], tex.inputs[0])
        pin = tex.outputs[0]
        if key == "Normal":
            normal = t.nodes.new("ShaderNodeNormalMap")
            normal.inputs["Strength"].default_value = 0.35
            t.links.new(pin, normal.inputs["Color"])
            pin = normal.outputs[0]
        t.links.new(pin, base.inputs[key])
    return m


oak = stone(
    "Parquet",
    [
        root / "herringbone_parquet/textures" / ("herringbone_parquet_" + f)
        for f in ("diff_1k.jpg", "rough_1k.exr", "nor_gl_1k.exr")
    ],
)
marble = stone(
    "Marble",
    [root / ("Marble006_1K-JPG_" + f + ".jpg") for f in ("Color", "Roughness", "NormalGL")],
)
wall = finish("Peacock", (0.035, 0.114, 0.132))
trim = finish("Ivory", (0.81, 0.72, 0.57))
brass = finish("Gilt", (0.55, 0.30, 0.075))
brass.node_tree.nodes.get("Principled BSDF").inputs["Metallic"].default_value = 0.67


from math import pi, cos, sin
import numpy as np
from mathutils import Matrix
import json

rng = np.random.default_rng(9)
scene.cycles.max_bounces = 4
scene.cycles.transparent_max_bounces = 2
scene.render.resolution_x = 1200
scene.render.resolution_y = 750


def paint(name, rgb, emission=0):
    m = finish(name, rgb)
    if emission:
        bs = m.node_tree.nodes.get("Principled BSDF")
        bs.inputs["Emission Color"].default_value = (*rgb, 1)
        bs.inputs["Emission Strength"].default_value = emission
        m.cycles.emission_sampling = "NONE"
    return m


wood = paint("Walnut", (0.135, 0.048, 0.021))
cream = paint("Travertine", (0.62, 0.52, 0.39))
gold = paint("Champagne", (0.72, 0.42, 0.13))
sky = paint("Day glass", (0.72, 0.88, 1), 3)
silk = paint("Silk shades", (1, 0.66, 0.28), 3)
red = paint("Claret", (0.33, 0.042, 0.038))
blue = paint("Indigo", (0.024, 0.064, 0.155))
green = paint("Juniper", (0.052, 0.18, 0.11))
clay = paint("Terra cotta", (0.48, 0.19, 0.101))
cases = [red, blue, wall, green, brass, cream, clay]
rooms = [
    "Library",
    "Rose salon",
    "Banquet",
    "Green room",
    "Study",
    "Sculpture court",
    "Reception",
    "Blue salon",
    "Rotunda",
    "Council",
    "Reading room",
    "Music salon",
]
palette = [green, red, clay, green, wall, cream, clay, blue, cream, blue, red, wall]
batches = {}
collision = []
cube = np.array([(x, y, z) for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)])
sides = np.array([[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]])


def box(p, d, m, solid=False):
    v = cube * d + p
    batches.setdefault(m, []).append(v)
    if solid:
        collision.append(v)


def lamp(p, watts, size, color=(1, 0.82, 0.62), target=None):
    data = bpy.data.lights.new("Area", "AREA")
    data.energy = watts
    data.size = size
    data.color = color
    o = bpy.data.objects.new("Area", data)
    scene.collection.objects.link(o)
    o.location = p
    if target:
        o.rotation_euler = (Vector(target) - Vector(p)).to_track_quat("-Z", "Y").to_euler()


sources = {}


def prop(name, x, y, z=0, a=0, scale=1, physical=True):
    if name not in sources:
        with bpy.data.libraries.load(str(root / name / (name + ".blend"))) as (src, dst):
            dst.objects = [s for s in src.objects if s.startswith(name)]
        objs = dst.objects
        for o in objs:
            scene.collection.objects.link(o)
        bpy.context.view_layer.update()
        for o in objs:
            limit = 3500 if "chandelier" in name else 5400
            if len(o.data.loop_triangles) > limit:
                mod = o.modifiers.new("Simplify", "DECIMATE")
                mod.ratio = limit / len(o.data.loop_triangles)
                graph = bpy.context.evaluated_depsgraph_get()
                o.data = bpy.data.meshes.new_from_object(o.evaluated_get(graph), depsgraph=graph)
                o.modifiers.clear()
        corners = np.array([o.matrix_world @ Vector(c) for o in objs for c in o.bound_box])
        low, high = corners.min(0), corners.max(0)
        anchor = (low + high) / 2
        anchor[2] = low[2]
        sources[name] = ([(o.data, o.matrix_world.copy()) for o in objs], anchor, high - low)
        for o in objs:
            bpy.data.objects.remove(o, do_unlink=True)
    parts, anchor, d = sources[name]
    tr = (
        Matrix.Translation((x, y, z))
        @ Matrix.Rotation(a, 4, "Z")
        @ Matrix.Scale(scale, 4)
        @ Matrix.Translation(Vector(-anchor))
    )
    for data, matrix in parts:
        o = bpy.data.objects.new(name, data)
        scene.collection.objects.link(o)
        o.matrix_world = tr @ matrix
    if physical:
        p = cube * d * scale
        collision.append(
            p @ np.array([[cos(a), sin(a), 0], [-sin(a), cos(a), 0], [0, 0, 1]])
            + [x, y, z + d[2] * scale / 2]
        )
    return d[2] * scale


def pedestal(x, y):
    for z, w, h in [(0.09, 0.78, 0.18), (0.71, 0.58, 1.06), (1.31, 0.73, 0.14)]:
        box((x, y, z), (w, w, h), marble, True)
    prop("marble_bust_01", x, y, 1.38, scale=1.45)


def column(x, y):
    for z, w, h, m in [
        (0.13, 0.78, 0.26, marble),
        (0.36, 0.66, 0.20, trim),
        (2.22, 0.50, 3.52, trim),
        (4.05, 0.65, 0.14, gold),
        (4.31, 0.82, 0.38, trim),
    ]:
        box((x, y, z), (w, w, h), m, True)
    for i in (-1, 1):
        for j in (-0.15, 0, 0.15):
            box((x + j, y + i * 0.25, 2.22), (0.045, 0.045, 3.43), cream)
            box((x + i * 0.25, y + j, 2.22), (0.045, 0.045, 3.43), cream)


def carpet(x, y, w, l, m):
    for i, (inset, mat) in enumerate([(0, m), (0.12, gold), (0.18, m), (0.28, cream), (0.30, m)]):
        box((x, y, 0.002 + i * 0.001), (w - inset * 2, l - inset * 2, 0.001), mat)


def wall_run(x, y, length, m, across=False):
    def strip(z, w, h, mat, dx=0, l=length, solid=False):
        box((x, y + dx, z) if across else (x + dx, y, z), (w, l, h) if across else (l, w, h), mat, solid)

    strip(2.25, 0.21, 4.5, m, solid=True)
    for z, w, h, mat in [
        (0.5, 0.235, 1, trim),
        (0.1, 0.32, 0.2, wood),
        (1.01, 0.33, 0.09, trim),
        (1.09, 0.27, 0.035, gold),
        (4, 0.25, 0.04, gold),
        (4.26, 0.32, 0.22, trim),
        (4.42, 0.52, 0.16, trim),
    ]:
        strip(z, w, h, mat)
    count = max(1, round(length / 2.3))
    for k in range(count):
        dx = (k + 0.5) * length / count - length / 2
        span = length / count - 0.29
        for h in (1.36, 3.77):
            strip(h, 0.24, 0.032, brass, dx, span)
        for u in (-1, 1):
            strip(2.565, 0.24, 2.44, brass, dx + u * span / 2, 0.035)


def door(x, y, m, across=False):
    def part(u, z, w, t, h, mat):
        box((x, y + u, z) if across else (x + u, y, z), (t, w, h) if across else (w, t, h), mat, True)

    part(0, 3.85, 2.4, 0.21, 1.3, m)
    for i in (-1, 1):
        part(1.11 * i, 1.6, 0.18, 0.38, 3.2, trim)
        part(1.15 * i, 1.6, 0.025, 0.405, 3.2, brass)
    part(0, 3.22, 2.65, 0.46, 0.18, trim)
    part(0, 3.36, 2.85, 0.5, 0.09, gold)


def stacks(x, y):
    box((x, y, 1.5), (3, 0.5, 3), wood, True)
    for k in range(7):
        z = 0.2 + 0.38 * k
        box((x, y, z), (3.14, 0.67, 0.07), wood)
        for i in range(24):
            h = rng.uniform(0.21, 0.34)
            box((x + (i - 11.5) * 0.12, y, z + 0.035 + h / 2), (0.11, 0.602, h), rng.choice(cases))


def table(x, y, l, w, chairs):
    box((x, y, 0.79), (l, w, 0.13), wood, True)
    for dx in (-1, 1):
        for dy in (-1, 1):
            box((x + dx * (l / 2 - 0.22), y + dy * (w / 2 - 0.22), 0.36), (0.17, 0.17, 0.72), wood, True)
    for d in (-1, 1):
        for j in range(chairs):
            prop(
                "dining_chair_02",
                x + l * ((j + 0.5) / chairs - 0.5),
                y + d * (w / 2 + 0.47),
                a=pi if d < 0 else 0,
            )
    prop("brass_vase_01", x, y, 0.855, scale=0.77)


def chandelier(x, y):
    prop("lantern_chandelier_01", x, y, 2.96, scale=1.2, physical=False)
    lamp((x, y, 2.93), 305, 1.4)
    box((x, y, 3.47), (0.23, 0.23, 0.4), silk)


# A 60 m axis links the two six-room wings. Cross doors form two long loops.
box((30, 15, -0.11), (60, 30, 0.22), oak, True)
box((30, 15, 4.6), (60, 30, 0.2), trim, True)
for x in (0, 60):
    wall_run(x, 15, 5, wall, True)
for i in range(6):
    x = 5 + i * 10
    box((x, 15, 0.002), (10, 4.96, 0.003), cream)
    for d in (-1, 1):
        box((x, 15 + 1.87 * d, 0.005), (10, 0.2, 0.002), marble)
    chandelier(x, 15)
    for dx in (-2.55, 2.55):
        lamp((x + dx, 15, 4.38), 380, 3.0)
        box((x + dx, 15, 4.44), (0.6, 0.6, 0.05), silk)
        for d in (-1, 1):
            column(x + dx, 15 + 1.94 * d)
for s in (-1, 1):
    y = 15 + s * 8.75
    for i in range(6):
        x = 5 + i * 10
        j = i + 6 * (s > 0)
        m = palette[j]
        wall_run(x, 15 + s * 15, 10, m)
        for d in (-1, 1):
            wall_run(x + 3.1 * d, 15 + s * 2.5, 3.8, m)
            wx = x + 2.6 * d
            wy = 15 + s * 14.79
            box((wx, wy, 2.45), (2.23, 0.09, 2.75), sky)
            for t in (-1.16, 0, 1.16):
                box((wx + t, wy - 0.09 * s, 2.45), (0.088, 0.14, 2.9), trim)
            for z in (1.05, 1.89, 2.9, 3.85):
                box((wx, wy - 0.09 * s, z), (2.4, 0.17, 0.078), trim)
            lamp((wx, wy - 0.21 * s, 2.55), 680, 2.2, (0.76, 0.88, 1), (wx, y, 1))
        door(x, 15 + s * 2.5, m)
        chandelier(x, y)
        for d in (-1, 1):
            lamp((x, y + d * 3.45, 4.36), 590, 4.1)
            box((x, y + d * 3.45, 4.43), (0.65, 0.65, 0.06), silk)
        if i == 0:
            wall_run(0, y, 12.5, m, True)
        if i == 5:
            wall_run(60, y, 12.5, m, True)
        else:
            door(x + 5, y, m, True)
            for d in (-1, 1):
                wall_run(x + 5, y + d * 3.725, 5.05, m, True)
        carpet(x, y, 6.1, 7.4, [red, blue, green][j % 3])
        if j in (0, 10):
            for d in (-1, 1):
                for u in (-1, 1):
                    stacks(x + d * 2.35, y + u * 4.89)
            table(x, y, 3.1, 1.3, 2)
        elif j in (2, 9):
            table(x, y, 2.0, 5.4, 0)
            for d in (-1, 1):
                for k in range(-2, 3):
                    prop("dining_chair_02", x + d * 1.55, y + k * 1.01, a=-d * pi / 2)
                pedestal(x + 3.99 * d, y + s * 4.9)
        elif j in (5, 8):
            for k in range(8):
                a = pi * (k + 0.5) / 4
                (column if j == 8 else pedestal)(x + 3.58 * cos(a), y + 3.58 * sin(a))
            if j == 5:
                pedestal(x, y)
        elif j == 4:
            table(x, y + s * 2.2, 3.0, 1.25, 1)
            for d in (-1, 1):
                stacks(x + 2.3 * d, y + s * 5.35)
        else:
            for d in (-1, 1):
                prop("sofa_02", x + 2.19 * d, y, a=-d * pi / 2, scale=1.4)
                pedestal(x + 3.92 * d, y + s * 4.85)
                prop("dining_chair_02", x + d * 1.25, y - s * 2.73, a=(pi if s > 0 else 0) + d * 0.39)
            h = prop("round_wooden_table_01", x, y, scale=0.81)
            prop("brass_vase_01", x, y, h, scale=0.7)
for x in (0.85, 59.15):
    pedestal(x, 15)
for mat, parts in batches.items():
    mesh = bpy.data.meshes.new(mat.name)
    faces = (np.arange(len(parts))[:, None, None] * 8 + sides).reshape(-1, 4)
    mesh.from_pydata(np.concatenate(parts).tolist(), [], faces.tolist())
    mesh.materials.append(mat)
    scene.collection.objects.link(bpy.data.objects.new(mat.name, mesh))
f = (np.arange(len(collision))[:, None, None] * 8 + sides).reshape(-1, 4)
np.savez(
    out / "geometry.npz",
    vertices=np.concatenate(collision).astype("f"),
    faces=f[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3).astype("i"),
)
(out / "rooms.json").write_text(json.dumps(rooms))
bpy.ops.object.camera_add(location=(1.8, 15, 1.56))
scene.camera = bpy.context.object
scene.camera.rotation_euler = Vector((1, 0, 0)).to_track_quat("-Z", "Y").to_euler()
scene.camera.data.lens = 24
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=str(out / "Aster.blend"), compress=True)
