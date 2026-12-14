"""Build two deterministic static Cycles scenes for visibility and lighting stress tests."""
import random
import sys
from math import cos, pi, sin
from pathlib import Path

import bpy
from mathutils import Vector


def material(name, rgb, roughness=0.65, metal=0, glow=0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    inputs = mat.node_tree.nodes.get("Principled BSDF").inputs
    inputs["Base Color"].default_value = (*rgb, 1)
    inputs["Roughness"].default_value = roughness
    inputs["Metallic"].default_value = metal
    if glow:
        inputs["Emission Color"].default_value = (*rgb, 1)
        inputs["Emission Strength"].default_value = glow
    return mat


def box(mat, center, size, angle=0):
    obj = bpy.data.objects.new(mat.name, cube)
    bpy.context.collection.objects.link(obj)
    obj.location = center
    obj.dimensions = size
    obj.rotation_euler.z = angle
    obj.material_slots[0].link = "OBJECT"
    obj.material_slots[0].material = mat
    return obj


def light(kind, pos, power, color):
    lamp = bpy.data.lights.new(kind, kind)
    lamp.energy = power
    lamp.color = color
    obj = bpy.data.objects.new(kind, lamp)
    bpy.context.collection.objects.link(obj)
    obj.location = pos
    return obj


def courtyard():
    rng = random.Random(23)
    bpy.context.scene.world.color = (0.55, 0.74, 1)
    sun = light("SUN", (3, 2, 7), 5, (1, 0.82, 0.6))
    sun.rotation_euler = (0.5, -0.65, 0.4)
    sun.data.angle = 0.06
    plaster = material("Limewash", (0.82, 0.69, 0.49))
    wood = material("Cedar", (0.26, 0.086, 0.03))
    teal = material("Shutters", (0.018, 0.23, 0.22))
    clay = material("Clay", (0.55, 0.12, 0.04))
    sand = material("Mortar", (0.21, 0.16, 0.13))
    tiles = [material("Pavers", (u, u*.75, u*.54)) for u in (0.48, 0.55, 0.61)]
    box(sand, (0, 0, -0.09), (8, 10, 0.16))
    for x in range(12):
        for y in range(15):
            box(rng.choice(tiles), ((x-5.5)*2/3, (y-7)*2/3, -0.025), (0.658, 0.658, 0.05))
    for side in (-1, 1):
        box(plaster, (4*side, 0, 2), (.18, 10, 4))
        box(plaster, (0, 5*side, 1.6), (8, .18, 3.2))
        for y in (-3, 0, 3):
            for i in range(13):
                box(teal, (3.86*side, y+(i-6)*.105, 1.67), (.1, .099, 1.75))
            box(wood, (3.78*side, y, .8), (.3, 1.55, .11))
        for x in (-2.3, 0, 2.3):
            box(teal, (x, 4.85*side, 1.28), (1.3, .12, 2.56))
            for z in (.35, 2.2):
                box(wood, (x, 4.77*side, z), (1.3, .06, .09))
        for y in (-3, 0, 3):
            box(wood, (side*1.45, y, 1.4), (.14, .14, 2.8))
        box(wood, (side*1.45, 0, 2.77), (.15, 7.6, .16))
    for i in range(26):
        box(wood, (0, (i-12.5)*.3, 2.91), (3.7, .09, .14))
    greens = [material("Leaves", color) for color in ((.07,.23,.018), (.19,.42,.04), (.024,.14,.055))]
    for x, y in [(-2.6, -3), (2.65, 3), (0, 0), (2.5, -1.7), (-2.55, 1.65)]:
        box(clay, (x, y, .32), (1.22, 1.22, .64))
        box(clay, (x, y, .63), (1.32, 1.32, .1))
        box(sand, (x, y, .68), (1.12, 1.12, .03))
        # Tapered leaves fan out from different points in each raised bed.
        for green in greens:
            vertices, faces = [], []
            for _ in range(60):
                angle = rng.random()*2*pi
                axis = Vector((cos(angle), sin(angle), 0))
                across = Vector((-sin(angle), cos(angle), 0)) * rng.uniform(.035, .09)
                base = Vector((x+rng.uniform(-.4,.4), y+rng.uniform(-.4,.4), .685))
                length = rng.uniform(.35, 1.35)
                mid = base + (axis*.34 + Vector((0, 0, .75)))*length
                end = base + (axis*.64 + Vector((0, 0, rng.uniform(.55, 1))))*length
                n = len(vertices)
                vertices.extend([base, mid+across, end, mid-across])
                faces.extend([(n,n+1,n+2), (n,n+2,n+3)])
            mesh = bpy.data.meshes.new("Foliage")
            mesh.from_pydata(vertices, [], faces)
            mesh.materials.append(green)
            bpy.context.collection.objects.link(bpy.data.objects.new("Foliage", mesh))


def servers():
    rng = random.Random(42)
    bpy.context.scene.world.color = (0.01, 0.01, 0.025)
    shell = material("Steel", (.085,.11,.15), .38, .55)
    black = material("Grilles", (.016,.025,.038), .48, .25)
    floor = material("Raised panels", (.21,.28,.36), .2, .45)
    rails = material("Alloy", (.44,.48,.55), .28, .65)
    colors = [(.018,.56,1), (1,.085,.022)]
    lamps = [material("Neon", color, glow=8) for color in colors]
    led = material("Link", (.02,1,.38), glow=5)
    box(black, (0,0,-.08), (8.4,10.8,.12))
    box(shell, (0,0,3.2), (8.4,10.8,.15))
    for x in range(14):
        for y in range(18):
            box(floor, ((x-6.5)*.6, (y-8.5)*.6, -.025), (.594,.594,.05))
    for side in (-1,1):
        box(shell, (4.2*side,0,1.6), (.18,10.8,3.2))
        box(shell, (0,5.4*side,1.6), (8.4,.18,3.2))
        box(black, (0,5.26*side,1.2), (2.0,.08,2.4))
        for x in (-1,1):
            box(lamps[0], (x,5.2*side,1.2), (.04,.04,2.4))
        for y in range(-4,5,2):
            box(rails, (4.05*side,y,1.6), (.08,.1,3.2))
    for k,x in enumerate((-3.4,-1.15,1.15,3.4)):
        neon = lamps[k%2]
        for j in range(7):
            y = (j-3)*.96
            box(black, (x,y,1.12), (.88,.93,2.24))
            for side in (-1,1):
                front = x+side*.46
                box(neon, (front,y-.415,1.12), (.035,.018,2.1))
                box(rails, (front,y+.415,1.12), (.05,.04,2.15))
                for row in range(12):
                    z = .17+row*.17
                    box(shell, (front,y,z), (.04,.77,.14))
                    box(black, (front+side*.025,y-.08,z), (.015,.55,.094))
                    box(rng.choice([led,neon]), (front+side*.03,y+.29,z), (.02,.066,.022))
        box(shell, (x,0,2.8), (.72,10.7,.18))
    for i,x in enumerate((-2.3,0,2.3)):
        for j,y in enumerate((-4,-2,0,2,4)):
            k = (i+j//3)%2
            box(lamps[k], (x,y,3.05), (.12,1.8,.05))
            light("AREA", (x,y,3), 52, colors[k]).data.size = 1.4


root = Path(sys.argv[sys.argv.index("--")+1]).resolve()
root.mkdir(parents=True, exist_ok=True)
for build in (courtyard, servers):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.world = bpy.data.worlds.new("Environment")
    bpy.ops.mesh.primitive_cube_add()
    cube = bpy.context.object.data
    cube.materials.append(None)
    bpy.data.objects.remove(bpy.context.object, do_unlink=True)
    build()
    bpy.ops.wm.save_as_mainfile(filepath=str(root / (build.__name__+".blend")))
