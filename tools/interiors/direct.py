"""Blender-side static RoboHome import and direct Cycles lightmap bake."""

import bpy
import numpy as np


def excluded(obj):
    return (
        obj.get("kind") == "door_swing_keepout_v9"
        or obj.get("delivery_visual_only")
        or obj.hide_render
        or any(c.name == "99_Collision_Proxies" for c in obj.users_collection)
    )


def merge(scene, root):
    graph = bpy.context.evaluated_depsgraph_get()
    pieces = []
    for instance in graph.object_instances:
        obj = instance.object
        if obj.type not in {"MESH", "CURVE", "SURFACE", "FONT"}:
            continue
        if excluded(obj):
            continue
        mesh = bpy.data.meshes.new_from_object(obj, preserve_all_data_layers=True, depsgraph=graph)
        if not mesh.polygons:
            continue
        mesh.transform(instance.matrix_world)
        if instance.matrix_world.to_3x3().determinant() < 0:
            mesh.flip_normals()
        if not mesh.materials:
            mesh.materials.append(bpy.data.materials.new("Matte"))
        for index, slot in enumerate(obj.original.material_slots):
            mesh.materials[index] = slot.material or bpy.data.materials.new("Matte")
        pieces.append(mesh)
    if not pieces:
        raise ValueError("No static geometry")
    print("pieces", len(pieces), flush=True)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in list(scene.objects):
        if obj.type in {"MESH", "CURVE", "SURFACE", "FONT"} or obj.instance_type == "COLLECTION":
            bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in pieces:
        merged = bpy.data.objects.new("Home", mesh)
        scene.collection.objects.link(merged)
        merged.select_set(True)
    bpy.context.view_layer.objects.active = merged
    if len(pieces) > 1:
        bpy.ops.object.join()
    print("joined", flush=True)
    mesh = merged.data
    vertices = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.vertices.foreach_get("co", vertices.ravel())
    vertices *= scene.unit_settings.scale_length
    faces = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.loop_triangles.foreach_get("vertices", faces.ravel())
    a, b, c = vertices[faces].transpose(1, 0, 2)
    keep = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-10
    if not np.isfinite(vertices).all() or not keep.any():
        raise ValueError("Invalid geometry")
    np.savez(root / "geometry.npz", vertices=vertices, faces=faces[keep])
    return mesh, keep


def lightmap(scene, mesh, keep, root, size):
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="Source")
    layer = mesh.uv_layers.new(name="StaticBake")
    mesh.uv_layers.active = layer
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(island_margin=6 / size, margin_method="ADD", scale_to_bounds=True)
    bpy.ops.object.mode_set(mode="OBJECT")
    layer = mesh.uv_layers["StaticBake"]
    image = bpy.data.images.new("Radiance", width=size, height=size, float_buffer=True)
    for mat in set(mesh.materials):
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        target = nodes.new("ShaderNodeTexImage")
        target.image = image
        nodes.active = target
    scene.cycles.samples = 128
    scene.cycles.use_denoising = False
    print("unwrapped", flush=True)
    bpy.ops.object.bake(type="COMBINED", margin=2, margin_type="EXTEND", uv_layer=layer.name)
    pixels = np.empty((size, size, 4), np.float32)
    image.pixels.foreach_get(pixels.ravel())
    uv = np.empty((len(mesh.loops), 2), np.float32)
    layer.data.foreach_get("uv", uv.ravel())
    loops = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.loop_triangles.foreach_get("loops", loops.ravel())
    if not np.isfinite(pixels).all() or pixels[:, :, :3].max() <= 0:
        raise ValueError("Empty or invalid Cycles bake")
    np.savez(root / "atlas.npz", uv=uv[loops[keep]], radiance=pixels[:, :, :3])
