"""Run with Blender in background mode. Export the evaluated static triangle soup in metres."""
import sys
from pathlib import Path

import bpy
import numpy as np

root = Path(sys.argv[sys.argv.index("--") + 1])
root.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
scale = scene.unit_settings.scale_length
vertices, faces = [], []
offset = 0
for instance in bpy.context.evaluated_depsgraph_get().object_instances:
    obj = instance.object
    if obj.hide_render or obj.type not in {"MESH", "CURVE", "SURFACE", "FONT"}:
        continue
    mesh = obj.to_mesh()
    try:
        if not len(mesh.loop_triangles):
            continue
        xyz = np.empty((len(mesh.vertices), 3), np.float32)
        tri = np.empty((len(mesh.loop_triangles), 3), np.int32)
        mesh.vertices.foreach_get("co", xyz.ravel())
        mesh.loop_triangles.foreach_get("vertices", tri.ravel())
        transform = np.array(instance.matrix_world, dtype=np.float32) * scale
        vertices.append(xyz @ transform[:3, :3].T + transform[:3, 3])
        if np.linalg.det(transform[:3, :3]) < 0:
            tri = tri[:, ::-1]
        faces.append(tri + offset)
        offset += len(xyz)
    finally:
        obj.to_mesh_clear()
v, f = np.concatenate(vertices), np.concatenate(faces)
if not np.isfinite(v).all():
    raise ValueError("Scene contains nonfinite coordinates")
a, b, c = v[f].transpose(1, 0, 2)
f = f[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-10]
print("Evaluated", len(vertices), "instances,", len(f), "triangles", flush=True)
np.savez(root / "geometry.npz", vertices=v, faces=f)
