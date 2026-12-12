from dataclasses import replace
from newrl.collision import NewtonCollisionConfig
import unittest

import newton
import numpy as np
import torch
import warp as wp

from newrl.terrains import OfficeTerrainConfig, flat_ground_mesh
from newrl.terrain_collision import HybridTerrainCollision, TerrainCollision


def triangle():
    return newton.Mesh(
        np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0]], dtype=np.float32), np.array([0, 1, 2], dtype=np.int32)
    )


def pose(x, y, z):
    return wp.transform(wp.vec3(x, y, z), wp.quat_identity())


def setup(mesh, xyz, kind="sphere", *, ground_pose=None, scale=(1, 1, 1), margin=0.0):
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(gap=0.0, margin=margin)
    builder.add_shape_mesh(body=-1, mesh=mesh, xform=ground_pose, scale=scale, cfg=cfg, label="ground_mesh")
    body = builder.add_body(xform=pose(*xyz))
    if kind == "sphere":
        builder.add_shape_sphere(body=body, radius=0.1, cfg=cfg)
    elif kind == "box":
        builder.add_shape_box(body=body, hx=0.12, hy=0.09, hz=0.1, cfg=cfg)
    elif kind == "cylinder":
        builder.add_shape_cylinder(body=body, radius=0.12, half_height=0.1, cfg=cfg)
    else:
        builder.add_shape_capsule(body=body, radius=0.06, half_height=0.04, cfg=cfg)
    model = builder.finalize()
    return TerrainCollision(model), model.state()


def contacts(pipeline, state):
    pipeline.collide(state)
    c = pipeline.contacts
    count = c.rigid_contact_count.numpy()[0]
    return c.rigid_contact_point0.numpy()[:count], c.rigid_contact_normal.numpy()[:count]


class TestTerrainCollision(unittest.TestCase):
    def test_hybrid_routes_contacts_from_multiple_meshes_and_native_shapes(self):
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        mesh = flat_ground_mesh(1, 2.0, 0.5)
        surfaces = [
            builder.add_shape_mesh(body=-1, mesh=mesh, xform=pose(-6.0, 0.0, 0.0)),
            builder.add_shape_mesh(body=-1, mesh=mesh, xform=pose(-2.0, 0.0, 0.0)),
            builder.add_shape_box(body=-1, xform=pose(2.0, 0.0, -0.25), hz=0.25),
            builder.add_shape_heightfield(
                heightfield=newton.Heightfield(np.zeros((3, 3)), 3, 3),
                xform=pose(6.0, 0.0, 0.0),
            ),
        ]
        probes = []
        for x in (-6.0, -2.0, 2.0, 6.0):
            body = builder.add_body(xform=pose(x, 0.0, 0.09))
            probes.append(builder.add_shape_sphere(body=body, radius=0.1))
        model = builder.finalize()
        pipeline = HybridTerrainCollision(model, surfaces, deterministic=True)
        self.assertEqual([collider.ground for collider in pipeline.terrain_colliders], surfaces[:2])
        fallback_pairs = pipeline.newton.shape_pairs_filtered.numpy()
        self.assertFalse(np.isin(fallback_pairs, surfaces[:2]).any())

        buffer, state = pipeline.contacts(), model.state()
        previous = None
        for _ in range(2):
            pipeline.collide(state, buffer)
            count = int(buffer.rigid_contact_count.numpy()[0])
            pairs = np.stack(
                (buffer.rigid_contact_shape0.numpy()[:count],
                 buffer.rigid_contact_shape1.numpy()[:count]), axis=-1
            )
            self.assertEqual(
                {tuple(sorted(pair)) for pair in pairs.tolist()},
                set(zip(surfaces, probes, strict=True)),
            )
            if previous is not None:
                np.testing.assert_array_equal(pairs, previous)
            previous = pairs

    def test_office_support_on_both_floors_and_every_tread(self):
        layout = OfficeTerrainConfig().layout()
        pipeline, state = setup(layout.mesh(), (0, 0, 0.09))
        anchors = list(layout.spawn_locations)
        for room in layout.rooms:
            anchors.append(room.doorway)
            if room.kind == "Meeting":
                table = next(part for part in room.furniture if part.kind == "oak")
                x, y, _ = (np.array(table.low) + table.high) / 2
                anchors.append((x, y, table.high[2]))
            # A probe at shoulder height hits the wall beside the doorway.
            x, y, z = room.doorway
            side = np.sign(y)
            state.body_q.assign(np.asarray([pose(x + side, y - side * 0.15, z + 0.6)], dtype=np.float32))
            _, normals = contacts(pipeline, state)
            self.assertTrue(len(normals))
            np.testing.assert_allclose(normals[:, 1], -side, atol=1e-5)
        for part in layout.parts:
            if part.kind in ("step", "landing"):
                x, y, _ = (np.array(part.low) + part.high) / 2
                anchors.append((x, y, part.high[2]))
        for station in layout.workstations:
            # Probe the front corner of each desk, away from the equipment.
            top = next(part for part in station.parts if part.kind == "desktop")
            front = np.sign((top.low[1] + top.high[1]) / 2 - station.center[1])
            anchors.append((top.low[0] + 0.15, station.center[1] + front * 0.08, top.high[2]))
            seat = next(part for part in station.parts if part.kind == "seat")
            anchors.append((station.center[0], (seat.low[1] + seat.high[1]) / 2, seat.high[2]))
        for x, y, z in anchors:
            with self.subTest(x=x, y=y, z=z):
                state.body_q.assign(np.asarray([pose(x, y, z + 0.09)], dtype=np.float32))
                points, normals = contacts(pipeline, state)
                self.assertGreater(len(points), 0)
                np.testing.assert_allclose(points[:, 2], z, atol=1e-5)
                np.testing.assert_allclose(normals[:, 2], 1, atol=1e-5)

    def test_edge_vertex_and_teleport(self):
        p, s = setup(triangle(), (-0.06, 0.3, 0.06))
        points, normals = contacts(p, s)
        np.testing.assert_allclose(points, [[0, 0.3, 0]], atol=1e-6)
        np.testing.assert_allclose(normals, [[-(2**-0.5), 0, 2**-0.5]], atol=1e-6)
        cached_lo = p.cached_lo.numpy()
        self.assertEqual(int(p.counts.numpy()[0]), 1)
        for xyz, expect in [((-0.07, 0.3, 0.06), 1), ((5, 5, 5), 0), ((-0.04, -0.04, 0.06), 1)]:
            s.body_q.assign(np.asarray([pose(*xyz)], dtype=np.float32))
            points, normals = contacts(p, s)
            self.assertEqual(len(points), expect)
            if xyz[0] == -0.07:
                np.testing.assert_array_equal(p.cached_lo.numpy(), cached_lo)
        np.testing.assert_allclose(points, [[0, 0, 0]], atol=1e-6)

    def test_sphere_in_corner(self):
        mesh = newton.Mesh(
            np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0], [0, 0, 3]], dtype=np.float32),
            np.array([0, 1, 2, 0, 2, 3], dtype=np.int32),
        )
        p, s = setup(mesh, (0.05, 0.3, 0.06))
        for _ in range(2):
            points, normals = contacts(p, s)
            self.assertEqual(len(points), 2)
            np.testing.assert_allclose(normals[np.argsort(normals[:, 0])], [[0, 0, 1], [1, 0, 0]], atol=1e-5)

    def test_margin_growth_after_empty_query(self):
        p, s = setup(triangle(), (0.4, 0.3, 0.2))
        self.assertEqual(len(contacts(p, s)[0]), 0)
        p.model.shape_margin.fill_(0.06)
        self.assertEqual(len(contacts(p, s)[0]), 1)

    def test_dense_mesh_traversal(self):
        p, s = setup(flat_ground_mesh(256, 2, 1), (0.013, 0.017, 0.06))
        for _ in range(2):
            points, normals = contacts(p, s)
            self.assertLess(p.counts.numpy()[0], 0)  # Force the uncapped traversal path.
            np.testing.assert_allclose(points, [[0.013, 0.017, 0]], atol=1e-6)
            np.testing.assert_allclose(normals, [[0, 0, 1]], atol=1e-6)

    def test_thin_slab_support(self):
        for kind in ("sphere", "capsule", "box", "cylinder"):
            with self.subTest(kind=kind):
                p, s = setup(flat_ground_mesh(2, 3, 0.02), (0.013, 0.017, 0.095), kind)
                points, normals = contacts(p, s)
                self.assertGreaterEqual(len(points), 1)
                self.assertTrue(np.all(normals[:, 2] > 0.9), normals)
                if kind in ("box", "cylinder"):
                    self.assertGreaterEqual(np.linalg.matrix_rank(points[1:, :2] - points[0, :2], tol=0.001), 2)

    def test_rotated_extent_after_empty_query(self):
        # With the long axis horizontal the box clears the triangle. Rotating
        # about its center brings the end into contact without any translation.
        builder = newton.ModelBuilder()
        cfg = newton.ModelBuilder.ShapeConfig(gap=0.0)
        builder.add_shape_mesh(body=-1, mesh=triangle(), cfg=cfg, label="ground_mesh")
        body = builder.add_body(xform=pose(0.5, 0.5, 0.19))
        builder.add_shape_box(body=body, hx=0.2, hy=0.03, hz=0.03, cfg=cfg)
        model = builder.finalize()
        pipeline, state = TerrainCollision(model), model.state()
        self.assertEqual(len(contacts(pipeline, state)[0]), 0)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.pi / 2)
        state.body_q.assign(np.array([wp.transform(wp.vec3(0.5, 0.5, 0.19), rotation)], dtype=np.float32))
        points, normals = contacts(pipeline, state)
        self.assertGreater(len(points), 0)
        self.assertTrue(np.all(normals[:, 2] > 0.9))

    def test_rounded_wheel_plane_support(self):
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        ground = builder.add_ground_plane()
        body = builder.add_body()
        wheel = builder.add_shape_cylinder(body, radius=0.06, half_height=0.026, barrel_radius=0.026)
        model = builder.finalize()
        pipeline = HybridTerrainCollision(model, [ground], deterministic=True)
        self.assertIsNone(pipeline.newton)
        state, buffer = model.state(), pipeline.contacts()
        for tilt, count in ((0.0, 3), (0.5, 1), (np.pi / 2, 1)):
            support = 0.026 + 0.06 * np.sin(tilt)
            for spin in (0.0, 1.2):
                rotation = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), tilt) * wp.quat_from_axis_angle(
                    wp.vec3(0, 0, 1), spin
                )
                pose = wp.transform(wp.vec3(0, 0, support - 0.001), rotation)
                state.body_q.assign(np.array([pose], dtype=np.float32))
                pipeline.collide(state, buffer)
                self.assertEqual(int(buffer.rigid_contact_count.numpy()[0]), count)
                np.testing.assert_array_equal(buffer.rigid_contact_shape1.numpy()[:count], wheel)
                points = buffer.rigid_contact_point1.numpy()[:count] + buffer.rigid_contact_offset1.numpy()[:count]
                for point in points:
                    self.assertAlmostEqual(wp.transform_point(pose, wp.vec3(*point))[2], -0.001, places=5)

    def test_rounded_wheel_rolls_across_coplanar_triangle_edges(self):
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        cfg = newton.ModelBuilder.ShapeConfig(gap=0.004)
        builder.add_shape_mesh(
            body=-1, mesh=flat_ground_mesh(4, 1.0, 0.1), cfg=cfg, label="ground_mesh"
        )
        plane = builder.add_ground_plane(cfg=cfg)
        body = builder.add_body()
        builder.add_shape_cylinder(body, radius=0.06, half_height=0.026, barrel_radius=0.026, cfg=cfg)
        model = builder.finalize()
        mesh = TerrainCollision(model)
        flat = HybridTerrainCollision(model, [plane], deterministic=True)
        state, buffer = model.state(), flat.contacts()
        # The full model also contains the mesh. Compare only the plane rows
        # and keep the terrain BVH/cache active throughout the sweep.
        tilt = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), np.pi / 2)
        for y in (0.0, 0.035):
            for x in np.linspace(-0.18, 0.18, 37):
                spin = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(x / 0.086))
                wheel_pose = wp.transform(wp.vec3(x, y, 0.085), tilt * spin)
                state.body_q.assign(np.array([wheel_pose], dtype=np.float32))
                points, normals = contacts(mesh, state)
                flat.collide(state, buffer)
                contact_count = int(buffer.rigid_contact_count.numpy()[0])
                plane_rows = buffer.rigid_contact_shape0.numpy()[:contact_count] == plane
                self.assertEqual(len(points), 1, f"x={x:g}, y={y:g}, points={points}, normals={normals}")
                np.testing.assert_allclose(normals, [[0, 0, 1]], atol=1.0e-6)
                np.testing.assert_allclose(points, buffer.rigid_contact_point0.numpy()[:contact_count][plane_rows], atol=1.0e-6)

    def test_rounded_wheel_keeps_boundary_and_valley_contacts(self):
        lip = newton.Mesh(
            np.array([
                [0, 0, 0], [3, 0, 0], [3, 3, 0], [0, 3, 0], [0, 0, -1], [0, 3, -1],
            ], dtype=np.float32),
            np.array([0, 1, 2, 0, 2, 3, 0, 3, 5, 0, 5, 4], dtype=np.int32),
        )
        valley = newton.Mesh(
            np.array([
                [-1, -1, 0.3], [0, -1, 0], [1, -1, 0.3],
                [-1, 1, 0.3], [0, 1, 0], [1, 1, 0.3],
            ], dtype=np.float32),
            np.array([0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4], dtype=np.int32),
        )
        for name, mesh, position in (
            ("boundary", triangle(), (-0.04, 0.45, 0.075)),
            ("lip", lip, (-0.04, 0.45, 0.075)),
            ("valley", valley, (0, 0.12, 0.088)),
        ):
            with self.subTest(feature=name):
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                cfg = newton.ModelBuilder.ShapeConfig(gap=0.004)
                builder.add_shape_mesh(body=-1, mesh=mesh, cfg=cfg, label="ground_mesh")
                tilt = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), np.pi / 2)
                body = builder.add_body(xform=wp.transform(wp.vec3(*position), tilt))
                builder.add_shape_cylinder(body, radius=0.06, half_height=0.026, barrel_radius=0.026, cfg=cfg)
                model = builder.finalize()
                _, normals = contacts(TerrainCollision(model), model.state())
                self.assertTrue(np.any(normals[:, 0] < -0.2), normals)
                if mesh is valley:
                    self.assertTrue(np.any(normals[:, 0] > 0.2), normals)

    def test_barrel_widest_cross_section(self):
        # The ends clear the plane. The bulged middle touches it.
        builder = newton.ModelBuilder()
        cfg = newton.ModelBuilder.ShapeConfig(gap=0.0)
        builder.add_shape_mesh(body=-1, mesh=triangle(), cfg=cfg, label="ground_mesh")
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), np.pi / 2)
        body = builder.add_body(xform=wp.transform(wp.vec3(0.5, 0.5, 0.10), rotation))
        builder.add_shape_cylinder(body=body, radius=0.03, half_height=0.1, barrel_radius=0.1, cfg=cfg)
        model = builder.finalize()
        points, normals = contacts(TerrainCollision(model), model.state())
        self.assertGreater(len(points), 0)
        self.assertTrue(np.all(normals[:, 2] > 0.9))

    def test_ground_pose_scale_and_margin(self):
        # Reflect local X and rotate local Z to world -Y. The witness lies in
        # the scaled area beyond the original triangle, inside the margin shell.
        rotation = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), np.pi / 2)
        p, s = setup(
            triangle(),
            (1, 2.885, 4.2),
            ground_pose=wp.transform(wp.vec3(5, 3, 4), rotation),
            scale=(-2, 1, 1),
            margin=0.01,
        )
        points, normals = contacts(p, s)
        np.testing.assert_allclose(points, [[1, 3, 4.2]], atol=1e-5)
        np.testing.assert_allclose(normals, [[0, -1, 0]], atol=1e-5)
        c = p.contacts
        np.testing.assert_allclose(c.rigid_contact_margin1.numpy()[0], 0.11)
        np.testing.assert_allclose(c.rigid_contact_point1.numpy()[0], 0, atol=1e-5)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class CollisionPresetTests(unittest.TestCase):
    def test_terrain_material_and_newrl_cache_settings_reach_the_scene(self):
        from newrl.collision import NewrlCollisionConfig
        from newrl.commands.train import TrainConfig
        from newrl.tasks.locomotion.configs import AnymalLocoFlat
        from newrl.core.env import StatefulEnvironment
        from newrl.terrains import FlatMeshTerrainConfig
        from newrl.utils.config import resolve

        cfg = resolve(TrainConfig, [
            "task=AnymalLocoFlat", "algo=ppo", "task.collision=newrl", "task.collision.max_cached_faces=8",
            "task.collision.cache_skin=0.02",
        ])
        self.assertEqual((cfg.task.collision.max_cached_faces, cfg.task.collision.cache_skin), (8, 0.02))
        env = StatefulEnvironment(replace(AnymalLocoFlat(), num_envs=1,
                                      graph_capture=False,
                                      terrain=FlatMeshTerrainConfig(resolution=16, contact_stiffness=5.0e3, contact_damping=7.0),
                                      collision=NewrlCollisionConfig(max_cached_faces=8, cache_skin=0.02)))
        ke = env.model.shape_material_ke.numpy()
        kd = env.model.shape_material_kd.numpy()
        terrain = env.scene.terrain_shapes
        others = [index for index in range(len(ke)) if index not in terrain]
        self.assertTrue(np.allclose(ke[terrain], 5.0e3) and np.allclose(kd[terrain], 7.0))
        self.assertFalse(np.isclose(ke[others], 5.0e3).any())
        collider = env.collision.terrain_colliders[0]
        self.assertLessEqual(collider.faces.shape[0], 8)
        self.assertEqual(collider.cache_skin, 0.02)
        env.reset()
        action = torch.zeros(1, env.action_dim, device=env.device)
        from tensordict import TensorDict
        env.step_(TensorDict({"action": action}, [1]))["next"]

    def test_solver_contact_gap(self):
        from newrl.tasks.locomotion.configs import AnymalLocoFlat
        from newrl.core.env import StatefulEnvironment
        from newrl.solver_adapters import MujocoSimConfig, SteelSimConfig

        # MuJoCo only builds rows below the margin, so a narrow detection gap is applied to every shape.
        env = StatefulEnvironment(replace(AnymalLocoFlat(), num_envs=1, graph_capture=False))
        self.assertTrue(np.allclose(env.model.shape_gap.numpy(), MujocoSimConfig().contact_gap))
        # Steel consumes speculative contacts, so it keeps the asset gaps by default.
        steel = StatefulEnvironment(replace(AnymalLocoFlat(), num_envs=1, graph_capture=False, collision=NewtonCollisionConfig(), solver=SteelSimConfig()))
        self.assertGreater(float(steel.model.shape_gap.numpy().min()), MujocoSimConfig().contact_gap)
        with self.assertRaisesRegex(ValueError, "contact_gap"):
            StatefulEnvironment(replace(AnymalLocoFlat(), num_envs=1,
                                    graph_capture=False,
                                    solver=replace(MujocoSimConfig(), contact_gap=-1.0)))

    def test_steel_contact_row_options_reach_the_solver(self):
        from tensordict import TensorDict
        from newrl.commands.train import TrainConfig
        from newrl.tasks.locomotion.configs import AnymalLocoFlat
        from newrl.core.env import StatefulEnvironment
        from newrl.solver_adapters import SteelSimConfig
        from newrl.utils.config import resolve

        cfg = resolve(TrainConfig, [
            "task=AnymalLocoFlat", "algo=ppo", "task.solver=steel", "task.solver.contact_gap=0.015",
            "task.solver.contact_gap_gate=0.01", "task.solver.contact_friction_gap_max=0.0",
            "task.solver.contact_speculative_scale=0.5",
        ])
        env = StatefulEnvironment(replace(AnymalLocoFlat(), num_envs=1, graph_capture=False, collision=NewtonCollisionConfig(), solver=cfg.task.solver))
        steel = env._solver.solver
        self.assertEqual(
            (steel.contact_speculative_scale, steel.contact_gap_gate, steel.contact_friction_gap_max),
            (0.5, 0.01, 0.0),
        )
        self.assertTrue(np.allclose(env.model.shape_gap.numpy(), 0.015))
        env.reset()
        env.step_(TensorDict({"action": torch.zeros(1, env.action_dim, device=env.device)}, [1]))["next"]
        for bad in (
            {"contact_speculative_scale": -1.0}, {"contact_gap_gate": float("inf")},
            {"contact_friction_gap_max": float("nan")},
        ):
            with self.assertRaises(ValueError):
                SteelSimConfig(**bad)
