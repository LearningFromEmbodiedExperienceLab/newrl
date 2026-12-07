"""Hiking mesh geometry and route-following regressions."""

from dataclasses import replace
import unittest

import newton
import numpy as np
import torch

from newrl.collision import NewrlCollisionConfig
import warp as wp
from tensordict import TensorDict

from newrl.assets.objects import SphereConfig
from newrl.commands.train import TrainConfig
from newrl.tasks.hiking import AnymalHikingTrack
from newrl.env import StatefulEnvironment, StatelessEnvironment
from newrl.terrains import HikingTrackTerrainConfig, merge_meshes
from newrl.utils.config import dump, load, resolve


class HikingTrackTests(unittest.TestCase):
    def test_seeded_mesh_has_walkable_treads_and_riser_normals(self):
        cfg = HikingTrackTerrainConfig()
        a, b, c = (newton.ModelBuilder(up_axis=newton.Axis.Z) for _ in range(3))
        track = cfg.build(a)
        self.assertEqual(track, cfg.build(b))
        self.assertNotEqual(track, replace(cfg, seed=1).build(c))
        np.testing.assert_array_equal(a.shape_source[0].vertices, b.shape_source[0].vertices)
        np.testing.assert_array_equal(a.shape_source[0].indices, b.shape_source[0].indices)

        for uphill in (True, False):
            with self.subTest(uphill=uphill):
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                terrain = replace(
                    cfg, first_flight_uphill=uphill, stair_rise=(0.1, 0.1),
                    grade_amplitude=0.0, roughness=0.0, tread_roughness=0.0, tread_erosion=0.0,
                    riser_skew=0.0,
                    rock_count=0,
                ).build(builder)
                route = terrain.meta["hiking_track"]
                model = builder.finalize(device="cpu")
                x = route.riser_x[0]
                y = np.interp(x, route.x, route.center_y)
                half = np.interp(x, route.x, route.half_width)
                sign = 1.0 if uphill else -1.0
                z0, z1 = 0.0, sign * 0.1
                origins = wp.array(
                    [(x - sign * 0.1, y, (z0 + z1) / 2), (x + 0.1, y, 2.0),
                     (x, y + half + 0.25, 2.0), (x, y - half - 0.25, 2.0)],
                    dtype=wp.vec3, device="cpu",
                )
                directions = wp.array([(sign, 0, 0), *((0, 0, -1),) * 3], dtype=wp.vec3, device="cpu")
                distances = wp.empty(4, dtype=float, device="cpu")
                normals = wp.empty(4, dtype=wp.vec3, device="cpu")
                newton.intersect_ray(
                    model, ray_origins=origins, ray_directions=directions,
                    ray_worlds=wp.full(4, -1, dtype=wp.int32, device="cpu"),
                    out_dist=distances, out_normal=normals,
                )
                hits = distances.numpy()
                self.assertAlmostEqual(hits[0], 0.1, places=5)
                self.assertAlmostEqual(normals.numpy()[0, 0], -sign, places=5)
                self.assertAlmostEqual(2.0 - hits[1], z1, places=5)
                self.assertGreater(2.0 - hits[2], z1 + 0.3)
                self.assertLess(2.0 - hits[3], min(0.0, sign * 0.5) - 0.8)

    def test_corner_leads_to_eroded_descent_and_narrow_ledge(self):
        cfg = HikingTrackTerrainConfig(bends=0, rock_count=0)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        route = cfg.build(builder).meta["hiking_track"]
        index = route.x.index(route.corner_x)
        points = np.column_stack((route.x, route.center_y))
        legs = np.diff(points[index - 1:index + 2], axis=0)
        headings = np.degrees(np.arctan2(legs[:, 1], legs[:, 0]))
        self.assertAlmostEqual(headings[1] - headings[0], cfg.sharp_turn_degrees)
        start = route.riser_x[cfg.steps_per_flight]
        self.assertLess(route.corner_x, start)
        self.assertLess(route.riser_x[-1], route.ledge_range[0])
        stair = (points[:, 0] >= start) & (points[:, 0] <= route.riser_x[-1])
        outgoing = np.diff(points[stair], axis=0)
        np.testing.assert_allclose(outgoing[:, 1] / outgoing[:, 0], np.tan(np.radians(headings[1])))

        plain = newton.ModelBuilder(up_axis=newton.Axis.Z)
        uncut = replace(cfg, tread_erosion=0.0, ledge_narrowing=0.0).build(plain).meta["hiking_track"]
        center = np.mean(route.ledge_range)
        self.assertAlmostEqual(
            np.interp(center, route.x, route.half_width) / np.interp(center, uncut.x, uncut.half_width),
            1 - cfg.ledge_narrowing, places=5,
        )
        z = np.asarray(builder.shape_source[0].vertices).reshape(-1, 3)
        flat = np.asarray(plain.shape_source[0].vertices).reshape(-1, 3)
        treads = (z[:, 0] > start) & (z[:, 0] < route.riser_x[-1]) & (z[:, 2] > 0)
        self.assertGreater(np.max(flat[treads, 2] - z[treads, 2]), 0.025)
        station = min(range(len(route.x)), key=lambda i: abs(route.x[i] - center))
        ring = z[np.isclose(z[:, 0], route.x[station], atol=1e-6, rtol=0.0)]
        y, half = route.center_y[station], route.half_width[station]
        left = ring[np.isclose(ring[:, 1], y + half), 2].min()
        right = ring[np.isclose(ring[:, 1], y - half), 2].max()
        self.assertGreater(left - right, 0.12)

    def test_rough_surface_fork_and_obstacles(self):
        cfg = HikingTrackTerrainConfig()
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        built = cfg.build(builder)
        route = built.meta["hiking_track"]
        mesh = builder.shape_source[0]
        triangles = mesh.vertices.reshape(-1, 3)[mesh.indices.reshape(-1, 3)]
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        self.assertTrue((np.linalg.norm(normal, axis=1) > 0).all())
        self.assertEqual(builder.shape_label, ["hiking_track"])
        self.assertEqual(builder.shape_type, [newton.GeoType.MESH])

        model = builder.finalize(device="cpu")
        middle = int(np.argmax(route.half_gap))
        x = route.x[middle]
        fork = np.flatnonzero(route.half_gap)
        # Raycast at both ends of the island, across both branches, and at
        # two points on one tread to verify the generator actually tilts it.
        before, after = int(fork[0]) - 1, int(fork[-1]) + 1
        a, b = route.riser_x[:2]
        tread = (a + b) / 2
        center = np.interp(tread, route.x, route.center_y)
        half = np.interp(tread, route.x, route.half_width)
        positions = [
            (route.x[before], route.center_y[before]), (route.x[after], route.center_y[after]),
            (x, route.route_y[0][middle]), (x, route.route_y[1][middle]), (x, route.center_y[middle]),
            (tread, center - half * 0.7), (tread, center + half * 0.7),
        ]
        ground_x = (cfg.landing_length + route.riser_x[0]) / 2
        ground_y = np.interp(ground_x, route.x, route.center_y)
        positions.extend(((ground_x, ground_y - 0.12), (ground_x, ground_y + 0.12)))
        obstacle_start = len(positions)
        positions.extend(built.meta["obstacles"])
        count = len(positions)
        distances = wp.empty(count, dtype=float, device="cpu")
        shapes = wp.empty(count, dtype=wp.int32, device="cpu")
        newton.intersect_ray(
            model,
            ray_origins=wp.array([(px, py, 3.0) for px, py in positions], dtype=wp.vec3, device="cpu"),
            ray_directions=wp.full(count, wp.vec3(0, 0, -1), dtype=wp.vec3, device="cpu"),
            ray_worlds=wp.full(count, -1, dtype=wp.int32, device="cpu"),
            out_dist=distances, out_shape_id=shapes,
        )
        self.assertTrue((distances.numpy() > 0).all())
        heights = 3.0 - distances.numpy()
        self.assertGreater(heights[4], max(heights[2:4]) + 0.4)
        self.assertNotAlmostEqual(heights[5], heights[6], places=3)
        self.assertNotAlmostEqual(heights[7], heights[8], places=3)
        self.assertTrue((shapes.numpy()[obstacle_start:] == 0).all())

    def test_presets_round_trip(self):
        cfg = resolve(TrainConfig, [
            "task=AnymalHikingTrack", "task.terrain=hiking_track",
            "task.terrain.first_flight_uphill=false", "algo=ppo",
        ])
        loaded = load(dump(cfg.task))
        self.assertEqual(loaded.terrain, cfg.task.terrain)
        self.assertFalse(loaded.terrain.first_flight_uphill)
        self.assertEqual(loaded.mdp, cfg.task.mdp)

    def test_spawn_anchors_cover_the_course_and_both_branches(self):
        cfg = HikingTrackTerrainConfig()
        terrain = cfg.build(newton.ModelBuilder(up_axis=newton.Axis.Z))
        track = terrain.meta["hiking_track"]
        anchors = np.asarray(terrain.spawn_locations)
        np.testing.assert_allclose(anchors[0], (cfg.landing_length / 2, 0, 0))
        self.assertTrue((np.diff(anchors[:, 0]) >= 0).all())
        self.assertGreater(anchors[-1, 0], 0.85 * cfg.length)
        self.assertEqual(set(track.spawn_branches), {-1, 0, 1})
        self.assertEqual(len(track.spawn_headings), len(anchors))
        explicit = replace(cfg, spawn_locations=tuple(map(tuple, anchors[[0, -1]])))
        self.assertEqual(explicit.build(newton.ModelBuilder()).spawn_locations, explicit.spawn_locations)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_newton_contacts_support_a_sphere_on_a_tread(self):
        terrain = HikingTrackTerrainConfig(
            first_flight_uphill=False, stair_rise=(0.1, 0.1), roughness=0.0,
            grade_amplitude=0.0, tread_roughness=0.0, rock_count=0,
        )
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        route = terrain.build(builder).meta["hiking_track"]
        x = (route.riser_x[0] + route.riser_x[1]) / 2
        y = float(np.interp(x, route.x, route.center_y))
        ground = -0.1
        radius = 0.08
        cfg = replace(AnymalHikingTrack(), num_envs=1,
                  terrain=terrain,
                  objects={"sphere": SphereConfig(radius=radius, position=(x, y, ground + 0.3))},
                  output_physical_fields=(("sphere", "body_pose_w"),))
        cfg.mdp = replace(cfg.mdp, spawn_index=0)
        env = StatefulEnvironment(cfg)
        env.reset()
        inputs = TensorDict({"action": torch.zeros((1, env.action_dim), device=env.device)}, [1])
        for _ in range(40):
            transition = env.step_(inputs)["next"]
        height = transition["physical_state", "sphere", "body_pose_w"][0, 0, 2].item()
        self.assertAlmostEqual(height, ground + radius, delta=0.02)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_descending_tread_progress_edges_and_finish(self):
        cfg = replace(AnymalHikingTrack(), num_envs=3,
                  terrain=HikingTrackTerrainConfig(first_flight_uphill=False))
        cfg.mdp = replace(cfg.mdp, spawn_index=0)
        env = StatefulEnvironment(cfg)
        env.reset()
        route = env.scene.terrain.meta["hiking_track"]
        _, state = env.snapshot()
        action = state["action_history"][:, -1]
        terms = env.mdp
        pose = torch.zeros((3, 1, 7), device=env.device)
        pose[..., 6] = 1
        x = route.riser_x[-1] + 0.25
        ground = -0.5
        pose[:, 0, 0] = pose.new_tensor((x, x, route.finish_x + 0.05))
        center = np.interp(x, route.x, route.center_y)
        finish_y = np.interp(route.finish_x + 0.05, route.x, route.center_y)
        pose[:, 0, 1] = pose.new_tensor((center, center + cfg.terrain.width[1], finish_y))
        pose[:, 0, 2] = ground + 0.45
        # Supply the remaining configured proprioceptive fields from a live scene read.
        with env._stream():
            snapshot = env.scene.read(env.state, env.observables)
        physical = snapshot.clone()
        physical["robot", "body_pose_w"][:, terms._body_index] = pose[:, 0]
        physical["trail_clearance", "height"].fill_(-0.45)
        physical["trail_clearance", "valid"].fill_(True)
        successor, transition = terms.step(physical, state, action)
        self.assertEqual(transition["termination_terms", "fall_or_off_trail"].flatten().tolist(), [False, True, False])
        self.assertEqual(transition["termination_terms", "finish"].flatten().tolist(), [False, False, True])
        self.assertTrue(torch.all(successor["track_progress"] > state["track_progress"]))
        self.assertTrue(torch.all(transition["reward", "tracking"][:, 0] > 0))

        physical["trail_clearance", "height"][0] = -0.1
        _, transition = terms.step(physical, state, action)
        self.assertTrue(transition["termination_terms", "fall_or_off_trail"][0].item())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_branch_choice_controls_goals_and_survives_partial_reset(self):
        cfg = replace(AnymalHikingTrack(), num_envs=2)
        cfg.mdp = replace(cfg.mdp, spawn_index=0)
        env = StatefulEnvironment(cfg)
        env.reset()
        _, state = env.snapshot()
        self.assertEqual(state["track_branch"].flatten().tolist(), [0, 1])
        route = env.scene.terrain.meta["hiking_track"]
        mid = int(np.argmax(route.half_gap))
        with env._stream():
            physical = env.scene.read(env.state, env.observables).clone()
        pose = physical["robot", "body_pose_w"][:, env.mdp._body_index]
        corner = route.x.index(route.corner_x)
        pose[:, 0] = route.x[corner]
        pose[:, 1] = route.center_y[corner]
        physical["trail_clearance", "height"].fill_(-0.45)
        physical["trail_clearance", "valid"].fill_(True)
        turning, _ = env.mdp.step(physical, state, state["action_history"][:, -1])
        self.assertFalse(turning["track_failed"].any())
        self.assertTrue((turning["track_goal"][:, 1] > 0.2).all())
        pose[:, 0] = route.x[mid]
        pose[:, 1] = route.route_y[0][mid]
        successor, _ = env.mdp.step(physical, state, state["action_history"][:, -1])
        self.assertEqual(successor["track_failed"].flatten().tolist(), [False, True])
        self.assertGreater((successor["track_goal"][0, 1] - successor["track_goal"][1, 1]).item(), 1.0)
        env.reset(torch.tensor([0], device=env.device))
        _, reset = env.snapshot()
        self.assertEqual(reset["track_branch"].flatten().tolist(), [1, 1])
        torch.testing.assert_close(reset[1], state[1])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_scan_rollout_and_selective_reset_replay(self):
        cfg = replace(AnymalHikingTrack(), num_envs=2,
                  output_physical_fields=(("trail_scan", "height"), ("trail_scan", "valid")))
        cfg.mdp = replace(cfg.mdp, spawn_index=0)
        env = StatelessEnvironment(cfg)
        sim, mdp, initial = env.reset()
        height = initial["physical_state", "trail_scan", "height"]
        valid = initial["physical_state", "trail_scan", "valid"]
        self.assertTrue(valid.any())
        self.assertGreater((height[valid].max() - height[valid].min()).item(), 1.0)
        action = TensorDict({"action": torch.zeros_like(mdp["action_history"][:, -1])}, [2])
        a = env.step(sim, mdp, action)
        b = env.step(sim, mdp, action)
        for actual, expected in zip(a, b, strict=True):
            torch.testing.assert_close(actual, expected)
        _, partial, _ = env.reset(a[0], a[1], env_ids=torch.tensor([0], device=env.device))
        # Per-episode streams advance on reset; everything else is the first reset's state.
        advancing = ("track_branch", "noise_key")
        torch.testing.assert_close(partial[0].exclude(*advancing), mdp[0].exclude(*advancing))
        self.assertEqual(partial["track_branch"][0].item(), 1)
        self.assertNotEqual(partial["noise_key"][0].item(), mdp["noise_key"][0].item())
        torch.testing.assert_close(partial[1], a[1][1])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_random_spawns_preserve_pose_branch_and_rng_on_partial_reset(self):
        env = StatelessEnvironment(replace(AnymalHikingTrack(), num_envs=32))
        sim, mdp, initial = env.reset()
        self.assertGreater(mdp["spawn_index"].unique().numel(), 10)
        self.assertFalse(mdp["track_failed"].any())
        robot = env.scene.entities["robot"]
        spawn = mdp["spawn_index"].squeeze(-1)
        anchors = env.scene.spawn_locations[spawn]
        nominal = wp.to_torch(env.model.joint_q)[robot.root_q_indices]
        root = sim["joint_q"].flatten()[robot.root_q_indices]
        torch.testing.assert_close(root[:, :3], nominal[:, :3] + anchors)
        route = env.scene.terrain.meta["hiking_track"]
        branch_at_spawn = spawn.new_tensor(route.spawn_branches)[spawn]
        self.assertEqual(set(branch_at_spawn.tolist()), {-1, 0, 1})
        fixed = branch_at_spawn >= 0
        torch.testing.assert_close(mdp["track_branch"][fixed, 0], branch_at_spawn[fixed])

        ids = torch.arange(0, env.num_envs, 2, device=env.device)
        result = env.reset(sim, mdp, env_ids=ids)
        replay = env.reset(sim, mdp, env_ids=ids)
        for actual, expected in zip(result, replay, strict=True):
            torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(result[0][1::2], sim[1::2])
        torch.testing.assert_close(result[1][1::2], mdp[1::2])
        self.assertTrue((result[1]["spawn_rng"][ids] != mdp["spawn_rng"][ids]).all())

    def test_merge_meshes_concatenates_world_space_triangles(self):
        ground = newton.Mesh(
            np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0]], dtype=np.float32),
            np.array([0, 1, 2], dtype=np.int32), compute_inertia=False,
        )
        rock = newton.Mesh(
            np.array([[0.4, 0.4, 0], [0.7, 0.4, 0], [0.55, 0.7, 0], [0.55, 0.5, 0.2]], dtype=np.float32),
            np.array([0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2], dtype=np.int32), compute_inertia=False,
        )
        merged = merge_meshes(ground, rock)
        self.assertEqual(len(merged.vertices), 7)
        self.assertEqual(len(merged.indices), 15)
        np.testing.assert_array_equal(merged.vertices[:3], ground.vertices)
        np.testing.assert_array_equal(np.asarray(merged.indices)[-3:], [4, 6, 5])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_merged_track_uses_only_terrain_collision(self):
        env = StatefulEnvironment(replace(AnymalHikingTrack(), num_envs=1, collision=NewrlCollisionConfig()))
        self.assertEqual(len(env.collision.terrain_colliders), 1)
        ground = env.collision.terrain_colliders[0].ground
        if env.collision.newton is not None:
            pairs = env.collision.newton.shape_pairs_filtered.numpy()
            self.assertFalse(np.isin(pairs, ground).any())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_height_map_refresh_survives_partial_reset(self):
        cfg = replace(AnymalHikingTrack(), num_envs=2,
                  output_physical_fields=(("trail_scan", "height"), ("trail_scan", "valid")))
        cfg.sensors["trail_scan"] = replace(cfg.sensors["trail_scan"], update_every=3, rows=3, cols=3)
        cfg.mdp = replace(cfg.mdp, spawn_index=0)
        env = StatelessEnvironment(cfg)
        action = TensorDict({"action": torch.zeros((2, env.action_dim), device=env.device)}, [2])
        sim, mdp, initial = env.reset()
        height_key = ("physical_state", "trail_scan", "height")
        self.assertTrue(initial[height_key].isfinite().all())

        for _ in range(2):
            sim, mdp, held = env.step(sim, mdp, action)
            torch.testing.assert_close(held[height_key], initial[height_key], atol=0, rtol=0)

        indices = torch.tensor([0], device=env.device)
        sim, mdp, partial = env.reset(sim, mdp, env_ids=indices)
        torch.testing.assert_close(partial[height_key][1], held[height_key][1], atol=0, rtol=0)

        later_sim, later_mdp, refreshed = env.step(sim, mdp, action)
        torch.testing.assert_close(refreshed[height_key][0], partial[height_key][0], atol=0, rtol=0)
        self.assertFalse(torch.equal(refreshed[height_key][1], held[height_key][1]))

        env.step(later_sim, later_mdp, action)
        _, _, replayed = env.step(sim, mdp, action)
        torch.testing.assert_close(replayed[height_key], refreshed[height_key], atol=0, rtol=0)
