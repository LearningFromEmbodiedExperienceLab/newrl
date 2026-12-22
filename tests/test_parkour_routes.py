"""Geometry, isolation and perception for the AS2 route preset."""

import unittest
from dataclasses import replace

import newton
import numpy as np
import torch

from newrl.core.env import StatefulEnvironment
from newrl.tasks.locomotion.configs import AS2LocoParkour, AS2LocoParkourDiverse, AS2LocoParkourRoutes
from newrl.terrains.parkour import ParkourTerrainConfig
from newrl.utils.config import dump, load


class ParkourRouteTests(unittest.TestCase):
    def test_isolated_preset(self):
        task = AS2LocoParkourRoutes(foot_positions=True)
        self.assertEqual(load(dump(task)), task)
        baseline = AS2LocoParkourDiverse(foot_positions=True)
        self.assertEqual(task.mdp.hold_steps, 1200)
        self.assertEqual(task.mdp.truncations["timeout"].steps, 1200)
        self.assertEqual(baseline.mdp.hold_steps, 750)
        self.assertEqual(baseline.terrain, ParkourTerrainConfig(length=8, width=3))
        self.assertEqual(AS2LocoParkour().terrain, ParkourTerrainConfig())
        for cfg in (baseline, AS2LocoParkour()):
            scan = cfg.sensors["terrain_scan"]
            self.assertEqual((scan.rows, scan.cols, scan.forward_offset), (21, 15, 0.4))

    def test_geometry_and_reflection(self):
        config = AS2LocoParkourRoutes().terrain
        terrain = config.build(newton.ModelBuilder())
        mirror = replace(config, mirrored=True).build(newton.ModelBuilder())
        self.assertEqual(len(terrain.spawn_locations), config.levels * len(config.courses))
        self.assertEqual(terrain.spawn_locations, mirror.spawn_locations)
        def boxes(t):
            points = np.asarray(t.mesh.vertices).reshape(-1, 8, 3)
            return points.min(1), points.max(1)

        low, high = boxes(terrain)
        reflected_low, reflected_high = boxes(mirror)
        np.testing.assert_allclose(low[:, ::2], reflected_low[:, ::2], atol=1e-6)
        np.testing.assert_array_equal(high[:, ::2], reflected_high[:, ::2])
        centers = ((low[:, 1] + high[:, 1]) / 8).round() * 4
        np.testing.assert_allclose(low[:, 1] + reflected_high[:, 1], 2 * centers, atol=1e-6)
        for anchor, gate in zip(terrain.spawn_locations, terrain.meta["gates"], strict=True):
            x, y, _ = anchor
            first, last, side, width = gate
            walls = np.isclose(high[:, 2], 0.9) & np.isclose(low[:, 2], 0) & (centers == y) & (low[:, 0] > x) & (low[:, 0] < x + terrain.meta["finish"])
            np.testing.assert_allclose(low[walls, 0] - x, [first, last], atol=5e-6)
            np.testing.assert_allclose(high[walls, 1] - low[walls, 1], width, atol=np.spacing(np.float32(abs(y) + 2)))
            self.assertEqual(np.sign(low[walls, 1] + high[walls, 1] - 2*y).tolist(), [-side, side])
        self.assertGreater(terrain.meta["gates"][-1][3], 1.5)
        other = replace(config, seed=5).build(newton.ModelBuilder())
        self.assertNotEqual(terrain.meta["gates"], other.meta["gates"])

    def test_bridge_bend_and_overhang_clearance(self):
        config = AS2LocoParkourRoutes().terrain
        terrain = config.build(newton.ModelBuilder())
        boxes = np.asarray(terrain.mesh.vertices).reshape(-1, 8, 3)
        self.assertEqual(config.courses, ("stairs", "gaps", "stones", "bridge", "overhang", "platform_gap", "corridor",
                                          "precision_stones", "irregular_stones", "pallet_climb",
                                          "obstacle_platforms", "debris", "medley"))
        for level in (0, 7):
            def local_boxes(course):
                index = level * len(config.courses) + config.courses.index(course)
                relative = boxes - terrain.spawn_locations[index]
                centers = relative.mean(1)
                return relative[(abs(centers[:, 1]) < 1.5) & (abs(centers[:, 0] - 6.25) < 3.25)]

            spans = local_boxes("bridge")
            self.assertEqual(len(spans), 3)
            self.assertEqual(terrain.meta["finish"], 12)
            stairs = local_boxes("stairs")
            self.assertEqual(len(stairs), 15)
            self.assertAlmostEqual(np.ptp(stairs[:, :, 0]), 6.5, places=5)
            heights = stairs[:, 4, 2]
            self.assertTrue(np.all(np.diff(heights[:8]) > 0))
            self.assertTrue(np.all(np.diff(heights[7:]) < 0))
            banks = local_boxes("platform_gap")
            self.assertEqual(len(banks), 2)
            np.testing.assert_allclose(banks[:, 4, 2], 0.06 if level == 0 else 0.30)
            self.assertAlmostEqual(banks[1, :, 0].min() - banks[0, :, 0].max(),
                                   0.10 if level == 0 else 0.65, places=5)
            corridor = local_boxes("corridor")
            walls = corridor[corridor[:, 4, 2] > 1]
            self.assertEqual(len(walls), 6)
            self.assertEqual(len(corridor), 9)
            # Consecutive wall centerlines intersect inside both wall segments.
            for a, b in zip(walls[:4], walls[2:], strict=True):
                start_a, end_a = a[[0, 3]].mean(0), a[[1, 2]].mean(0)
                start_b, end_b = b[[0, 3]].mean(0), b[[1, 2]].mean(0)
                matrix = np.column_stack((end_a - start_a, start_b - end_b))
                intersection = np.linalg.solve(matrix[:2], (start_b - start_a)[:2])
                self.assertTrue(((intersection > 0) & (intersection < 1)).all())
            slopes = walls[:, 1, 1] - walls[:, 0, 1]
            self.assertTrue(np.all(slopes[2:] * slopes[:-2] < 0))
            # Adjacent bridge spans turn in opposite directions.
            edges = spans[:, 1] - spans[:, 0]
            self.assertLess(edges[0, 1] * edges[1, 1], 0)
            self.assertLess(edges[1, 1] * edges[2, 1], 0)
            if level:
                self.assertGreater(edges[0, 2], 0.32)
                self.assertLess(edges[2, 2], -0.32)
            else:
                np.testing.assert_allclose(edges[:, 2], 0)
            widths = np.linalg.norm(spans[:, 3] - spans[:, 0], axis=1)
            np.testing.assert_allclose(widths, 1.0 if level == 0 else 0.52, atol=2e-6)
            self.assertGreater(spans[0, :, 0].max(), spans[1, :, 0].min())
            floor, roof = local_boxes("overhang")
            self.assertAlmostEqual(roof[:, 2].min(), 0.50 if level == 0 else 0.37, places=6)
            self.assertGreater(np.ptp(roof[:, 0]), 5.49)
            np.testing.assert_allclose(np.ptp(roof, axis=0)[1:], [3, 0.55], atol=3e-6)

    def test_new_obstacles(self):
        config = replace(AS2LocoParkourRoutes().terrain, levels=2)
        for seed in (0, 42):
            terrain = replace(config, seed=seed).build(newton.ModelBuilder())
            boxes = np.asarray(terrain.mesh.vertices).reshape(-1, 8, 3)
            for level in (0, 1):
                def section(course):
                    index = level * len(config.courses) + config.courses.index(course)
                    local = boxes - terrain.spawn_locations[index]
                    centers = local.mean(1)
                    return local[(abs(centers[:, 1]) < 1.5) & (abs(centers[:, 0] - 6.25) < 3.25)]

                stones = section("irregular_stones")
                self.assertGreaterEqual(len(stones), 34)
                self.assertEqual(np.ptp(stones[:, 4, 2]) > 0, bool(level))
                pallets = section("pallet_climb")
                self.assertEqual(len(pallets), 38)
                self.assertAlmostEqual(pallets[:, :, 2].max(), .75 if level else .175)
                platforms = section("obstacle_platforms")
                self.assertEqual(len(platforms), 12)
                self.assertTrue((platforms[1::3, 4, 2] > 1.).all())
                debris = section("debris")
                self.assertEqual(len(debris), 31)
                self.assertEqual(np.ptp(debris[1:, 4:, 2], axis=1).max() > 0, bool(level))
                medley = section("medley")
                self.assertEqual(len(medley), 25)
                ramp = medley[19, 4:]
                np.testing.assert_allclose(ramp[:, 0], [7.2, 8.6, 8.6, 7.2], atol=2e-6)
                rise = .52 if level else .10
                np.testing.assert_allclose(ramp[:, 2], [rise, 0., 0., rise], atol=1e-6)

    def test_single_route_keeps_one_exact_pair(self):
        for seed in (42, 43):
            terrain = replace(AS2LocoParkourRoutes().terrain, seed=seed, levels=2)
            both = terrain.build(newton.ModelBuilder()).meta["footholds"]
            single = replace(terrain, single_route=True).build(newton.ModelBuilder()).meta["footholds"]
            expected = np.asarray(both).reshape(2, 26, 2, 2, 4)[:, :, seed % 2]
            np.testing.assert_array_equal(np.asarray(single).reshape(2, 26, 2, 4), expected)

    def test_precision_stones(self):
        config = AS2LocoParkourRoutes().terrain
        for seed in (0, 42):
            terrain = replace(config, seed=seed).build(newton.ModelBuilder())
            boxes = np.asarray(terrain.mesh.vertices).reshape(-1, 8, 3)
            for level in range(config.levels):
                index = level * len(config.courses) + config.courses.index("precision_stones")
                relative = boxes - terrain.spawn_locations[index]
                centers = relative.mean(1)
                pads = relative[(abs(centers[:, 1]) < 1.5) & (abs(centers[:, 0] - 6.25) < 3.25)]
                self.assertEqual(len(pads), 104)
                sizes = np.ptp(pads, axis=1)
                difficulty = level / (config.levels - 1)
                np.testing.assert_allclose(sizes[:, :2], 0.238 - 0.156 * difficulty, atol=8e-6)
                np.testing.assert_allclose(sizes[:, 2], 0.06, atol=1e-6)
                if level == config.levels - 1:
                    # At full difficulty two feet cannot fit even along the diagonal.
                    self.assertTrue((np.linalg.norm(sizes[:, :2] - 0.056, axis=1) < 0.056).all())
                tops = pads[:, :, 2].max(1)
                self.assertLessEqual(abs(tops).max(), 0.05 * difficulty + 1e-6)
                if level:
                    self.assertGreater(np.ptp(tops), 0.05 * difficulty)
                else:
                    np.testing.assert_array_equal(tops, 0.)
                xy = pads.mean(1).reshape(26, 4, 3)
                lateral = xy[:, :, 1]
                spacing = abs(np.diff(lateral, axis=1))
                self.assertTrue((spacing > sizes[0, 1]).all())
                self.assertTrue((spacing[:, ::2] <= 0.32).all())
                # Check both forks open and close, with no continuous straight track.
                self.assertTrue((spacing[[0, 12, 13, 25], 1] <= 0.32).all())
                self.assertTrue((spacing[[6, 19], 1] > 0.37 + 0.48 * difficulty).all())
                for fork in np.split(lateral, 2):
                    self.assertTrue((np.ptp(fork, axis=0) > 0.05 + 0.24 * difficulty).all())
                self.assertLess(abs(lateral).max() + sizes[0, 1] / 2, 1.5)
                pitch = np.diff(xy[:, :, 0], axis=0)
                self.assertGreater(pitch.std(), 0.001)
                self.assertGreater(pitch.min(), sizes[0, 0])
                self.assertTrue(((pitch > 0.19) & (pitch < 0.31)).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_balanced_reset(self):
        task = AS2LocoParkourRoutes()
        worlds = task.terrain.levels * len(task.terrain.courses)
        task = replace(task, num_envs=worlds, compile_mdp=False)
        task.mdp.curriculum = False
        env = StatefulEnvironment(task)
        obs = env.reset()
        self.assertEqual(obs["observation", "extero"].shape, (worlds, 2, 31, 31))
        torch.testing.assert_close(env.mdp_state["origin"], env.scene.spawn_locations[:, :2])
        before = env.mdp_state.clone()
        env.reset_masked(torch.arange(worlds, device=env.device) % 2 == 0)
        torch.testing.assert_close(env.mdp_state[1::2], before[1::2], atol=0, rtol=0)
