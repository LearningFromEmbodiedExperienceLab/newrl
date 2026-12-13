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
        self.assertEqual(task.mdp, baseline.mdp)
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
            walls = np.isclose(high[:, 2], 0.9) & (centers == y) & (low[:, 0] > x) & (low[:, 0] < x + 8)
            np.testing.assert_allclose(low[walls, 0] - x, [first, last], atol=3e-6)
            np.testing.assert_allclose(high[walls, 1] - low[walls, 1], width, atol=1e-6)
            self.assertEqual(np.sign(low[walls, 1] + high[walls, 1] - 2*y).tolist(), [-side, side])
        self.assertGreater(terrain.meta["gates"][-1][3], 1.5)
        other = replace(config, seed=5).build(newton.ModelBuilder())
        self.assertNotEqual(terrain.meta["gates"], other.meta["gates"])

    def test_bridge_bend_and_overhang_clearance(self):
        config = AS2LocoParkourRoutes().terrain
        terrain = config.build(newton.ModelBuilder())
        boxes = np.asarray(terrain.mesh.vertices).reshape(-1, 8, 3)
        self.assertEqual(config.courses, ("stairs", "gaps", "stones", "bridge", "overhang"))
        for level in (0, 7):
            def local_boxes(course):
                index = level * len(config.courses) + config.courses.index(course)
                relative = boxes - terrain.spawn_locations[index]
                centers = relative.mean(1)
                return relative[(abs(centers[:, 1]) < 1.5) & (abs(centers[:, 0] - 4.25) < 1)]

            spans = local_boxes("bridge")
            self.assertEqual(len(spans), 2)
            # The two long deck edges have opposite slopes.
            edges = spans[:, 1] - spans[:, 0]
            self.assertLess(edges[0, 1] * edges[1, 1], 0)
            widths = np.linalg.norm(spans[:, 3] - spans[:, 0], axis=1)
            np.testing.assert_allclose(widths, 1.0 if level == 0 else 0.52, atol=2e-6)
            self.assertGreater(spans[0, :, 0].max(), spans[1, :, 0].min())
            roof, = local_boxes("overhang")
            self.assertAlmostEqual(roof[:, 2].min(), 0.50 if level == 0 else 0.37, places=6)
            np.testing.assert_allclose(np.ptp(roof, axis=0), [1 + 0.75 * level / 7, 3, 0.55], atol=3e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_balanced_reset(self):
        task = replace(AS2LocoParkourRoutes(), num_envs=40, compile_mdp=False)
        task.mdp.curriculum = False
        env = StatefulEnvironment(task)
        obs = env.reset()
        self.assertEqual(obs["observation", "extero"].shape, (40, 2, 31, 31))
        torch.testing.assert_close(env.mdp_state["origin"], env.scene.spawn_locations[:, :2])
        before = env.mdp_state.clone()
        env.reset_masked(torch.arange(40, device=env.device) % 2 == 0)
        torch.testing.assert_close(env.mdp_state[1::2], before[1::2], atol=0, rtol=0)
