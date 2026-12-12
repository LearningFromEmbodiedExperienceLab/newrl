import unittest
from dataclasses import replace

import newton
import numpy as np
import torch

from newrl.commands.train import TrainConfig
from newrl.core.env import StatelessEnvironment
from newrl.tasks.drive import SpotArmOffice
from newrl.terrains import OfficeTerrainConfig
from newrl.utils.config import cs, dump, load, resolve
from tests.helpers import zero_action


class OfficeTests(unittest.TestCase):
    def test_office_preset_and_static_mesh(self):
        task = resolve(
            TrainConfig,
            [
                "task=SpotArmOffice",
                "task.terrain.length=32",
                "algo=ppo",
            ],
        ).task
        self.assertEqual(task.terrain, replace(cs.get("terrain", "office"), length=32))
        self.assertEqual(load(dump(task)).terrain, task.terrain)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        terrain = task.terrain.build(builder)
        self.assertEqual(builder.shape_type, [newton.GeoType.MESH])
        self.assertEqual(builder.shape_body, [-1])
        self.assertEqual(
            terrain.meta["office"].spawn_locations, terrain.spawn_locations
        )
        self.assertEqual({p[2] for p in terrain.spawn_locations}, {0, 3.2})
        mesh = task.terrain.layout().mesh()
        np.testing.assert_array_equal(terrain.mesh.vertices, mesh.vertices)
        np.testing.assert_array_equal(terrain.mesh.indices, mesh.indices)

    def test_workstation_spacing_and_clear_routes(self):
        layout = OfficeTerrainConfig().layout()
        for floor, z in enumerate(layout.floors):
            stations = [s for s in layout.workstations if s.floor == floor]
            self.assertEqual(len(stations), 20)
            self.assertEqual({s.variant for s in stations}, {"wide", "dual", "laptop"})
            for i, station in enumerate(stations):
                x, y, _ = station.center
                for part in station.parts:
                    self.assertEqual(part.floor, floor)
                    self.assertGreaterEqual(part.low[2], z)
                    self.assertLess(part.high[2], z + 1.4)
                    for axis, half in enumerate((0.85, 0.75)):
                        self.assertGreaterEqual(
                            part.low[axis], station.center[axis] - half - 1e-6
                        )
                        self.assertLessEqual(
                            part.high[axis], station.center[axis] + half + 1e-6
                        )
                for other in stations[:i]:
                    a, b, _ = other.center
                    self.assertGreaterEqual(
                        max(abs(a - x) - 1.7, abs(b - y) - 1.5), 2.0
                    )
                for a, b, level in layout.spawn_locations:
                    if level == z:
                        self.assertGreaterEqual(
                            max(abs(a - x) - 0.85, abs(b - y) - 0.75), 1.1
                        )
                for well in layout.stairwells:
                    a, b, _ = well.exit if floor else well.entrance
                    self.assertTrue(abs(x - a) >= 2.85 or abs(y - b) >= 2.5)

    def test_furniture_respects_overrides(self):
        cfg = OfficeTerrainConfig()
        empty = replace(cfg, workstations=False).layout()
        self.assertFalse(empty.workstations)
        station = cfg.layout().workstations[0]
        custom = replace(cfg, spawn_locations=(station.center,)).layout()
        self.assertNotIn(station, custom.workstations)
        self.assertIn(
            (*station.center[:2], cfg.floor_height),
            [s.center for s in custom.workstations],
        )
        self.assertLess(
            len(replace(cfg, workstation_spacing=5).layout().workstations), 40
        )

    def test_switchbacks_and_openings(self):
        cfg = OfficeTerrainConfig(stair_steps_per_flight=8, floor_height=3.0)
        layout = cfg.layout()
        self.assertEqual(len(layout.stairwells), 2)
        for well in layout.stairwells:
            steps = sorted(
                (
                    part
                    for part in layout.parts
                    if part.well == well.name and part.kind in ("step", "landing")
                ),
                key=lambda part: part.high[2],
            )
            path = [well.entrance[2], *(part.high[2] for part in steps), well.exit[2]]
            np.testing.assert_allclose(np.diff(path), cfg.floor_height / 16)
            self.assertEqual(steps[7].kind, "landing")
            for part in steps:
                for slab in layout.parts:
                    if slab.kind == "slab" and slab.floor == 1:
                        self.assertTrue(
                            any(
                                slab.high[i] <= part.low[i]
                                or slab.low[i] >= part.high[i]
                                for i in (0, 1)
                            )
                        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_office_spawn_replay_and_selective_reset(self):
        cfg = replace(
            SpotArmOffice(),
            num_envs=8,
            output_physical_fields=(("robot", "body_pose_w"),),
        )
        env = StatelessEnvironment(cfg)
        sim, mdp, output = env.reset()
        height = mdp["spawn_height"]
        self.assertEqual(len(height.unique()), 2)
        base_z = output["physical_state", "robot", "body_pose_w"][:, 0, 2:3]
        self.assertTrue(((base_z - height).abs() < 1).all())
        action = zero_action(env)
        after, state, step = env.step(sim, mdp, action)
        self.assertEqual(step["reward", "tracking"].shape, (8, 2))
        reset_sim, reset_state, _ = env.reset(
            after, state, env_ids=torch.arange(0, 8, 2, device=env.device)
        )
        torch.testing.assert_close(reset_sim[1::2], after[1::2], atol=0, rtol=0)
        torch.testing.assert_close(reset_state[1::2], state[1::2], atol=0, rtol=0)
        _, _, replay = env.step(sim, mdp, action)
        torch.testing.assert_close(replay, step)

    def test_invalid_geometry_and_anchors(self):
        for options in [
            {"length": 8},
            {"workstation_spacing": 3.0},
            {"width": 6},
            {"stair_steps_per_flight": 1},
            {"wall_thickness": 0},
            {"stair_tread": float("nan")},
            {"spawn_locations": ((0, 0, 1),)},
            {"spawn_locations": ((-10, 6, 3.2),)},
        ]:
            with self.subTest(**options), self.assertRaises(ValueError):
                OfficeTerrainConfig(**options).layout()
