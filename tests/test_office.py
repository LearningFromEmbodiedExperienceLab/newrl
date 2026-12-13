import unittest
from dataclasses import replace

import newton
import numpy as np
import torch

from newrl.assets.robots import assetx_spot
from newrl.commands.train import TrainConfig
from newrl.core.env import StatelessEnvironment
from newrl.tasks.locomotion.configs import SpotLocoOffice
from newrl.tasks.locomotion.office import ScanHeading
from newrl.tasks.locomotion.office_graph import OfficeGraph, cache_office_graph
from newrl.terrains import OfficeTerrainConfig
from newrl.utils.config import cs, dump, load, resolve
from tests.helpers import zero_action


class OfficeTests(unittest.TestCase):
    def test_office_preset_and_static_mesh(self):
        task = resolve(
            TrainConfig,
            [
                "task=SpotLocoOffice",
                "task.terrain.length=32",
                "algo=ppo",
            ],
        ).task
        self.assertEqual(task.terrain, replace(cs.get("terrain", "office"), length=32))
        self.assertEqual(load(dump(task)).terrain, task.terrain)
        self.assertIs(task.robots["robot"], assetx_spot)
        self.assertEqual(
            set(task.mdp.observations), {"proprio", "privileged", "command", "extero"}
        )
        self.assertEqual(task.mdp.command_fields, ())
        self.assertEqual(
            set(task.mdp.rewards), {"navigation", "regularization", "gait"}
        )
        self.assertEqual(task.mdp.truncations["timeout"].steps, 1000)
        cameras = SpotLocoOffice(cameras=("depth",)).sensors
        self.assertIn("head", cameras)
        self.assertNotIn("wrist", cameras)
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

    def test_scan_heading_prefers_forward_travel_and_visible_waypoint(self):
        term = ScanHeading(_index=0)
        pose = torch.zeros(6, 1, 7)
        pose[..., 6] = 1.0
        # Rotate the last robot to face +Y.
        pose[-1, 0, 5:] = 0.5**0.5
        twist = torch.zeros(6, 1, 6)
        twist[:3, 0, :2] = torch.tensor([[1, 0], [0, 1], [-1, 0]])
        twist[-1, 0, 1] = 1.0
        physical = {("robot", "body_pose_w"): pose, ("robot", "body_twist_w"): twist}
        state = {
            "guided": torch.tensor([[False]] * 4 + [[True]] * 2),
            "waypoint": torch.tensor([[0.0, 1.0, 0.0]] * 6),
        }
        scores = term(physical, state)
        torch.testing.assert_close(
            scores[:, 0], torch.tensor([0.0, -0.5, -1.0, 0.0, -0.2, 0.0])
        )
        state["waypoint"][:4] *= -1
        torch.testing.assert_close(term(physical, state), scores)

    def test_workstation_spacing_and_clear_routes(self):
        layout = OfficeTerrainConfig().layout()
        for floor, z in enumerate(layout.floors):
            stations = [s for s in layout.workstations if s.floor == floor]
            self.assertEqual(len(stations), 16)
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
                            max(abs(a - x) - 0.85, abs(b - y) - 0.75), 0.75
                        )
                for well in layout.stairwells:
                    a, b, _ = well.exit if floor else well.entrance
                    self.assertTrue(abs(x - a) >= 2.85 or abs(y - b) >= 2.5)

    def test_room_clearances_and_open_plan(self):
        cfg = OfficeTerrainConfig()
        layout = cfg.layout()
        self.assertEqual(len({room.number for room in layout.rooms}), 14)
        for room in layout.rooms:
            x, y, z = room.doorway
            self.assertEqual(z, layout.floors[room.floor])
            for part in room.furniture:
                np.testing.assert_array_less(np.array(room.low) - 1e-6, part.low)
                np.testing.assert_array_less(part.high, np.array(room.high) + 1e-6)
            for part in (*layout.parts, *room.furniture):
                if part.low[2] >= z + 2.14 or part.high[2] <= z:
                    continue
                self.assertFalse(
                    part.low[0] < x + 0.69
                    and part.high[0] > x - 0.69
                    and part.low[1] < y + 0.6
                    and part.high[1] > y - 0.6
                )
        open_plan = replace(cfg, rooms=False).layout()
        self.assertFalse(open_plan.rooms)
        self.assertEqual(len(open_plan.workstations), 40)
        with self.assertRaisesRegex(ValueError, "partitions"):
            replace(cfg, spawn_locations=((0, 4.35, 0),)).layout()

    def test_balconies_and_potted_plants(self):
        cfg = OfficeTerrainConfig()
        layout = cfg.layout()
        for floor, z in enumerate(layout.floors):
            parts = [p for p in layout.parts if p.floor == floor]
            (deck,) = [p for p in parts if p.kind == "balcony"]
            self.assertEqual(deck.high[2], z)
            self.assertEqual(deck.low[0], cfg.length / 2)
            self.assertEqual(sum(p.kind == "parapet" for p in parts), 3)
            plants = [plant for plant in layout.plants if plant.bounds.floor == floor]
            self.assertEqual(len(plants), 7)
            self.assertEqual(sum(p.bounds.low[0] > deck.low[0] for p in plants), 2)
            for plant in plants:
                self.assertEqual(plant.bounds.low[2], z)
                self.assertEqual(len(plant.colors), len(plant.triangles))
                for station in layout.workstations:
                    if station.floor == floor:
                        x, y, _ = station.center
                        self.assertTrue(
                            plant.bounds.low[0] >= x + 0.85
                            or plant.bounds.high[0] <= x - 0.85
                            or plant.bounds.low[1] >= y + 0.75
                            or plant.bounds.high[1] <= y - 0.75
                        )
        empty = replace(cfg, balconies=False, plants=False).layout()
        self.assertFalse(empty.plants)
        self.assertFalse(any(p.kind == "balcony" for p in empty.parts))
        spawn = (14.15, 2.35, 0.0)
        custom = replace(cfg, spawn_locations=(spawn,)).layout()
        self.assertEqual(len(custom.plants), len(layout.plants) - 1)
        with self.assertRaises(ValueError):
            replace(cfg, balconies=False, spawn_locations=(spawn,)).layout()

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
            SpotLocoOffice(),
            num_envs=8,
            output_physical_fields=(("robot", "body_pose_w"),),
        )
        env = StatelessEnvironment(cfg)
        sim, mdp, output = env.reset()
        self.assertEqual(env.action_dim, 12)
        for name in (
            "velocity_command",
            "body_command",
            "arm_command",
            "heading_target",
        ):
            self.assertNotIn(name, mdp.keys())
        scan = output["observation", "extero"]
        self.assertEqual(scan.shape, (8, 3, 31, 21))
        self.assertEqual(scan.dtype, torch.float16)
        self.assertTrue((scan[:, 2, 23, 10] < 0).all())
        height = mdp["spawn_height"]
        self.assertEqual(len(height.unique()), 2)
        base_z = output["physical_state", "robot", "body_pose_w"][:, 0, 2:3]
        self.assertTrue(((base_z - height).abs() < 1).all())
        action = zero_action(env)
        after, state, step = env.step(sim, mdp, action)
        self.assertEqual(step["reward", "navigation"].shape, (8, 3))
        reset_sim, reset_state, _ = env.reset(
            after, state, env_ids=torch.arange(0, 8, 2, device=env.device)
        )
        torch.testing.assert_close(reset_sim[1::2], after[1::2], atol=0, rtol=0)
        torch.testing.assert_close(reset_state[1::2], state[1::2], atol=0, rtol=0)
        _, _, replay = env.step(sim, mdp, action)
        torch.testing.assert_close(replay, step)

    def test_office_navigation_graph(self):
        cfg = OfficeTerrainConfig()
        path = cache_office_graph(cfg.layout())
        self.assertEqual(path, cache_office_graph(cfg.layout()))
        graph = OfficeGraph(path, torch.device("cpu"))
        layout = cfg.layout()
        xyz = graph.xyz.numpy()
        outside = xyz[xyz[:, 0] > cfg.length / 2]
        self.assertTrue((abs(outside[:, 1]) < 3).all())
        targets = xyz[graph.goals.numpy()]
        for z in layout.floors:
            self.assertTrue(
                ((targets[:, 0] > cfg.length / 2 + 1) & (targets[:, 2] == z)).any()
            )
        for plant in layout.plants:
            lo, hi = np.array(plant.bounds.low), np.array(plant.bounds.high)
            near = xyz[xyz[:, 2] == lo[2], :2]
            self.assertFalse(
                ((near > lo[:2] - 0.39) & (near < hi[:2] + 0.39)).all(axis=1).any()
            )
        rng = torch.Generator().manual_seed(123)
        draws = torch.rand(8192, 4, generator=rng)
        node, goal, route, spawn = graph.sample(draws)
        torch.testing.assert_close(
            route.bincount() / len(route),
            torch.tensor([0.4, 0.45, 0.15]),
            atol=0.025,
            rtol=0,
        )
        torch.testing.assert_close(graph.project(graph.anchors[spawn]), node)
        distance = graph.dist[goal, node]
        self.assertTrue(((distance >= 1) & (distance <= 10)).all())
        dz = graph.xyz[graph.goals[goal], 2] - graph.anchors[spawn, 2]
        self.assertTrue(((route == 1) == (dz > 0)).all())
        self.assertTrue(((route == 2) == (dz < 0)).all())
        self.assertTrue((dz > 3).any())
        self.assertTrue((dz < -3).any())
        torch.testing.assert_close(
            graph.project(graph.xyz), torch.arange(len(graph.xyz))
        )
        nodes = torch.arange(len(graph.xyz))
        _, targets, _, _ = graph.sample(torch.rand(len(nodes), 4, generator=rng), nodes)
        remaining = graph.dist[targets, nodes]
        self.assertTrue(((remaining >= 1) & (remaining <= 10)).all())
        for _ in range(7):
            nodes = graph.waypoint[targets, nodes]
            next_distance = graph.dist[targets, nodes]
            self.assertTrue((next_distance <= (remaining - 1.499).clamp_min(0)).all())
            remaining = next_distance
        self.assertFalse(remaining.any())

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_office_arrival_and_guidance(self):
        for terminal in (True, False):
            cfg = replace(SpotLocoOffice(), num_envs=4)
            cfg.mdp.terminate_on_success = terminal
            cfg.mdp.guidance_probability = float(terminal)
            cfg.terrain = replace(cfg.terrain, spawn_locations=((0.0, 0.0, 0.0),))
            env = StatelessEnvironment(cfg)
            _, state, reset = env.reset()
            self.assertTrue((state["spawn_height"] == 0).all())
            obs = reset["observation", "command"]
            self.assertEqual(obs.shape, (4, 7))
            self.assertTrue((obs[:, 6] == float(terminal)).all())
            if not terminal:
                self.assertFalse(obs[:, 3:].any())
            markers = env.mdp.visualizations()[-1].sample(None, state)
            self.assertTrue(markers["office/goal"][1].all())
            torch.testing.assert_close(
                markers["office/waypoint"][1],
                state["guided"]
                & (state["goal"] != state["waypoint"]).any(-1, keepdim=True),
            )
            physical = env.scene.read(env.state, env.observables).clone()
            clearance = dict(env.mdp.rewards["gait"].terms)["foot_clearance"]
            feet = physical["feet_ground"]
            feet["last_contact_pose_valid"].fill_(True)
            feet["loaded"].fill_(False)
            feet["last_contact_pose_w"][..., 2] = 0.0
            physical["robot", "body_twist_w"][..., 0] = 0.5
            lower = clearance(physical, state)
            physical["robot", "body_pose_w"][..., 2] += 3.2
            feet["last_contact_pose_w"][..., 2] += 3.2
            torch.testing.assert_close(clearance(physical, state), lower)
            physical = env.scene.read(env.state, env.observables).clone()
            pose = physical["robot", "body_pose_w"]
            pose[:2, 0, :3] = state["goal"][:2]
            pose[:2, 0, 2] += cfg.mdp.height
            physical["illegal_ground", "loaded"][1] = True
            next_state, step = env.mdp.step(physical, state, zero_action(env)["action"])
            self.assertEqual(
                next_state["goals_completed"].flatten().tolist(), [1, 0, 0, 0]
            )
            self.assertEqual(step["reward", "navigation"][:, 1].tolist(), [5, 0, 0, 0])
            self.assertEqual(
                step["terminated"][:, 0].tolist(), [terminal, True, False, False]
            )
            self.assertEqual(
                step["reward", "navigation"][0, 0], 50 * state["goal_distance"][0, 0]
            )
            self.assertTrue((next_state["episode_step"] == 1).all())
            self.assertEqual(
                bool((next_state["goal"][0] == state["goal"][0]).all()), terminal
            )
            torch.testing.assert_close(
                next_state["command_rng"][1:], state["command_rng"][1:]
            )
            if not terminal:
                self.assertTrue(1 <= next_state["goal_distance"][0, 0] <= 10)
                self.assertFalse(step["done"][0, 0])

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
