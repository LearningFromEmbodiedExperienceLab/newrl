"""Straight-course generation, traversal rewards and replayable progression."""

import unittest
from dataclasses import replace

import newton
import numpy as np
import torch
from tensordict import TensorDict

from newrl.core.env import StatefulEnvironment, StatelessEnvironment
from newrl.tasks.locomotion.configs import AS2LocoParkour, AS2LocoParkourDiverse
from newrl.tasks.locomotion.parkour import CourseFinish, CourseTracking, DirectionTracking, PrecisionTouchdown, StanceWidth
from newrl.terrains.parkour import COURSES, FINISH, ParkourTerrainConfig
from newrl.utils.config import cs, dump, load


class ParkourTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_playback_settings_restart_and_restore_auto(self):
        task = replace(AS2LocoParkour(), num_envs=3, compile_mdp=False)
        env = StatefulEnvironment(task)
        env.reset()
        settings = env.mdp.playback_settings()
        self.assertEqual(settings["course"].options, ("Auto", *COURSES))
        with self.assertRaises(ValueError):
            env.configure_playback({"course": COURSES[1], "level": "99"})
        self.assertEqual(env.mdp.playback_settings(), settings)
        env.configure_playback({"course": COURSES[1], "level": "3"})
        env.reset()
        env.reset(torch.tensor([0], device=env.device))
        self.assertEqual(env.mdp_state["course"].flatten().tolist(), [1] * 3)
        self.assertEqual(env.mdp_state["level"].flatten().tolist(), [3] * 3)
        torch.testing.assert_close(env.mdp_state["origin"], env.scene.spawn_locations[[10] * 3, :2])
        self.assertIsNone(task.mdp.fixed_level)
        self.assertIsNone(task.mdp.fixed_course)
        env.configure_playback({"course": "Auto", "level": "Auto"})
        env.reset()
        self.assertEqual(env.mdp_state["course"].flatten().tolist(), [0, 1, 2])
        self.assertEqual(env.mdp_state["level"].flatten().tolist(), [0] * 3)

    def test_alternative_robots(self):
        for robot in ("A2", "Spot", "AS2W"):
            rough = cs.get("task", robot + "LocoRough")
            for variant in ("", "Diverse", "Routes", "Perceptive"):
                name = robot + "LocoParkour" + variant
                with self.subTest(task=name):
                    task = cs.get("task", name)
                    self.assertEqual(task.name, name)
                    self.assertEqual(task, load(dump(task)))
                    self.assertEqual(task.robots, rough.robots)
                    self.assertEqual(task.mdp.actions, rough.mdp.actions)
                    self.assertEqual("gait" in task.mdp.rewards, robot in ("A2", "Spot"))
                    self.assertEqual("ground_collision" in task.mdp.rewards, robot == "AS2W")
                    if robot == "AS2W":
                        groups = ("ground",) if variant in ("Routes", "Perceptive") else ()
                        for sensor in ("base_ground", "upper_legs_ground"):
                            self.assertEqual(task.sensors[sensor].terrain_groups, groups)
                    self.assertEqual(task.terrain, cs.get("task", "AS2LocoParkour" + variant).terrain)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_alternative_robot_rollouts(self):
        for robot, dim in (("A2", 12), ("Spot", 12), ("AS2W", 16)):
            for variant in ("", "Diverse", "Routes", "Perceptive"):
                name = robot + "LocoParkour" + variant
                with self.subTest(task=name):
                    if variant == "Perceptive":
                        name += "(stance_weight=20.0,foothold_weight=1.0)"
                    task = replace(cs.get("task", name), num_envs=8, compile_mdp=False, graph_capture=False)
                    env = StatefulEnvironment(task)
                    self.assertEqual(env.action_dim, dim)
                    if robot == "AS2W":
                        upper = env.scene.sensors["upper_legs_ground"].body_names
                        self.assertEqual({body.rsplit("/", 1)[-1] for body in upper}, {
                            f"{leg}_{part}" for leg in ("FL", "FR", "RL", "RR") for part in ("hip", "thigh")
                        })
                        base = env.scene.sensors["base_ground"].body_names
                        self.assertEqual([body.rsplit("/", 1)[-1] for body in base], ["base_link"])
                    env.reset()
                    decision = TensorDict({"action": torch.zeros(8, dim, device=env.device)}, [8])
                    result = env.step_(decision)["next"]
                    self.assertTrue(torch.isfinite(result["observation", "extero"]).all())
                    if variant == "Perceptive":
                        self.assertTrue(torch.isfinite(result["reward", "stance"]).all())
                        self.assertTrue(torch.isfinite(result["observation", "depth"]).all())
                    del env

    def test_as2w_ground_collision_counts_loaded_bodies(self):
        task = cs.get("task", "AS2WLocoParkourPerceptive")
        terms = dict(task.mdp.rewards["ground_collision"].terms)
        physical = TensorDict({
            "upper_legs_ground": {"loaded": torch.zeros(3, 8, dtype=torch.bool)},
            "base_ground": {"loaded": torch.tensor([[False], [False], [True]])},
        }, [3])
        physical["upper_legs_ground", "loaded"][1:, :2] = True
        state = TensorDict({}, [3])
        total = sum(term(physical, state) for term in terms.values())
        torch.testing.assert_close(total, torch.tensor([[0.], [-2.], [-3.]]))

    def test_config_and_courses(self):
        task = AS2LocoParkour(history=2)
        self.assertEqual(task, load(dump(task)))
        config = ParkourTerrainConfig(levels=3)
        terrain = config.build(newton.ModelBuilder())
        self.assertEqual(len(terrain.spawn_locations), 3 * len(COURSES))
        self.assertEqual(terrain.meta["parkour_levels"], 3)
        vertices = np.asarray(terrain.mesh.vertices).reshape(-1, 3)
        np.testing.assert_array_equal(vertices, np.asarray(config.build(newton.ModelBuilder()).mesh.vertices).reshape(-1, 3))
        self.assertFalse(np.array_equal(vertices, np.asarray(replace(config, seed=1).build(newton.ModelBuilder()).mesh.vertices).reshape(-1, 3)))
        self.assertAlmostEqual(float(vertices[:, 2].max()), config.max_riser * 4)
        with self.assertRaises(ValueError):
            replace(config, levels=1).build(newton.ModelBuilder())

    def test_progress_reward_and_failure_at_finish(self):
        state = TensorDict({
            "velocity_command": torch.tensor([[1., 0., 0.]]).repeat(5, 1),
            "progress": torch.tensor([[0.], [FINISH], [FINISH], [0.], [0.]]),
            "failed": torch.tensor([[False], [False], [True], [False], [False]]),
        }, [5])
        v = torch.tensor([[1., 0.], [1.1, 0.], [1.8, 0.], [0., 0.], [0., 1.]])
        tracking = CourseTracking(lambda physical, state: v[:, None])
        score = tracking(None, state)
        self.assertEqual(score[0].item(), tracking.weight)
        torch.testing.assert_close(score[1], score[2])
        self.assertTrue((score[3:] < 0).all())
        self.assertEqual(CourseFinish()(None, state).flatten().tolist(), [False, True, False, False, False])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_selective_curriculum_and_replay(self):
        task = replace(AS2LocoParkour(), num_envs=6, graph_capture=False, compile_mdp=False)
        env = StatelessEnvironment(task)
        sim, state, obs = env.reset()
        self.assertEqual(obs["observation", "extero"].shape, (6, 2, 21, 15))
        state["level"].fill_(2)
        state["progress"][:2] = FINISH
        state["failed"][1] = True
        state["episode_step"][2] = task.mdp.truncations["timeout"].steps
        before = state.clone()
        ids = torch.tensor([0, 1, 2], device=env.device)
        first = env.reset(sim, state, env_ids=ids)
        second = env.reset(sim, state, env_ids=ids)
        torch.testing.assert_close(first, second)
        torch.testing.assert_close(before, state)
        updated = first[1]
        self.assertEqual(updated["level"][:, 0].tolist(), [3, 1, 1, 2, 2, 2])
        torch.testing.assert_close(updated[3:], state[3:], atol=0, rtol=0)
        torch.testing.assert_close(updated["origin"][:3], env.scene.spawn_locations[[9, 4, 5], :2])
        self.assertTrue(set(updated.keys()).issubset(env.mdp.replay_fields))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_balanced_evaluation_and_masked_reset(self):
        task = replace(AS2LocoParkour(), num_envs=24, compile_mdp=False)
        task.mdp.curriculum = False
        env = StatefulEnvironment(task)
        env.reset()
        before = env.mdp_state.clone()
        env.reset_masked(torch.arange(24, device=env.device) % 2 == 0)
        torch.testing.assert_close(env.mdp_state[1::2], before[1::2], atol=0, rtol=0)
        self.assertEqual(env.mdp_state["level"].flatten().tolist(), [i // 3 for i in range(24)])
        self.assertEqual(env.mdp_state["course"].flatten().tolist(), [i % 3 for i in range(24)])


class DirectionParkourTests(unittest.TestCase):
    def test_preset_and_geometry(self):
        task = AS2LocoParkourDiverse()
        self.assertEqual(load(dump(task)), task)
        self.assertEqual(task.mdp.truncations["timeout"].steps, 750)
        terrain = task.terrain.build(newton.ModelBuilder())
        self.assertEqual(terrain.meta["finish"], 8)
        self.assertEqual(terrain.meta["half_width"], 1.5)
        anchors = np.asarray(terrain.spawn_locations).reshape(-1, 3, 3)
        np.testing.assert_array_equal(np.diff(anchors[:, :, 1], axis=1), 4)
        np.testing.assert_array_equal(np.diff(anchors[:, :, 0], axis=0), 12)
        self.assertEqual(AS2LocoParkour().terrain.length, 5)

    def test_stance_width_is_yaw_aligned(self):
        poses = torch.zeros(2, 5, 7)
        poses[0, 0, 6] = 1
        poses[1, 0, 5:7] = 2 ** -0.5
        poses[0, 1:, 1] = torch.tensor([0.13, -0.13, 0.23, -0.23])
        poses[0, 1, 0] = 0.6
        poses[1, 1:, :2] = poses[0, 1:, :2].flip(-1) * torch.tensor([-1., 1.])
        physical = TensorDict({"robot": {"body_pose_w": poses}}, [2])
        penalty = StanceWidth(20., _feet=(1, 2, 3, 4))
        torch.testing.assert_close(penalty(physical, TensorDict({}, [2])), torch.full((2, 1), -0.2))

    def test_precision_touchdown(self):
        term = PrecisionTouchdown(1., _course=7, _pads=torch.tensor([[[0., 0., 0., 0.05]]]))
        state = TensorDict({"level": torch.zeros(4, 1, dtype=torch.long),
                            "course": torch.tensor([[7], [7], [7], [3]]),
                            "filtered_vx": torch.tensor([[0.5], [0.5], [0.], [1.]])}, [4])
        pose = torch.zeros(4, 4, 7)
        pose[:, :, 0] = torch.tensor([0., 0.036, 0.055, 0.])
        pose[:, 3, 2] = -0.03
        feet = TensorDict({"first_contact": torch.ones(4, 4, dtype=torch.bool),
                           "last_air_time": torch.full((4, 4), 0.1),
                           "current_contact_pose_valid": torch.ones(4, 4, dtype=torch.bool),
                           "current_contact_pose_w": pose}, [4])
        feet["first_contact"][1, 0] = False
        feet["last_air_time"][1, 1] = 0.01
        torch.testing.assert_close(term(TensorDict({"feet_ground": feet}, [4]), state)[:, 0],
                                   torch.tensor([1.5, 0., 0., 0.]))

    def test_speed_band(self):
        pose = torch.zeros(4, 1, 7)
        pose[..., 6] = 1
        twist = torch.zeros(4, 1, 6)
        twist[:, 0, 0] = torch.tensor([0., 0.55, 0.8, 1.])
        physical = TensorDict({("robot", "body_pose_w"): pose, ("robot", "body_twist_w"): twist}, [4])
        state = TensorDict({"speed": torch.ones(4, 1), "filtered_vx": twist[:, 0, :1]}, [4])
        score = DirectionTracking(speed_floor=0.55)(physical, state)
        self.assertLess(score[0].item(), 0)
        torch.testing.assert_close(score[1:], torch.full((3, 1), 2.2))

    def test_detour_and_stall(self):
        pose = torch.zeros(5, 1, 7)
        pose[..., 6] = 1
        pose[1, 0, 5:] = torch.tensor([0.5, 0.5]).sqrt()
        twist = torch.zeros(5, 1, 6)
        twist[:, 0, :2] = torch.tensor([[1., 0.], [0., 1.], [0., 1.], [0., 0.], [-1., 0.]])
        physical = TensorDict({("robot", "body_pose_w"): pose, ("robot", "body_twist_w"): twist}, [5])
        state = TensorDict({"speed": torch.ones(5, 1), "filtered_vx": torch.tensor([[1.], [1.], [0.], [0.], [-1.]])}, [5])
        before = state.clone()
        reward = DirectionTracking()(physical, state)
        torch.testing.assert_close(reward[:3, 0], torch.tensor([2.2, 0.5, -0.1]))
        self.assertTrue((reward[3:] < 0).all())
        torch.testing.assert_close(state, before)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_direction_spawn_replay_and_finish(self):
        task = replace(AS2LocoParkourDiverse(), num_envs=192, graph_capture=False, compile_mdp=False,
                       output_physical_fields=(("robot", "body_pose_w"), ("robot", "body_twist_w")))
        env = StatelessEnvironment(task)
        sim, state, obs = env.reset()
        (base,), _ = env.scene.entities["robot"].find_bodies("base_link")
        pose = obs["physical_state", "robot", "body_pose_w"][:, base]
        y = pose[:, 1] - state["origin"][:, 1]
        self.assertLessEqual(y.abs().max().item(), 0.601)
        self.assertGreater(y.std().item(), 0.29)
        command = obs["observation", "command"]
        yaw = 2 * torch.atan2(pose[:, 5], pose[:, 6])
        self.assertLessEqual(yaw.abs().max().item(), np.pi / 6 + 1e-5)
        self.assertGreater(yaw.std().item(), 0.25)
        torch.testing.assert_close(command[:, 1], yaw.cos())
        torch.testing.assert_close(command[:, 2], -yaw.sin())
        torch.testing.assert_close(command[:, :1], state["filtered_vx"])
        self.assertTrue(set(state.keys()).issubset(env.mdp.replay_fields))
        inputs = TensorDict({"action": torch.zeros(192, env.action_dim, device=env.device)}, [192])
        first = env.step(sim, state, inputs)
        torch.testing.assert_close(first, env.step(sim, state, inputs))
        next_sim, advanced, transition = first
        vx = transition["physical_state", "robot", "body_twist_w"][:, base, :1]
        torch.testing.assert_close(advanced["filtered_vx"], torch.lerp(vx, state["speed"], np.exp(-env.control_dt / 0.6)))
        advanced["progress"][:2, 0] = torch.tensor([5., 8.], device=env.device)
        advanced["failed"][:2] = False
        self.assertEqual(env.mdp.truncations["finish"](None, advanced)[:2, 0].tolist(), [False, True])
        ids = torch.arange(2, device=env.device)
        _, reset, _ = env.reset(next_sim, advanced, env_ids=ids)
        self.assertEqual(reset["level"][:2, 0].tolist(), [0, 1])
        torch.testing.assert_close(reset["filtered_vx"][:2], reset["speed"][:2])
        torch.testing.assert_close(reset[2:], advanced[2:], atol=0, rtol=0)
