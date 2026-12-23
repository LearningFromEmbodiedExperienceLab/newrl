"""Memoryless dual perception and base contact semantics on AS2."""

from dataclasses import replace
import unittest

import newton
import torch
from tensordict import TensorDict

from newrl.algos.common.encoders import ConvEncoderConfig, ExteroEncoder
from newrl.commands.train import TrainConfig
from newrl.core.env import StatelessEnvironment
from newrl.sensors import ContactSensorConfig, OptixCameraConfig
from newrl.tasks.locomotion.configs import AS2LocoParkourPerceptive
from newrl.utils.config import dump, load, resolve


class PerceptiveParkourTests(unittest.TestCase):
    def test_shape_partition_and_ablation(self):
        cfg = AS2LocoParkourPerceptive()
        self.assertEqual(load(dump(cfg)), cfg)
        builder = newton.ModelBuilder()
        groups = cfg.terrain.build(builder).shape_groups
        ids = [i for group in groups.values() for i in group]
        self.assertEqual(sorted(ids), list(range(builder.shape_count)))
        # Two gates per course, six corridor walls and four two-box posts.
        self.assertEqual(len(groups["wall"]), cfg.terrain.levels * (len(cfg.terrain.courses) * 2 + 6 + 8))
        self.assertEqual(len(groups["ceiling"]), cfg.terrain.levels)
        self.assertEqual(cfg.sensors["feet_ground"].terrain_groups, ("ground",))
        with self.assertRaises(ValueError):
            ContactSensorConfig("robot", "base_link", counterpart="box", terrain_groups=("ground",))
        for scan in ("vertical", "perspective"):
            task = AS2LocoParkourPerceptive(scan=scan, depth=False)
            self.assertNotIn("forward", task.sensors)
            self.assertNotIn("depth", task.mdp.observations)
        optix = AS2LocoParkourPerceptive(camera_backend="optix")
        self.assertIsInstance(optix.sensors["forward"], OptixCameraConfig)
        self.assertEqual(load(dump(optix)), optix)
        with self.assertRaises(ValueError):
            AS2LocoParkourPerceptive(camera_backend="uniray")

    def test_encoder_selection_and_fusion(self):
        for algo in ("ppo", "ppo_symaug"):
            cfg = resolve(TrainConfig, [
                "task=AS2LocoParkourPerceptive", f"algo={algo}",
                "algo.policy_encoders.depth.features=32", "algo.policy_encoders.depth=cnn",
            ]).algo
            self.assertEqual(cfg.policy_encoders["depth"].features, 32)
            self.assertEqual(cfg.critic_encoders["depth"].features, 64)
            self.assertEqual(load(dump(cfg)), cfg)
        shapes = {"extero": torch.Size((4, 25, 21)), "depth": torch.Size((2, 24, 32))}
        encoders = {k: ConvEncoderConfig((4, 8), n) for k, n in (("extero", 12), ("depth", 6))}
        model = ExteroEncoder(shapes, encoders, vector_dim=3)
        inputs = TensorDict({k: torch.randn(3, *s) for k, s in shapes.items()}, [3])
        model.update(inputs)
        result = model.fuse(torch.zeros(3, 3), inputs)
        self.assertEqual(result.shape, (3, 21))
        result.square().sum().backward()
        for module in model.encoders.values():
            self.assertGreater(module.projection.weight.grad.abs().sum().item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_isolated_ground_wall_and_ceiling(self):
        task = replace(AS2LocoParkourPerceptive(), num_envs=4, graph_capture=False, compile_mdp=False)
        task.mdp.fixed_course = "overhang"
        task.mdp.fixed_level = 7
        env = StatelessEnvironment(task)
        sim, state, obs = env.reset()
        self.assertEqual(obs["observation", "extero"].shape, (4, 4, 25, 21))
        self.assertEqual(obs["observation", "depth"].shape, (4, 2, 24, 32))
        courses = task.terrain.courses
        index = 7 * len(courses) + courses.index("overhang")
        first, _, side, _ = env.scene.terrain.meta["gates"][index]
        q = sim["joint_q"]
        q[:, 3:7] = q.new_tensor([0, 0, 0, 1])
        q[:, :3] = q.new_tensor([
            [first - 0.315, -side * 0.5, 0.41], [4, 0, 0.253], [0, 0, 0.06], [0, 0, 0.48],
        ])
        q[:, :2] += state["origin"]
        # Fold the legs out of the way to isolate a belly strike.
        q[2, 7:] = q.new_tensor([0., 2.9, -1.5] * 4)
        sim["joint_qd"].zero_()
        sim["joint_qd"][2, 2] = -1
        inputs = TensorDict({"action": q.new_zeros(4, env.action_dim)}, [4])
        sim, advanced, transition = env.step(sim, state, inputs)
        for i, name in enumerate(("base_wall", "base_ceiling", "base_ground")):
            self.assertEqual(transition["metrics", name].flatten().tolist(), [j == i for j in range(4)])
        self.assertEqual(transition["terminated"].flatten().tolist(), [False, False, True, False])
        torch.testing.assert_close(transition["reward", "collision"], q.new_tensor([
            [-0.5, 0], [0, -0.5], [0, 0], [0, 0],
        ]))
        _, reset, next_obs = env.reset(sim, advanced, env_ids=torch.tensor([2], device=env.device))
        self.assertEqual(reset["level"][2].item(), 7)
        for key in ("extero", "depth"):
            torch.testing.assert_close(next_obs["observation", key][:2], transition["observation", key][:2])
