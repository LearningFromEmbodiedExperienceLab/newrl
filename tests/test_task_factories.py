"""Task factory composition and history ablation through the public config API."""
import unittest
from dataclasses import dataclass

import torch
from tensordict import TensorDict

from newrl.core.configs import EnvironmentConfig
from newrl.core.mdp import History
from newrl.mdp.observations import JointPosition, JointVelocity
from newrl.utils.config import ConfigStore, cs, dump, load, resolve
from newrl.commands.train import TrainConfig


class TaskFactoryTests(unittest.TestCase):
    def test_all_builtin_tasks_are_fresh_history_factories(self):
        for name in cs.names("task"):
            if ":" in name:
                continue
            with self.subTest(task=name):
                self.assertTrue(cs.is_factory("task", name))
                baseline = cs.get("task", name)
                config = cs.get("task", name + "(history=4)")
                self.assertEqual(config.name, baseline.name)
                self.assertEqual(config.num_envs, baseline.num_envs)
                terms = dict(config.mdp.observations["proprio"].terms)
                originals = dict(baseline.mdp.observations["proprio"].terms)
                for key in ("joint_pos", "joint_vel"):
                    if key not in originals:
                        continue
                    # A downstream task inherits the history its controller was
                    # trained with, so its own default is already wrapped.
                    original = originals[key]
                    single = original.term if isinstance(original, History) else original
                    self.assertIsInstance(single, (JointPosition, JointVelocity))
                    self.assertIsInstance(terms[key], History)
                    self.assertEqual(terms[key].steps, 4)
                    self.assertEqual(terms[key].term, single)
                config.mdp.observations.clear()
                self.assertTrue(cs.get("task", name).mdp.observations)
                with self.assertRaisesRegex(ValueError, "history"):
                    cs.get("task", name + "(history=0)")

    def test_flat_and_rough_defaults(self):
        from newrl.collision import MujocoCollisionConfig, NewrlCollisionConfig, TerrainGridCollisionConfig
        from newrl.solver_adapters import MujocoSimConfig, steel_light
        from newrl.terrains import GeneratedTerrainConfig, PlaneTerrainConfig
        for robot in ("Anymal", "A2", "AS2", "AS2W", "G1", "Spot", "M20S"):
            flat = cs.get("task", robot + "LocoFlat")
            rough = cs.get("task", robot + "LocoRough")
            self.assertIsInstance(flat.terrain, PlaneTerrainConfig)
            self.assertNotIn("extero", flat.mdp.observations)
            self.assertIsInstance(rough.terrain, GeneratedTerrainConfig)
            # Quadrupeds with point feet use light Steel with the triangle grid.
            light = robot in ("Anymal", "A2", "AS2", "Spot")
            self.assertEqual(rough.solver, steel_light() if light else MujocoSimConfig())
            self.assertIsInstance(rough.collision, TerrainGridCollisionConfig if light else MujocoCollisionConfig)
            self.assertIn("extero", rough.mdp.observations)
            self.assertIn("terrain_scan", rough.sensors)
            self.assertIsInstance(flat.collision, NewrlCollisionConfig if robot in ("AS2W", "M20S") else MujocoCollisionConfig)
            self.assertEqual(load(dump(rough)), rough)

    def test_cli_resolution_roundtrip_and_nested_overrides(self):
        config = resolve(TrainConfig, [
            "task.num_envs=4", "task=G1LocoFlat(history=4)", "algo=sac",
            "task.mdp.perturbations.push.acceleration=(0.5,1.5)",
        ])
        self.assertEqual(config.task.mdp.perturbations["push"].acceleration, (0.5, 1.5))
        self.assertNotEqual(config.task.mdp.perturbations, cs.get("task", "G1LocoFlat").mdp.perturbations)
        self.assertEqual(config.task.num_envs, 4)
        term = dict(config.task.mdp.observations["proprio"].terms)["joint_pos"]
        self.assertIsInstance(term, History)
        self.assertEqual(term.steps, 4)
        self.assertEqual(load(dump(config.task)), config.task)

    def test_factory_argument_parsing_and_deferred_callables(self):
        store = ConfigStore()
        @dataclass
        class Config:
            count: int = 1
            label: str = "default"
        store.store("class", Config, group="test")
        store.store("function", lambda **kwargs: Config(**kwargs), group="test", factory=True)
        for name in ("class", "function"):
            self.assertEqual(store.get("test", name + '(count=4,label="a,b=c")'), Config(4, "a,b=c"))
            with self.assertRaisesRegex(ValueError, "Repeated"):
                store.get("test", name + "(count=1,count=2)")
        self.assertEqual(store.get("test", 'class(2,label="a")'), Config(2, "a"))
        self.assertEqual(store.get("test", 'class(2,"a=b")'), Config(2, "a=b"))
        with self.assertRaisesRegex(ValueError, "precede"):
            store.get("test", "class(count=2,3)")
        deferred = lambda: Config()
        store.store("deferred", deferred, group="test")
        self.assertIs(store.get("test", "deferred"), deferred)
        with self.assertRaisesRegex(TypeError, "factory"):
            store.get("test", "deferred()")

    def test_completions_include_task_factories_without_invoking_them(self):
        from scripts.generate_zsh_completion import config_completions
        keys, values = config_completions(TrainConfig)
        self.assertIn("G1LocoFlat", values["task"])
        self.assertIn("task.num_envs", keys)
        self.assertIn("task.mdp", keys)
        self.assertIn("+exp", keys)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_g1_history_shapes_and_rollout(self):
        from newrl.core.env import StatefulEnvironment
        config = resolve(TrainConfig, ["task=G1LocoFlat(history=4)", "task.num_envs=2", "algo=ppo"])
        env = StatefulEnvironment(config.task)
        output = env.reset()
        terms = dict(env.mdp.observations["proprio"].terms)
        self.assertEqual(terms["joint_pos"].shape, torch.Size((4, env.action_dim)))
        self.assertEqual(terms["joint_vel"].shape, torch.Size((4, env.action_dim)))
        self.assertEqual(output["observation", "proprio"].shape[-1], env.mdp.observations["proprio"].shape.numel())
        successor = env.step_(TensorDict({"action": torch.zeros(2, env.action_dim, device=env.device)}, [2]))["next"]
        self.assertTrue(torch.isfinite(successor["observation", "proprio"]).all())
