"""SUMO's cone and tire upright tasks: props, toppled resets and rewards."""

import unittest
from dataclasses import replace

import torch

from newrl.assets.objects import TireConfig, TrafficConeConfig
from newrl.core.env import StatefulEnvironment
from newrl.tasks.manipulation.upright import axis_height, upright_error
from newrl.tasks.upright import SpotArmConeUpright, SpotArmTireUpright
from newrl.utils.config import dump, load
from tests.helpers import zero_action


def _build(factory, worlds=16):
    config = replace(
        factory(), num_envs=worlds, graph_capture=False,
        output_physical_fields=(("robot", "body_pose_w"), ("object", "body_pose_w")),
    )
    return StatefulEnvironment(config)


class UprightTests(unittest.TestCase):
    def test_props_carry_sumo_mass_properties(self):
        for config, mass in ((TrafficConeConfig(), 3.36), (TireConfig(), 15.3)):
            with self.subTest(prop=type(config).__name__):
                builder = config.build()
                self.assertAlmostEqual(builder.body_mass[0], mass, places=5)
        with self.assertRaises(ValueError):
            TireConfig(inner_radius=0.4)

    def test_presets_serialize(self):
        for factory in (SpotArmConeUpright, SpotArmTireUpright):
            with self.subTest(task=factory.__name__):
                task = factory()
                self.assertEqual(load(dump(task)), task)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_every_reset_starts_toppled_and_settles_toppled(self):
        for factory in (SpotArmConeUpright, SpotArmTireUpright):
            with self.subTest(task=factory.__name__):
                env = _build(factory)
                mdp = env.config.mdp
                body = env.scene.entities["object"].root_body_index(env.model)

                def error(output):
                    quat = output["physical_state", "object", "body_pose_w"][:, body, 3:7]
                    return upright_error(axis_height(quat, mdp.upright_axis), mdp.upright)[:, 0]

                output = env.reset()
                self.assertTrue(bool((error(output) > mdp.tolerance).all()))
                # Spawned clear of the ground: nothing starts interpenetrating.
                self.assertTrue(bool((output["physical_state", "object", "body_pose_w"][:, body, 2] > 0).all()))
                for _ in range(100):
                    output = env.step_(zero_action(env))["next"]
                self.assertTrue(bool((error(output) > 0.5).all()))
                reward = output["reward", "goal"]
                self.assertTrue(bool((reward <= 0).all()))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_a_partial_reset_leaves_other_worlds_objects_alone(self):
        env = _build(SpotArmConeUpright, worlds=6)
        body = env.scene.entities["object"].root_body_index(env.model)
        env.reset()
        for _ in range(5):
            output = env.step_(zero_action(env))["next"]
        before = output["physical_state", "object", "body_pose_w"][:, body].clone()
        ids = torch.tensor([1, 4], device=env.device)
        after = env.reset(ids)["physical_state", "object", "body_pose_w"][:, body]
        keep = torch.tensor([0, 2, 3, 5], device=env.device)
        torch.testing.assert_close(after[keep], before[keep])
        self.assertFalse(bool(torch.isclose(after[ids], before[ids]).all()))


if __name__ == "__main__":
    unittest.main()
