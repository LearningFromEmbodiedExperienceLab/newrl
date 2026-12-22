"""Static parkour broadphase, reference pairs and capacity guards."""

import unittest
from dataclasses import replace

import newton
import torch
from tensordict import TensorDict

from newrl.collision import BoxBVHCollisionConfig
from newrl.core.env import SolverCapacityError, StatefulEnvironment
from newrl.tasks.locomotion.configs import A2LocoParkourPerceptive, AS2LocoParkourRoutes
from newrl.utils.config import dump, load


class BoxBVHTests(unittest.TestCase):
    def test_defaults(self):
        for factory in (A2LocoParkourPerceptive, AS2LocoParkourRoutes):
            task = factory()
            self.assertEqual(task.collision, BoxBVHCollisionConfig())
            self.assertEqual(load(dump(task)), task)
        with self.assertRaises(ValueError):
            BoxBVHCollisionConfig(pairs_per_world=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_explicit_pair_parity(self):
        task = replace(AS2LocoParkourRoutes(), num_envs=8, compile_mdp=False)
        env = StatefulEnvironment(task)
        env.reset()
        reference = newton.CollisionPipeline(env.model, broad_phase="explicit")
        contacts = reference.contacts()

        def pairs(pipeline):
            count = int(pipeline.broad_phase_pair_count.numpy()[0])
            return sorted(map(tuple, pipeline.broad_phase_shape_pairs.numpy()[:count]))

        tree = None
        for step in range(30):
            env.step_(TensorDict({"action": torch.zeros(8, 12, device=env.device)}, [8]))
            if step in (0, 15, 29):
                # Recompute both on the same state after the final substep.
                env.collision.collide(env.state, env.contacts)
                reference.collide(env.state, contacts)
                actual = pairs(env.collision)
                self.assertEqual(actual, pairs(reference))
                if step == 0:
                    tree = env.collision.broad_phase.tree
                self.assertIs(env.collision.broad_phase.tree, tree)
        self.assertTrue(actual)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_capacity_guard(self):
        task = replace(AS2LocoParkourRoutes(), num_envs=4, compile_mdp=False,
                       collision=BoxBVHCollisionConfig(pairs_per_world=1))
        env = StatefulEnvironment(task)
        env.reset()
        with self.assertRaisesRegex(SolverCapacityError, "pairs_per_world"):
            for _ in range(40):
                env.step_(TensorDict({"action": torch.zeros(4, 12, device=env.device)}, [4]))
