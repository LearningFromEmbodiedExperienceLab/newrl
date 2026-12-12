"""Solver options: capacity overflow fails fast, quiet MuJoCo overflow warnings, Steel friction."""

from newrl.collision import NewtonCollisionConfig

from dataclasses import replace
import unittest

import torch
from tensordict import TensorDict

from newrl.tasks.locomotion.configs import AnymalLocoFlat
from newrl.core.env import SolverCapacityError, StatelessEnvironment
from newrl.solver_adapters import MujocoSimConfig, SteelSimConfig


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class SolverOptionTests(unittest.TestCase):
    def test_steel_capacity_overflow_fails_fast(self):
        solver = SteelSimConfig(articulation_constraint_max=1)
        for nan_guard in (True, False):
            with self.subTest(nan_guard=nan_guard):
                env = StatelessEnvironment(replace(AnymalLocoFlat(), num_envs=2, collision=NewtonCollisionConfig(), solver=solver), nan_guard=nan_guard)
                sim, mdp, _ = env.reset()
                action = TensorDict({"action": torch.zeros(2, env.action_dim, device=env.device)}, [2])
                if nan_guard:
                    with self.assertRaisesRegex(SolverCapacityError, "articulation_constraint_max"):
                        env.step(sim, mdp, action)
                else:
                    sim, _, _ = env.step(sim, mdp, action)
                    self.assertTrue(sim["constraint_overflow"].all())

    def test_mujoco_overflow_warnings_are_opt_in(self):
        for warn in (False, True):
            with self.subTest(warn=warn):
                env = StatelessEnvironment(replace(AnymalLocoFlat(), num_envs=1, solver=MujocoSimConfig(warn_overflow=warn)))
                self.assertEqual(bool(env._solver.solver.mjw_model.opt.warn_overflow), warn)

    def test_steel_friction_must_be_known(self):
        with self.assertRaisesRegex(ValueError, "friction"):
            SteelSimConfig(friction="anchors")


if __name__ == "__main__":
    unittest.main()
