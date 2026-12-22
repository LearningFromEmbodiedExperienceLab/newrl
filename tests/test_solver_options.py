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

    def test_steel_history_and_partial_reset(self):
        for solver in (
            SteelSimConfig(friction="patches"),
            SteelSimConfig(reuse_kinematics=True, update_mass_matrix_interval=2),
            SteelSimConfig(contact_warmstart=True),
            SteelSimConfig(articulation_constraint_max=None, nesterov_momentum=True),
        ):
            with self.subTest(solver=solver):
                env = StatelessEnvironment(replace(
                    AnymalLocoFlat(), num_envs=4, collision=NewtonCollisionConfig(),
                    solver=solver, compile_mdp=False, deterministic=True,
                ))
                sim, mdp, _ = env.reset()
                action = TensorDict({"action": torch.zeros(4, env.action_dim, device=env.device)}, [4])
                for _ in range(25):
                    sim, mdp, _ = env.step(sim, mdp, action)
                expected, _, _ = env.step(sim, mdp, action)
                ids = torch.tensor([0, 2], device=env.device)
                partial, partial_mdp, _ = env.reset(sim, mdp, env_ids=ids)
                if solver.friction == "patches":
                    self.assertTrue(sim["patch:valid"].any())
                    self.assertFalse(partial["patch:valid"][ids].any())
                torch.testing.assert_close(partial[1::2], sim[1::2])
                branched, _, _ = env.step(partial, partial_mdp, action)
                torch.testing.assert_close(branched["joint_q"][1::2], expected["joint_q"][1::2])
                replay, _, _ = env.step(sim, mdp, action)
                torch.testing.assert_close(replay, expected)
                if solver.friction == "patches":
                    target = StatelessEnvironment(replace(env.config, num_envs=6))
                    rows = torch.tensor([1, 0, 2, 3, 1, 1], device=env.device)
                    tiled, _, _ = target.step(sim[rows], mdp[rows], action[rows])
                    torch.testing.assert_close(tiled, expected[rows], atol=2e-4, rtol=2e-4)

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
