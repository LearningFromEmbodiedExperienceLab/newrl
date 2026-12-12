"""Branch rollouts preserve explicit-step behavior without repeated checkpoints."""

from newrl.collision import NewtonCollisionConfig

from dataclasses import replace
import unittest
from unittest.mock import patch

import torch
from tensordict import TensorDict

from newrl.tasks.locomotion.configs import AnymalLocoFlat
from newrl.core.env import StatelessEnvironment
from newrl.mdp.episode_ends import Timeout
from newrl.solver_adapters import MujocoSimConfig, SteelSimConfig


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class BranchRolloutTests(unittest.TestCase):
    def test_sequence_and_policy_match_explicit_steps(self):
        for solver, capture, substeps in ((MujocoSimConfig(), False, 2),
                                          (MujocoSimConfig(), True, 3),
                                          (SteelSimConfig(), True, 3),
                                          (SteelSimConfig(friction="patches"), True, 3)):
            with self.subTest(solver=solver, capture=capture):
                env = StatelessEnvironment(replace(AnymalLocoFlat(), num_envs=3,
                                               collision=NewtonCollisionConfig(), solver=solver,
                                               graph_capture=capture,
                                               substeps=substeps,
                                               deterministic=True))
                env.mdp.terminations.clear()
                env.mdp.truncations.clear()
                env.mdp.truncations["timeout"] = Timeout(3)
                sim, mdp, decision = env.reset()
                mdp["episode_step"][:] = torch.arange(3, device=env.device)[:, None]
                decision["mdp_state", "episode_step"].copy_(mdp["episode_step"])
                original = (sim.clone(), mdp.clone(), decision.clone())
                actions = torch.randn(3, 4, env.action_dim, device=env.device) * 0.1
                current_sim, current_mdp = sim, mdp
                successors = []
                for step in range(4):
                    current_sim, current_mdp, out = env.step(
                        current_sim, current_mdp, TensorDict({"action": actions[:, step]}, [3]))
                    successors.append(out)
                with patch.object(env, "_restore", wraps=env._restore) as restore, \
                     patch.object(env, "_snapshot", wraps=env._snapshot) as snapshot:
                    final_sim, final_mdp, batch = env.rollout_action_sequence(
                        sim, mdp, actions, initial_output=decision)
                    self.assertEqual(restore.call_count, 1)
                    self.assertEqual(snapshot.call_count, 1)
                torch.testing.assert_close(final_sim, current_sim, atol=2e-4, rtol=2e-4)
                torch.testing.assert_close(final_mdp, current_mdp, atol=2e-4, rtol=2e-4)
                torch.testing.assert_close(batch["next"], torch.stack(successors, 1), atol=2e-4, rtol=2e-4)
                torch.testing.assert_close(batch["observation"][:, 0], decision["observation"])
                torch.testing.assert_close(batch["observation"][:, 1:], batch["next", "observation"][:, :-1])
                self.assertEqual(batch["valid"].squeeze(-1).tolist(),
                                 [[True, True, True, False], [True, True, False, False], [True, False, False, False]])
                self.assertFalse(batch["next", "terminated"].any())
                self.assertTrue(batch["next", "truncated"][:, -1].all())
                calls = 0
                buffer = torch.empty_like(actions[:, 0])

                def policy(row):
                    nonlocal calls
                    self.assertFalse(torch.is_grad_enabled())
                    buffer.copy_(actions[:, calls])
                    row["action"] = buffer
                    row["test_policy_field"] = torch.full((3, 1), calls, device=env.device)
                    calls += 1
                    return row

                with patch.object(env, "_snapshot", wraps=env._snapshot) as snapshot:
                    no_sim, policy_mdp, policy_batch = env.rollout_policy(
                        sim, mdp, policy, initial_output=decision, steps=4, snapshot_final=False)
                    self.assertEqual(snapshot.call_count, 0)
                self.assertIsNone(no_sim)
                torch.testing.assert_close(policy_mdp, final_mdp, atol=2e-4, rtol=2e-4)
                torch.testing.assert_close(policy_batch.exclude("test_policy_field"), batch, atol=2e-4, rtol=2e-4)
                self.assertEqual(policy_batch["test_policy_field"][0, :, 0].tolist(), [0, 1, 2, 3])
                for actual, expected in zip((sim, mdp, decision), original):
                    torch.testing.assert_close(actual, expected)
                saved = batch.clone()
                buffer.fill_(123)
                env.step(sim, mdp, TensorDict({"action": actions[:, 0]}, [3]))
                torch.testing.assert_close(batch, saved)
                torch.testing.assert_close(policy_batch["action"], actions)

    def test_checkpoint_rows_tile_into_a_larger_environment(self):
        """Selected checkpoint rows replay in an environment with more worlds and the same config."""
        source = StatelessEnvironment(replace(AnymalLocoFlat(), num_envs=2, substeps=3, deterministic=True))
        target = StatelessEnvironment(replace(AnymalLocoFlat(), num_envs=4, substeps=3, deterministic=True))
        generator = torch.Generator(source.device).manual_seed(0)
        sim, mdp, decision = source.reset()
        for _ in range(5):  # leave the reset pose so contacts and solver history are nontrivial
            action = 0.3 * torch.randn(2, source.action_dim, device=source.device, generator=generator)
            sim, mdp, decision = source.step(sim, mdp, TensorDict({"action": action}, [2]))
        actions = 0.3 * torch.randn(2, 6, source.action_dim, device=source.device, generator=generator)
        rows = torch.tensor([1, 1, 0, 1], device=source.device)
        expected_sim, expected_mdp, expected = source.rollout_action_sequence(
            sim, mdp, actions, initial_output=decision)
        tiled_sim, tiled_mdp, tiled = target.rollout_action_sequence(
            sim[rows], mdp[rows], actions[rows], initial_output=decision[rows])
        torch.testing.assert_close(tiled, expected[rows], atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(tiled_mdp, expected_mdp[rows], atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(tiled_sim, expected_sim[rows], atol=2e-4, rtol=2e-4)

    def test_checkpoint_restores_with_different_solver_settings(self):
        """A planner may roll out an executor's checkpoint with cheaper solver settings."""
        for executor_solver, planner_solver in ((MujocoSimConfig(), MujocoSimConfig(iterations=5, ls_iterations=10)),
                                                (SteelSimConfig(iterations=24), SteelSimConfig(iterations=6))):
            with self.subTest(planner=planner_solver):
                executor = StatelessEnvironment(replace(AnymalLocoFlat(), num_envs=2, collision=NewtonCollisionConfig(), solver=executor_solver, deterministic=True))
                planner = StatelessEnvironment(replace(AnymalLocoFlat(), num_envs=2, collision=NewtonCollisionConfig(), solver=planner_solver, deterministic=True))
                generator = torch.Generator(executor.device).manual_seed(0)
                sim, mdp, decision = executor.reset()
                for _ in range(5):
                    action = 0.3 * torch.randn(2, executor.action_dim, device=executor.device, generator=generator)
                    sim, mdp, decision = executor.step(sim, mdp, TensorDict({"action": action}, [2]))
                actions = 0.3 * torch.randn(2, 6, executor.action_dim, device=executor.device, generator=generator)
                expected_sim, _, _ = executor.rollout_action_sequence(sim, mdp, actions, initial_output=decision)
                planned_sim, _, planned = planner.rollout_action_sequence(sim, mdp, actions, initial_output=decision)
                self.assertTrue(planned["valid"].all())
                # Different settings give a different, nearby model, not an exact replay.
                torch.testing.assert_close(planned_sim["joint_q"], expected_sim["joint_q"], atol=5e-2, rtol=0)

    def test_rollout_rewards_match_action_sequence(self):
        """The rewards-only rollout scores exactly what the full rollout records."""
        for solver in (MujocoSimConfig(), SteelSimConfig()):
            with self.subTest(solver=type(solver).__name__):
                env = StatelessEnvironment(replace(AnymalLocoFlat(), num_envs=3, collision=NewtonCollisionConfig(), solver=solver, deterministic=True))
                env.mdp.terminations.clear()
                env.mdp.truncations.clear()
                env.mdp.truncations["timeout"] = Timeout(3)
                sim, mdp, decision = env.reset()
                mdp["episode_step"][:] = torch.arange(3, device=env.device)[:, None]
                decision["mdp_state", "episode_step"].copy_(mdp["episode_step"])
                actions = torch.randn(3, 4, env.action_dim, device=env.device,
                                      generator=torch.Generator(env.device).manual_seed(0)) * 0.1
                _, _, rows = env.rollout_action_sequence(sim, mdp, actions, initial_output=decision)
                scored = env.rollout_rewards(sim, mdp, actions)
                self.assertEqual(scored.batch_size, torch.Size([3, 4]))
                torch.testing.assert_close(scored["reward"], rows["next", "reward"], atol=2e-4, rtol=2e-4)
                torch.testing.assert_close(scored["valid"], rows["valid"])
                self.assertFalse(scored["valid"][:, -1].all())
                compiled = env.rollout_rewards(sim, mdp, actions, compile_mdp=True)
                torch.testing.assert_close(compiled["reward"], scored["reward"], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(compiled["valid"], scored["valid"])

    def test_invalid_horizon_and_action_shape(self):
        env = StatelessEnvironment(replace(AnymalLocoFlat(), num_envs=2, graph_capture=False))
        sim, mdp, decision = env.reset()
        with self.assertRaisesRegex(ValueError, "positive integer"):
            env.rollout_policy(sim, mdp, lambda row: row, initial_output=decision, steps=0)
        with self.assertRaisesRegex(ValueError, "action sequence"):
            env.rollout_action_sequence(sim, mdp, torch.zeros(2, env.action_dim), initial_output=decision)
