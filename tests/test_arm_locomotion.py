"""Spot with arm: legs from the policy, arm targets from the MDP command."""

import unittest
from dataclasses import replace

import torch
from tensordict import TensorDict

from newrl.core.env import StatefulEnvironment, StatelessEnvironment
from newrl.mdp.episode_ends import Timeout
from newrl.tasks.locomotion.configs import SpotArmLoco


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class ArmLocomotionTests(unittest.TestCase):
    def test_arm_tracks_command_outside_the_policy(self):
        config = replace(
            SpotArmLoco(), num_envs=4, graph_capture=False,
            randomization=None, output_physical_fields=(("robot", "joint_pos"),),
        )
        config.mdp.perturbations.clear()
        env = StatefulEnvironment(config)
        robot = env.scene.entities["robot"]
        arm, _ = robot.find_joints("arm_.*")
        self.assertEqual(env.action_dim, 12)
        self.assertEqual(env.scene.actions.symmetry_transform().indices.numel(), 12)
        for group in env.mdp.observations.values():
            group.symmetry_transform(env.scene)

        output = env.reset()
        commands, errors = [], []
        for _ in range(150):
            command = env.mdp_state["arm_command"].clone()
            output = env.step_(TensorDict({"action": torch.zeros(4, 12, device=env.device)}, [4]))["next"]
            commands.append(command)
            errors.append(output["physical_state", "robot", "joint_pos"][:, arm] - command)
        commands = torch.stack(commands, 1)
        lower, upper = env.mdp._arm_bounds
        self.assertTrue(((commands >= lower - 1e-5) & (commands <= upper + 1e-5)).all())
        # The command moves at a bounded speed and the drives follow it.
        steps = commands.diff(dim=1).abs().amax(-1)
        self.assertGreater(float(steps.amax()), 0)
        self.assertLessEqual(float(steps.amax()), env.mdp.arm_speed[1] * env.control_dt + 1e-5)
        settled = torch.stack(errors[50:], 1).abs().mean()
        self.assertLess(float(settled), 0.1)

    def test_stateful_stateless_parity_with_partial_resets(self):
        config = replace(SpotArmLoco(), num_envs=3, deterministic=True)
        config.mdp = replace(config.mdp, hold_steps=5, arm_hold_steps=(3, 7))
        config.mdp.truncations["timeout"] = Timeout(18)
        stateful = StatefulEnvironment(config)
        stateless = StatelessEnvironment(config)

        def compare(sim, mdp, actual, expected):
            torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
            live_sim, live_mdp = stateful.snapshot()
            torch.testing.assert_close(live_mdp, mdp, atol=2e-3, rtol=2e-3)
            torch.testing.assert_close(live_sim, sim, atol=2e-3, rtol=2e-3)

        sim, mdp, expected = stateless.reset()
        compare(sim, mdp, stateful.reset(), expected)
        phase = torch.arange(3 * 12, device=stateful.device).reshape(3, 12)
        for step in range(30):
            action = 0.1 * (phase + 0.17 * step).sin()
            actual = stateful.step_(TensorDict({"action": action}, [3]))["next"]
            sim, mdp, expected = stateless.step(sim, mdp, TensorDict({"action": action}, [3]))
            compare(sim, mdp, actual, expected)
            if step in (9, 21):
                ids = torch.tensor([1] if step == 9 else [0, 2], device=stateful.device)
                sim, mdp, expected = stateless.reset(sim, mdp, env_ids=ids)
                compare(sim, mdp, stateful.reset(ids), expected)


if __name__ == "__main__":
    unittest.main()
