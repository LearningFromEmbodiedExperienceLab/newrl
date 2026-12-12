"""Downstream tasks that drive a frozen controller's command from outside."""

import unittest
from dataclasses import replace
from math import pi

import torch

from tensordict import TensorDict

from newrl.core.env import StatefulEnvironment, StatelessEnvironment
from newrl.tasks.drive import SpotArmDrive, SpotArmPush
from newrl.tasks.locomotion.configs import SpotArmLoco
from newrl.utils.nan_guard import NonFiniteError
from newrl.utils.config import dump, load
from tests.helpers import zero_action


def _build(factory, **fields):
    config = replace(
        factory(), num_envs=6, graph_capture=False,
        output_physical_fields=(("robot", "body_pose_w"), ("box", "body_pose_w")),
        **fields,
    )
    if factory is SpotArmDrive:
        config.output_physical_fields = (("robot", "body_pose_w"),)
    return StatefulEnvironment(config)


class ExternalCommandTests(unittest.TestCase):
    def test_presets_serialize(self):
        for factory in (SpotArmDrive, SpotArmPush):
            with self.subTest(task=factory.__name__):
                task = factory()
                self.assertEqual(load(dump(task)), task)

    def test_downstream_tasks_drop_training_disturbances(self):
        for factory in (SpotArmDrive, SpotArmPush):
            with self.subTest(task=factory.__name__):
                task = factory()
                self.assertEqual(task.mdp.perturbations, {})
                self.assertIsNone(task.randomization)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_a_step_writes_the_command_it_is_given(self):
        env = _build(SpotArmDrive)
        output = env.reset()
        self.assertEqual(
            env.mdp.command_fields, ("velocity_command", "body_command", "arm_command")
        )
        held = env.mdp_state["arm_command"].clone()
        velocity = torch.tensor([0.4, -0.2, 0.1], device=env.device).expand(6, 3)
        inputs = zero_action(env)
        inputs["command"] = TensorDict({"velocity_command": velocity.clone()}, [6])
        before = env.mdp_state.clone()
        env.step_(inputs)
        torch.testing.assert_close(env.mdp_state["velocity_command"], velocity)
        torch.testing.assert_close(env.mdp_state["arm_command"], held)

        # A stateless step writes the same command without touching its input
        # checkpoint, and replaying that checkpoint reproduces the step.
        stateless = StatelessEnvironment(env.config)
        sim, mdp, _ = stateless.reset()
        inputs = zero_action(stateless)
        inputs["command"] = TensorDict({"velocity_command": velocity.clone()}, [6])
        saved = mdp.clone()
        _, after, first = stateless.step(sim, mdp, inputs)
        torch.testing.assert_close(mdp, saved)
        torch.testing.assert_close(after["velocity_command"], velocity)
        _, _, again = stateless.step(sim, mdp, inputs)
        torch.testing.assert_close(again, first)

        with self.assertRaisesRegex(ValueError, "no external command"):
            bad = zero_action(env)
            bad["command"] = TensorDict({"goal_xy": torch.zeros(6, 2, device=env.device)}, [6])
            env.step_(bad)
        with self.assertRaisesRegex(ValueError, "shape"):
            bad = zero_action(env)
            bad["command"] = TensorDict({"velocity_command": torch.zeros(6, 2, device=env.device)}, [6])
            env.step_(bad)
        with self.assertRaises(NonFiniteError):
            bad = zero_action(env)
            bad["command"] = TensorDict(
                {"velocity_command": torch.full((6, 3), float("nan"), device=env.device)}, [6]
            )
            env.step_(bad)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_a_task_sampling_its_own_commands_rejects_external_ones(self):
        config = replace(SpotArmLoco(), num_envs=2, graph_capture=False, randomization=None)
        config.mdp.perturbations.clear()
        env = StatefulEnvironment(config)
        env.reset()
        self.assertEqual(env.mdp.command_fields, ())
        inputs = zero_action(env)
        inputs["command"] = TensorDict(
            {"velocity_command": torch.zeros(2, 3, device=env.device)}, [2]
        )
        with self.assertRaisesRegex(ValueError, "no external command"):
            env.step_(inputs)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_a_reset_returns_the_arm_to_the_task_pose(self):
        env = _build(SpotArmPush)
        env.reset()
        pose = torch.tensor(env.config.mdp.arm_pose, device=env.device)
        torch.testing.assert_close(env.mdp_state["arm_command"], pose.expand(6, -1))
        moved = pose.expand(6, -1).clone()
        moved[:, 0] = 0.5
        inputs = zero_action(env)
        inputs["command"] = TensorDict({"arm_command": moved}, [6])
        env.step_(inputs)
        env.reset(torch.tensor([2], device=env.device))
        torch.testing.assert_close(env.mdp_state["arm_command"][2], pose)
        torch.testing.assert_close(env.mdp_state["arm_command"][0], moved[0])

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_nothing_in_the_task_resamples_a_command(self):
        env = _build(SpotArmDrive)
        env.reset()
        written = torch.tensor([0.4, -0.2, 0.1], device=env.device)
        inputs = zero_action(env)
        inputs["command"] = TensorDict({"velocity_command": written.expand(6, 3).clone()}, [6])
        env.step_(inputs)
        posture = env.mdp_state["body_command"].clone()
        arm = env.mdp_state["arm_command"].clone()
        for _ in range(40):
            env.step_(zero_action(env))
        torch.testing.assert_close(
            env.mdp_state["velocity_command"], written.expand(6, 3).contiguous()
        )
        torch.testing.assert_close(env.mdp_state["body_command"], posture)
        torch.testing.assert_close(env.mdp_state["arm_command"], arm)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_the_box_spawns_ahead_of_the_robot_and_the_goal_beyond_it(self):
        env = _build(SpotArmPush)
        mdp = env.config.mdp
        box_body = env.scene.entities["box"].root_body_index(env.model)
        (base_body,), _ = env.scene.entities["robot"].find_bodies(mdp.root_body)
        output = env.reset()
        base = output["physical_state", "robot", "body_pose_w"][:, base_body]
        box = output["physical_state", "box", "body_pose_w"][:, box_body]
        goal = env.mdp_state["goal_xy"]

        # The box rests on the ground, the spawn offset ahead of the base.
        torch.testing.assert_close(
            box[:, 2], torch.full_like(box[:, 2], mdp.spawn_offset[2])
        )
        ahead = torch.linalg.vector_norm(box[:, :2] - base[:, :2], dim=-1)
        torch.testing.assert_close(
            ahead, torch.full_like(ahead, mdp.spawn_offset[0]), atol=1e-3, rtol=0
        )
        distance = torch.linalg.vector_norm(goal - box[:, :2], dim=-1)
        low, high = mdp.goal_range
        self.assertTrue(bool(((distance >= low) & (distance <= high)).all()))
        # The goal lies ahead of the box, within the configured bearing.
        forward = (box[:, :2] - base[:, :2]) / ahead.unsqueeze(-1)
        heading = (goal - box[:, :2]) / distance.unsqueeze(-1)
        cosine = (forward * heading).sum(-1)
        widest = max(abs(mdp.goal_bearing[0]), abs(mdp.goal_bearing[1]))
        self.assertGreaterEqual(float(cosine.min()), torch.tensor(widest).cos() - 1e-4)
        self.assertLessEqual(widest, pi)

        self.assertEqual(output["observation", "task"].shape, (6, 8))
        reward = env.step_(zero_action(env))["next", "reward", "goal"]
        self.assertEqual(reward.shape, (6, 3))
        self.assertTrue(bool((reward <= 0).all()))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_a_partial_reset_leaves_the_other_worlds_boxes_and_goals_alone(self):
        env = _build(SpotArmPush)
        box_body = env.scene.entities["box"].root_body_index(env.model)
        env.reset()
        for _ in range(10):
            output = env.step_(zero_action(env))["next"]
        before = output["physical_state", "box", "body_pose_w"][:, box_body].clone()
        goals = env.mdp_state["goal_xy"].clone()

        ids = torch.tensor([1, 4], device=env.device)
        after = env.reset(ids)["physical_state", "box", "body_pose_w"][:, box_body]
        keep = torch.tensor([0, 2, 3, 5], device=env.device)
        torch.testing.assert_close(after[keep], before[keep])
        torch.testing.assert_close(env.mdp_state["goal_xy"][keep], goals[keep])
        self.assertFalse(
            bool(torch.isclose(env.mdp_state["goal_xy"][ids], goals[ids]).all())
        )


if __name__ == "__main__":
    unittest.main()
