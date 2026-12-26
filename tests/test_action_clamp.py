import unittest
from types import SimpleNamespace

import torch
import warp as wp
from tensordict import TensorDict

from newrl.core.env import StatefulEnvironment
from newrl.core.mdp import ActionChannel, RewardBounds

from newrl.mdp.actions import JointPosition
from newrl.mdp.actions.joint import _JointPosition, _resolve_values
from newrl.mdp.rewards import ActionClip
from newrl.tasks.maneuver.configs import G1JumpTurn


class JointActionClampTests(unittest.TestCase):
    def test_regex_values_cover_selected_joints(self):
        labels = ["left_knee_joint", "right_knee_joint", "waist_yaw_joint"]
        values = _resolve_values(
            {".*_knee_joint": 4.0, "waist_yaw_joint": 3.0}, labels, "action clamps"
        )
        self.assertEqual(values, (4.0, 4.0, 3.0))

    def test_invalid_clamp_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            JointPosition(clamp=0.0)

    def test_position_command_is_clamped_before_scale(self):
        action = object.__new__(_JointPosition)
        action.nominal = torch.zeros(2, 2)
        action.scale = torch.tensor([0.5, 0.1])
        action.clamp = torch.tensor([4.0, 8.0])
        action.command = torch.empty(2, 2)
        raw = torch.tensor([[10.0, -10.0], [-5.0, 5.0]])
        action.process_action(raw)
        torch.testing.assert_close(raw, torch.tensor([[4.0, -8.0], [-4.0, 5.0]]))
        torch.testing.assert_close(action.command, torch.tensor([[2.0, -0.8], [-2.0, 0.5]]))


class ActionClipTests(unittest.TestCase):
    def setUp(self):
        channels = (ActionChannel("a", limit=4.0), ActionChannel("free"), ActionChannel("b", limit=8.0))
        self.scene = SimpleNamespace(actions=SimpleNamespace(channels=channels),
                                     model=SimpleNamespace(device=wp.get_device("cpu")))
        self.term = ActionClip(weight=0.5)._initialize(self.scene)

    def reward(self, action):
        return self.term(TensorDict({}, [len(action)]), TensorDict({"commanded_action": action}, [len(action)]))

    def test_costs_the_discarded_share_of_limited_channels(self):
        action = torch.tensor([[4.0, 100.0, -8.0], [-8.0, 0.0, 0.0], [5.0, 0.0, -32.0]])
        torch.testing.assert_close(self.reward(action), torch.tensor([[0.0], [-0.25], [-0.5 * (0.2 + 0.75)]]))

    def test_extreme_actions_stay_within_the_declared_bounds(self):
        self.assertEqual(self.term.bounds, RewardBounds(-1.0, 0.0))
        for magnitude in (1e4, 1e20, torch.finfo(torch.float32).max):
            action = torch.full((1, 3), magnitude).requires_grad_()
            reward = self.reward(action)
            self.assertGreaterEqual(float(reward), -1.0)
            reward.sum().backward()
            self.assertTrue(bool(torch.isfinite(action.grad).all()))

    def test_the_gradient_returns_only_clipped_channels(self):
        action = torch.tensor([[6.0, 6.0, -6.0]], requires_grad=True)
        self.reward(action).sum().backward()
        self.assertLess(float(action.grad[0, 0]), 0.0)
        self.assertEqual(action.grad[0, 1:].tolist(), [0.0, 0.0])

    def test_requires_a_limit(self):
        self.scene.actions.channels = (ActionChannel("free"),)
        with self.assertRaisesRegex(ValueError, "clamp"):
            ActionClip(weight=0.5)._initialize(self.scene)

    def test_g1_jump_turn_reports_its_limits_and_penalty(self):
        cfg = G1JumpTurn()
        cfg.num_envs = 2
        env = StatefulEnvironment(cfg)
        env.reset()
        limits = [channel.limit for channel in env.scene.actions.channels]
        self.assertEqual(sorted(set(limits)), [4.0, 5.0, 8.0])
        action = torch.zeros(2, env.action_dim, device=env.device)
        action[1] = 2 * torch.tensor(limits, device=env.device)
        group = env.mdp.rewards["regularization"]
        reward = env.step_(TensorDict({"action": action}, [2]))["next", "reward", "regularization"]
        penalty = reward[:, group.keys.index("action_clip")]
        torch.testing.assert_close(penalty.cpu(), torch.tensor([0.0, -0.3 * 0.5 * len(limits)]))


if __name__ == "__main__":
    unittest.main()
