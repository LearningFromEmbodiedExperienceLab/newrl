import unittest

import torch

from newrl.mdp.actions import JointPosition
from newrl.mdp.actions.joint import _JointPosition, _resolve_values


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
