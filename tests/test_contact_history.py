"""Contact history transitions and the air-time reward."""

import unittest

import torch
import warp as wp
from tensordict import TensorDict

from newrl.sensors.contact import _accumulate_forces, _update_contact_history
from newrl.mdp.rewards import FeetAirTimeInRange, FeetAirTimeOnContact


class ContactHistoryTests(unittest.TestCase):
    def test_substep_events_air_time_and_position(self):
        device = "cpu"
        force = wp.zeros(1, dtype=wp.vec3, device=device)
        positions = wp.array([[[1.0, 2.0, 3.0]]], dtype=wp.vec3, device=device)
        weights = wp.array([[2.0]], dtype=wp.float32, device=device)
        body_q = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
        body_ids = wp.zeros(1, dtype=wp.int32, device=device)
        history = [
            wp.zeros(1, dtype=dtype, device=device)
            for dtype in (
                wp.bool, wp.bool, wp.vec3, wp.float32, wp.float32,
                wp.transform, wp.bool, wp.transform, wp.bool,
            )
        ]

        def tick(load):
            wp.to_torch(force)[0] = torch.tensor([0.0, 0.0, load])
            wp.launch(
                _update_contact_history,
                dim=1,
                inputs=[
                    force, positions, weights, 1.0, 0.1, True, True, body_q, body_ids,
                    *history,
                ],
                device=device,
            )

        tick(5.0)
        self.assertTrue(wp.to_torch(history[1]).item())
        torch.testing.assert_close(wp.to_torch(history[2])[0], torch.tensor([0.0, 0.0, 5.0]))
        self.assertEqual(wp.to_torch(history[4]).item(), 0.0)
        for value in history:
            value.zero_()
        tick(0.0)
        tick(0.0)
        self.assertAlmostEqual(wp.to_torch(history[3]).item(), 0.2)
        tick(5.0)
        self.assertTrue(wp.to_torch(history[1]).item())
        torch.testing.assert_close(wp.to_torch(history[2])[0], torch.tensor([0.0, 0.0, 5.0]))
        self.assertAlmostEqual(wp.to_torch(history[4]).item(), 0.2)
        torch.testing.assert_close(
            wp.to_torch(history[5])[0, :3], torch.tensor([1.0, 2.0, 3.0])
        )
        self.assertTrue(wp.to_torch(history[6]).item())
        self.assertFalse(wp.to_torch(history[8]).item())
        tick(8.0)
        torch.testing.assert_close(wp.to_torch(history[2])[0], torch.tensor([0.0, 0.0, 5.0]))
        wp.to_torch(positions)[0, 0] = torch.tensor([4.0, 5.0, 6.0])
        tick(8.0)
        torch.testing.assert_close(
            wp.to_torch(history[5])[0, :3], torch.tensor([4.0, 5.0, 6.0])
        )
        self.assertFalse(wp.to_torch(history[8]).item())
        tick(0.0)
        self.assertTrue(wp.to_torch(history[1]).item())
        self.assertAlmostEqual(wp.to_torch(history[3]).item(), 0.1)
        self.assertAlmostEqual(wp.to_torch(history[4]).item(), 0.2)
        torch.testing.assert_close(
            wp.to_torch(history[7])[0, :3], torch.tensor([4.0, 5.0, 6.0])
        )
        self.assertTrue(wp.to_torch(history[8]).item())

    def test_readings_aggregate_over_substeps(self):
        """force_w is the substep mean; loaded holds a touch on any substep."""
        device = "cpu"
        substep_force = wp.zeros(2, dtype=wp.vec3, device=device)
        force = wp.zeros(2, dtype=wp.vec3, device=device)
        loaded = wp.zeros(2, dtype=wp.bool, device=device)
        # Body 0 touches only on the second of four substeps; body 1 is pushed lightly throughout.
        loads = ((0.0, 0.5), (8.0, 0.5), (0.0, 0.5), (0.0, 0.5))
        for body0, body1 in loads:
            matrix = wp.array([[[0.0, 0.0, body0]], [[0.0, 0.0, body1]]], dtype=wp.vec3, device=device)
            wp.launch(_accumulate_forces, dim=2, inputs=[matrix, 1.0, 0.25],
                      outputs=[substep_force, force, loaded], device=device)
        torch.testing.assert_close(wp.to_torch(force)[:, 2], torch.tensor([2.0, 0.5]))
        self.assertEqual(wp.to_torch(loaded).tolist(), [True, False])
        torch.testing.assert_close(wp.to_torch(substep_force)[:, 2], torch.tensor([0.0, 0.5]))

    def test_air_time_reward_strict_thresholds(self):
        reward = FeetAirTimeInRange("feet", weight=2.0, threshold_min=0.1, threshold_max=0.5)
        physical = TensorDict(
            {
                "feet": {
                    "current_air_time": torch.tensor(
                        [[0.0, 0.1, 0.2, 0.5], [0.15, 0.3, 0.4, 0.8]]
                    )
                }
            },
            batch_size=[2],
        )
        torch.testing.assert_close(reward(physical, None), torch.tensor([[2.0], [6.0]]))

    def test_air_time_on_contact_uses_last_air_at_touchdown(self):
        reward = FeetAirTimeOnContact("feet", weight=2.0, threshold=0.5, threshold_max=1.0)
        physical = TensorDict(
            {
                "feet": {
                    "first_contact": torch.tensor([[True, False, True], [False, False, True]]),
                    "last_air_time": torch.tensor([[0.7, 1.0, 0.4], [0.9, 0.2, 2.0]]),
                }
            },
            batch_size=[2],
        )
        torch.testing.assert_close(reward(physical, None), torch.tensor([[0.2], [1.0]]))
