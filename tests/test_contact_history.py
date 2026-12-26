"""Contact history transitions and the air-time reward."""

import unittest

import torch
import warp as wp
from tensordict import TensorDict

from newrl.sensors.contact import _accumulate_forces, _reduce_contacts, _update_contact_history
from dataclasses import replace

from newrl.mdp.observations import BodyHeight, BodyLinearVelocity
from newrl.mdp.rewards import (
    FeetAirTimeInRange,
    FeetAirTimeOnContact,
    FeetDutyCycle,
    FeetTimingVariance,
    FootClearance,
)


class ContactHistoryTests(unittest.TestCase):
    def test_sparse_contact_selection_and_moments(self):
        # The same body touches two ground shapes on opposite sides of the
        # pair. Ignore a wall, a missing shape, and an unused capacity slot.
        def ints(values):
            return wp.array(values, dtype=wp.int32, device="cpu")

        def vectors(values):
            return wp.array([[x, 0., 0.] for x in values], dtype=wp.vec3, device="cpu")

        forces = wp.zeros(1, dtype=wp.vec3d, device="cpu")
        moments = wp.zeros(1, dtype=wp.vec4d, device="cpu")
        solved = wp.array([[0., 0., f, 0., 0., 0.] for f in (3., -1., 20., 40., 80.)],
                          dtype=wp.spatial_vector, device="cpu")
        poses = wp.array([wp.transform(wp.vec3(2., 0., 0.), wp.quat_identity())],
                         dtype=wp.transform, device="cpu")
        zero = vectors([0.] * 5)
        wp.launch(
            _reduce_contacts, dim=5, device="cpu",
            inputs=[
                ints([4]), ints([0, 2, 0, -1, 0]), ints([1, 0, 3, 0, 1]),
                vectors([0., 4., 0., 0., 0.]), zero, zero, vectors([2., 2., 0., 0., 0.]),
                solved, ints([0, -1, -1, -1]), poses, ints([0, -1, -1, -1]),
                wp.array([False, True, True, False], dtype=wp.bool, device="cpu"),
            ],
            outputs=[forces, moments],
        )
        self.assertEqual(forces.numpy().tolist(), [[0., 0., 4.]])
        # Contact midpoints at x=2 and x=4 carry weights 3 and 1.
        self.assertEqual(moments.numpy().tolist(), [[10., 0., 0., 4.]])

    def test_substep_events_air_time_and_position(self):
        device = "cpu"
        force = wp.zeros(1, dtype=wp.vec3, device=device)
        moments = wp.array([[2.0, 4.0, 6.0, 2.0]], dtype=wp.vec4d, device=device)
        body_q = wp.array([wp.transform_identity()], dtype=wp.transform, device=device)
        body_ids = wp.zeros(1, dtype=wp.int32, device=device)
        # Same names and order as ContactSensor allocates them, since the kernel
        # takes them positionally.
        history = {
            name: wp.zeros(1, dtype=dtype, device=device)
            for name, dtype in (
                ("previous_loaded", wp.bool),
                ("first_contact", wp.bool),
                ("impact_force_w", wp.vec3),
                ("current_air_time", wp.float32),
                ("last_air_time", wp.float32),
                ("current_contact_time", wp.float32),
                ("last_contact_time", wp.float32),
                ("current_contact_pose_w", wp.transform),
                ("current_contact_pose_valid", wp.bool),
                ("last_contact_pose_w", wp.transform),
                ("last_contact_pose_valid", wp.bool),
            )
        }

        def read(name):
            return wp.to_torch(history[name])

        def tick(load):
            wp.to_torch(force)[0] = torch.tensor([0.0, 0.0, load])
            wp.launch(
                _update_contact_history,
                dim=1,
                inputs=[
                    force, moments, 1.0, 0.1, True, True, body_q, body_ids,
                    *history.values(),
                ],
                device=device,
            )

        tick(5.0)
        self.assertTrue(read("first_contact").item())
        torch.testing.assert_close(read("impact_force_w")[0], torch.tensor([0.0, 0.0, 5.0]))
        self.assertEqual(read("last_air_time").item(), 0.0)
        self.assertAlmostEqual(read("current_contact_time").item(), 0.1)
        for value in history.values():
            value.zero_()
        tick(0.0)
        tick(0.0)
        self.assertAlmostEqual(read("current_air_time").item(), 0.2)
        self.assertEqual(read("current_contact_time").item(), 0.0)
        tick(5.0)
        self.assertTrue(read("first_contact").item())
        torch.testing.assert_close(read("impact_force_w")[0], torch.tensor([0.0, 0.0, 5.0]))
        self.assertAlmostEqual(read("last_air_time").item(), 0.2)
        self.assertEqual(read("current_air_time").item(), 0.0)
        self.assertAlmostEqual(read("current_contact_time").item(), 0.1)
        torch.testing.assert_close(
            read("current_contact_pose_w")[0, :3], torch.tensor([1.0, 2.0, 3.0])
        )
        self.assertTrue(read("current_contact_pose_valid").item())
        self.assertFalse(read("last_contact_pose_valid").item())
        tick(8.0)
        torch.testing.assert_close(read("impact_force_w")[0], torch.tensor([0.0, 0.0, 5.0]))
        wp.to_torch(moments)[0] = torch.tensor([8.0, 10.0, 12.0, 2.0])
        tick(8.0)
        torch.testing.assert_close(
            read("current_contact_pose_w")[0, :3], torch.tensor([4.0, 5.0, 6.0])
        )
        self.assertFalse(read("last_contact_pose_valid").item())
        self.assertAlmostEqual(read("current_contact_time").item(), 0.3)
        tick(0.0)
        self.assertTrue(read("first_contact").item())
        self.assertAlmostEqual(read("current_air_time").item(), 0.1)
        self.assertAlmostEqual(read("last_air_time").item(), 0.2)
        # Lift-off commits the stance that just ended and restarts the swing.
        self.assertAlmostEqual(read("last_contact_time").item(), 0.3)
        self.assertEqual(read("current_contact_time").item(), 0.0)
        torch.testing.assert_close(
            read("last_contact_pose_w")[0, :3], torch.tensor([4.0, 5.0, 6.0])
        )
        self.assertTrue(read("last_contact_pose_valid").item())

    def test_readings_aggregate_over_substeps(self):
        """force_w is the substep mean; loaded holds a touch on any substep."""
        device = "cpu"
        substep_force = wp.zeros(2, dtype=wp.vec3, device=device)
        force = wp.zeros(2, dtype=wp.vec3, device=device)
        loaded = wp.zeros(2, dtype=wp.bool, device=device)
        # Body 0 touches only on the second of four substeps; body 1 is pushed lightly throughout.
        loads = ((0.0, 0.5), (8.0, 0.5), (0.0, 0.5), (0.0, 0.5))
        for body0, body1 in loads:
            sums = wp.array([[0.0, 0.0, body0], [0.0, 0.0, body1]], dtype=wp.vec3d, device=device)
            wp.launch(_accumulate_forces, dim=2, inputs=[sums, 1.0, 0.25],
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


def _bound(observation, count):
    """Bind a body observation to ``count`` leading bodies without a scene."""
    return replace(observation, _indices=torch.arange(count))


class GaitRewardTests(unittest.TestCase):
    def _duty_cycle(self, weight=1.0, cycle_time=0.4, threshold=0.5):
        return FeetDutyCycle(
            sensor="feet",
            base=_bound(BodyLinearVelocity("robot", "base"), 1),
            weight=weight,
            cycle_time=cycle_time,
            velocity_threshold=threshold,
        )

    def _state(self, air, contact, speed):
        physical = TensorDict(
            {
                "feet": {
                    "current_air_time": torch.tensor(air),
                    "current_contact_time": torch.tensor(contact),
                },
                "robot": {
                    "body_twist_w": torch.tensor(
                        [[[x, 0.0, 0.0, 0.0, 0.0, 0.0]] for x in speed]
                    )
                },
            },
            batch_size=[len(speed)],
        )
        return physical

    def test_the_duty_cycle_pays_for_each_phase_up_to_half_the_cycle(self):
        reward = self._duty_cycle()
        # Half the 0.4 s cycle is 0.2 s: 0.15 s pays, 0.25 s pays nothing.
        physical = self._state(
            air=[[0.15, 0.25, 0.0, 0.0]],
            contact=[[0.0, 0.0, 0.1, 0.3]],
            speed=[0.0],
        )
        mdp = TensorDict({"velocity_command": torch.tensor([[0.5, 0.0, 0.0]])}, batch_size=[1])
        torch.testing.assert_close(reward(physical, mdp), torch.tensor([[0.25]]))

    def test_without_a_command_the_duty_cycle_rewards_standing_still(self):
        reward = self._duty_cycle()
        physical = self._state(
            air=[[0.0, 0.3, 0.0]], contact=[[0.1, 0.0, 0.5]], speed=[0.1]
        )
        mdp = TensorDict({"velocity_command": torch.zeros(1, 3)}, batch_size=[1])
        # 0.1 - 0 = 0.1, 0 - 0.3 clipped to -0.2, 0.5 - 0 clipped to 0.2.
        torch.testing.assert_close(reward(physical, mdp), torch.tensor([[0.1]]))

    def test_a_base_still_moving_keeps_the_duty_cycle_on(self):
        reward = self._duty_cycle()
        physical = self._state(air=[[0.15], [0.15]], contact=[[0.0], [0.0]], speed=[0.1, 0.9])
        mdp = TensorDict({"velocity_command": torch.zeros(2, 3)}, batch_size=[2])
        # The slow world falls back to standing (0 - 0.15), the fast one keeps swinging.
        torch.testing.assert_close(reward(physical, mdp), torch.tensor([[-0.15], [0.15]]))

    def test_the_timing_variance_penalizes_disagreeing_durations(self):
        reward = FeetTimingVariance("feet", weight=2.0, cap=0.4)
        physical = TensorDict(
            {
                "feet": {
                    "last_air_time": torch.tensor([[0.2, 0.2, 0.2, 0.2], [0.0, 0.4, 0.0, 0.4]]),
                    "last_contact_time": torch.tensor([[0.3, 0.3, 0.3, 0.3], [1.0, 0.4, 0.4, 0.4]]),
                }
            },
            batch_size=[2],
        )
        # Even feet cost nothing; the clip caps the second world's outlier, whose
        # swing variance is then 0.04 and whose stance variance is zero.
        torch.testing.assert_close(reward(physical, None), torch.tensor([[0.0], [-0.08]]))
        self.assertEqual(reward.bounds.step, (-2.0 * 0.4**2 / 2.0, 0.0))

    def test_foot_clearance_only_asks_moving_feet_to_lift(self):
        reward = FootClearance(
            "feet", weight=1.0, target_height=0.1, scale=0.5, speed_scale=2.0
        )
        reward = replace(
            reward,
            _height=_bound(BodyHeight("robot", "feet"), 2),
            _velocity=_bound(BodyLinearVelocity("robot", "feet"), 2),
        )
        physical = TensorDict(
            {
                "robot": {
                    "body_pose_w": torch.tensor(
                        [[[0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0]] * 2] * 2
                    ),
                    "body_twist_w": torch.tensor(
                        [[[0.0] * 6] * 2, [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * 2]
                    ),
                }
            },
            batch_size=[2],
        )
        # A planted foot is excused whatever its height; a moving one is charged
        # tanh(2) of its squared 0.2 m error, twice.
        error = 2 * 0.2**2 * torch.tensor(2.0).tanh()
        torch.testing.assert_close(
            reward(physical, None), torch.stack((torch.ones(1), (-error / 0.5).exp()[None]))
        )


