import math
import unittest
from dataclasses import replace

import torch
from tensordict import TensorDict

from newrl.tasks.maneuver.configs import G1JumpChain, G1JumpRhythm, G1JumpRhythmTwoFoot
from newrl.utils.math import quat_from_yaw


class JumpRhythmTests(unittest.TestCase):
    def setUp(self):
        self.mdp = G1JumpRhythm().mdp
        self.state = self.mdp.initial_state(2, 1, torch.device('cpu'))
        self.state['maneuver_origin'][:, 2] = .8
        self.state['maneuver_previous_quat'][:, 3] = 1.
        self.state['maneuver_grounded'][:] = True
        self.state['maneuver_target_displacement'][:, 0] = 1.
        self.state['maneuver_target_rotation'][:] = math.pi / 2
        self.state['jump_continue'][:] = True
        self.state['jump_next'][:] = torch.tensor([1., 0., 1.5 * math.pi])
        self.reward = self.mdp.rewards['task'].terms[0][1]
        self.observe = self.mdp.observations['command'].terms[0][1]
        pose = torch.zeros(2, 1, 7)
        pose[:, 0, 0] = torch.tensor([1.05, 1.3])
        pose[:, 0, 2] = 1.0
        pose[:, 0, 3:] = quat_from_yaw(torch.full((2,), math.pi / 2))
        self.physical = TensorDict({'robot': {'body_pose_w': pose},
                                    'feet_ground': {'loaded': torch.zeros(2, 1, dtype=torch.bool)}}, [2])

    def land(self):
        for _ in range(self.mdp.goal.min_air_steps):
            self.mdp._advance_task_state(self.physical, self.state)
        self.physical['feet_ground', 'loaded'][:] = True
        self.physical['robot', 'body_pose_w'][..., 2] = .8
        self.assertFalse(self.reward(self.physical, self.state)[1].any())
        self.mdp._advance_task_state(self.physical, self.state)

    def test_landing_does_not_advance_or_pay_until_boundary(self):
        self.land()
        state = self.state
        self.assertFalse(state['jump_index'].any())
        self.assertTrue(state['maneuver_landed'].all())
        pose = self.physical['robot', 'body_pose_w']
        origin = pose[:, 0, :3].clone()
        pose[:, 0, 0] += .08
        pose[:, 0, 3:] = quat_from_yaw(torch.full((2,), math.pi / 2 + .1))
        state['jump_step'][:] = 99
        command = self.observe(self.physical, state)
        torch.testing.assert_close(command[:, 18], torch.full((2,), .99))
        value, active = self.reward(self.physical, state)
        self.assertTrue(active.all())
        torch.testing.assert_close(value[:, 0], torch.tensor([150., 0.]))
        self.mdp._advance_task_state(self.physical, state)
        self.assertFalse(self.mdp.terminations['horizon'](self.physical, state).any())
        self.assertTrue((state['jump_index'] == 1).all())
        self.assertTrue(state['jump_continue'].all())
        self.assertFalse(state['jump_step'].any())
        torch.testing.assert_close(state['maneuver_origin'], origin)
        torch.testing.assert_close(state['maneuver_rotation'], torch.full((2, 1), .1))
        torch.testing.assert_close(state['maneuver_target_displacement'], torch.tensor([[0., 1.], [0., 1.]]))
        self.assertFalse(self.reward(self.physical, state)[0].any())

    def test_no_landing_ends_at_slot_deadline(self):
        self.state['jump_step'][:] = 99
        self.mdp._advance_task_state(self.physical, self.state)
        self.assertTrue(self.mdp.terminations['horizon'](self.physical, self.state).all())
        self.assertFalse(self.state['jump_index'].any())

    def test_recovery_cannot_supply_missing_height(self):
        self.state['jump_continue'].zero_()
        self.physical['robot', 'body_pose_w'][..., 2] = .82
        self.land()
        self.physical['robot', 'body_pose_w'][..., 2] = 1.
        self.state['jump_step'][:] = 192
        self.state['maneuver_stable_steps'][:] = 100
        self.assertFalse(self.reward(self.physical, self.state)[0].any())
        self.mdp._advance_task_state(self.physical, self.state)
        self.assertTrue((self.state['maneuver_height'] < .065).all())
        self.assertTrue(self.mdp.terminations['horizon'](self.physical, self.state).all())

    def test_shallow_unload_does_not_earn_jump_payment(self):
        self.state['jump_step'][:] = 99
        self.state['maneuver_height'][:] = .1
        self.state['maneuver_landed'][:] = True
        value, active = self.reward(self.physical, self.state)
        self.assertTrue(active.all())
        self.assertFalse(value.any())

    def test_boundary_reset_preserves_demonstrated_memory(self):
        self.land()
        prior = self.state.clone()
        prior['jump_step'][:] = 100
        prior['jump_continue'].zero_()
        prior['jump_index'][:] = 2
        prior['jump_next'].zero_()
        prior['action_history'][:] = .7
        online = self.mdp.prepare_prior_reset(prior, self.state)
        self.assertTrue((online['jump_index'] == 1).all())
        self.assertTrue(online['jump_continue'].all())
        self.assertFalse(online['maneuver_landed'].any())
        self.assertFalse(online['jump_step'].any())
        self.assertTrue(prior['maneuver_landed'].all())
        self.assertTrue((prior['jump_index'] == 2).all())
        torch.testing.assert_close(online['action_history'], prior['action_history'])


class TwoFootRhythmTests(unittest.TestCase):
    def setUp(self):
        self.mdp = G1JumpRhythmTwoFoot().mdp
        self.mdp._body_index = 0
        group = self.mdp.rewards['task']
        self.reward = replace(group.terms[0][1], _index=0, _feet=(1, 2))
        self.mdp.rewards['task'] = replace(group, terms=(('success', self.reward),))
        self.observe = replace(self.mdp.observations['command'].terms[0][1], _index=0)
        self.state = self.mdp.initial_state(1, 1, torch.device('cpu'))
        self.state['maneuver_origin'][:, 2] = .8
        self.state['maneuver_previous_quat'][:, 3] = 1.
        self.state['maneuver_target_displacement'][:, 0] = 1.
        self.state['maneuver_target_rotation'][:] = 0.
        self.state['jump_continue'][:] = True
        pose = torch.zeros(1, 3, 7)
        pose[..., 6] = 1.
        pose[:, 0, :3] = torch.tensor([1., 0., .95])
        pose[0, 1:, :2] = torch.tensor(self.reward.foot_offsets) + torch.tensor([1., 0.])
        self.physical = TensorDict({'robot': {'body_pose_w': pose},
                                    'feet_ground': {'loaded': torch.zeros(1, 2, dtype=torch.bool)}}, [1])
        self.step(True, True)

    def step(self, left, right, count=1):
        self.physical['feet_ground', 'loaded'][0] = torch.tensor([left, right])
        for _ in range(count):
            self.mdp._advance_task_state(self.physical, self.state)

    def paid(self):
        self.state['jump_step'][:] = 99
        return self.reward(self.physical, self.state)[0].item()

    def test_close_touchdowns_land_and_pay(self):
        self.step(False, False, 10)
        self.step(True, False, 2)
        self.assertFalse(self.state['maneuver_landed'].item())
        self.step(True, True)
        self.assertTrue(self.state['maneuver_landed'].item())
        self.assertEqual(self.paid(), 150.)
        torch.testing.assert_close(self.observe(self.physical, self.state)[0, 23:29],
                                   torch.tensor([0., 0., 0., 0., 1., 1.]))

    def test_short_flight_does_not_land(self):
        self.step(False, False, 9)
        self.step(True, True)
        self.assertFalse(self.state['maneuver_landed'].item())

    def test_late_foot_fails_until_another_flight(self):
        self.step(False, False, 10)
        self.step(True, False, 3)
        self.step(True, True)
        # Neither tapping again nor walking on repairs the landing, or pays for settling.
        self.step(False, True)
        self.step(True, True, 5)
        self.assertFalse(self.state['maneuver_landed'].item())
        self.state['jump_continue'][:] = False
        for _, term in self.mdp.rewards['settle'].terms:
            if term.component != 'arms':
                self.assertEqual(replace(term, _index=0, _root_index=0)(self.physical, self.state).item(), 0.)
        self.step(False, False, 10)
        self.step(True, True)
        self.assertTrue(self.state['maneuver_landed'].item())

    def test_misplaced_foot_is_unpaid_and_observed(self):
        self.physical['robot', 'body_pose_w'][0, 2, 0] += .2
        self.step(False, False, 10)
        self.step(True, True)
        self.assertEqual(self.paid(), 0.)
        self.assertAlmostEqual(self.observe(self.physical, self.state)[0, 25].item(), .2, places=5)

    def test_handoff_clears_foot_memory(self):
        self.step(False, False, 10)
        self.step(True, True)
        self.state['jump_step'][:] = 99
        self.step(True, True)
        self.assertEqual(self.state['jump_index'].item(), 1)
        self.assertFalse(self.state['jump_foot_touchdown'].any())
        self.assertTrue((self.state['jump_foot_first_step'] == -1).all())

    def test_goal_points_ring_each_foot_target(self):
        rings = self.mdp.goal_points(self.state)[:, -16:].reshape(1, 2, 8, 3).mean(2)
        torch.testing.assert_close(rings[..., :2], self.physical['robot', 'body_pose_w'][:, 1:, :2])


class JumpChainTests(TwoFootRhythmTests):
    """The landing rules are inherited; payments are graded."""

    def setUp(self):
        super().setUp()
        landing = self.mdp
        self.mdp = G1JumpChain().mdp
        self.mdp._body_index = 0
        group = self.mdp.rewards['task']
        self.touchdown, self.recovery = (replace(term, _index=0, _feet=(1, 2)) for _, term in group.terms)
        self.mdp.rewards['task'] = replace(group, terms=(('touchdown', self.touchdown), ('recovery', self.recovery)))
        self.mdp.metrics['success'] = replace(self.mdp.metrics['success'], _index=0, _feet=(1, 2))
        self.strict = self.mdp.metrics['success']
        self.assertEqual(replace(landing.goal, takeoff_radius=.15), self.mdp.goal)
        state = self.mdp.initial_state(1, 1, torch.device('cpu'))
        state.update(self.state)
        self.state = state
        self.observe = replace(self.mdp.observations['command'].terms[0][1], _index=0)
        feet = self.mdp._foot_positions(self.physical)
        for name in ('jump_stance', 'jump_support', 'jump_takeoff'):
            self.state[name] = feet.clone()

    def paid(self):
        """The strict check at the slot end, as the shared landing tests expect."""
        self.state['jump_step'][:] = 99
        return 150 * self.strict(self.physical, self.state)[0].item()

    def land(self):
        self.step(False, False, 10)
        self.physical['feet_ground', 'loaded'][:] = True
        value = self.touchdown(self.physical, self.state).item()
        self.step(True, True)
        return value

    def test_perfect_touchdown_pays_once_in_either_role(self):
        for continuing in (True, False):
            with self.subTest(continuing=continuing):
                self.setUp()
                self.state['jump_continue'][:] = continuing
                self.assertAlmostEqual(self.land(), 150., places=3)
                self.assertEqual(self.touchdown(self.physical, self.state).item(), 0.)

    def test_payment_falls_with_foot_and_turn_error(self):
        self.physical['robot', 'body_pose_w'][0, 1:, 0] += .15
        self.assertAlmostEqual(self.land(), 150 * math.exp(-1), places=3)
        self.setUp()
        self.state['maneuver_target_rotation'][:] = 0.
        self.state['maneuver_rotation'][:] = .35
        self.assertAlmostEqual(self.land(), 150 * math.exp(-1), places=3)
        self.setUp()
        self.physical['robot', 'body_pose_w'][0, 1:, 0] += .45
        self.assertLess(self.land(), .1)

    def test_success_checks_the_feet_not_the_pelvis(self):
        for continuing in (True, False):
            for foot_shift, passed in ((0., True), (.2, False)):
                with self.subTest(continuing=continuing, foot_shift=foot_shift):
                    self.setUp()
                    self.state['jump_continue'][:] = continuing
                    self.physical['robot', 'body_pose_w'][0, 0, 0] -= .3
                    self.physical['robot', 'body_pose_w'][0, 1:, 0] += foot_shift
                    self.land()
                    self.state['jump_step'][:] = 99 if continuing else 192
                    self.state['maneuver_stable_steps'][:] = 100
                    self.assertEqual(self.strict(self.physical, self.state)[0].item() > 0, passed)
                    old = replace(self.strict, body_target=True)
                    self.assertEqual(old(self.physical, self.state)[0].item(), 0.)

    def test_low_jump_is_unpaid(self):
        self.physical['robot', 'body_pose_w'][0, 0, 2] = .85
        self.state['maneuver_height'][:] = 0.
        self.assertEqual(self.land(), 0.)

    def test_recovery_repeats_the_touchdown_score(self):
        self.state['jump_continue'][:] = False
        self.physical['robot', 'body_pose_w'][0, 1:, 0] += .15
        landed = self.land()
        self.state['jump_step'][:] = 192
        self.assertEqual(self.recovery(self.physical, self.state).item(), 0.)
        self.state['maneuver_stable_steps'][:] = 100
        self.assertAlmostEqual(self.recovery(self.physical, self.state).item(), landed, places=3)
        self.state['jump_continue'][:] = True
        self.assertEqual(self.recovery(self.physical, self.state).item(), 0.)

    def test_episode_success_needs_every_jump_and_the_stop(self):
        self.land()
        self.state['jump_step'][:] = 99
        self.step(True, True)
        self.assertEqual((self.state['jump_hits'].item(), self.state['jump_index'].item()), (1, 1))
        total = torch.zeros(1)
        self.state['jump_continue'][:] = False
        self.assertFalse(self.mdp.episode_success('task', total, self.state).item())
        self.state['jump_hits'][:] = 2
        self.assertTrue(self.mdp.episode_success('task', total, self.state).item())
        self.state['jump_continue'][:] = True
        self.assertFalse(self.mdp.episode_success('task', total, self.state).item())

    def test_walking_before_takeoff_is_unpaid(self):
        for distance, paid in ((.1, 150.), (.2, 0.)):
            with self.subTest(distance=distance):
                self.setUp()
                self.state['jump_continue'][:] = False
                self.state['jump_stance'][:, 0, 0] -= distance
                command = self.observe(self.physical, self.state)[0]
                self.assertAlmostEqual(command[29].item(), distance, places=5)
                self.assertEqual(command[33].item(), 0.)
                self.assertAlmostEqual(self.land(), paid, places=3)
                self.assertAlmostEqual(self.observe(self.physical, self.state)[0, 33].item(), distance, places=5)
                for _, term in self.mdp.rewards['settle'].terms:
                    if term.component == 'facing':
                        value = replace(term, _index=0, _root_index=0)(self.physical, self.state).item()
                        self.assertEqual(value > 0, paid > 0)
                self.assertEqual(self.mdp.metrics['success']._accurate(
                    self.physical, self.state, self.state).item(), paid > 0)

    def test_short_hops_before_takeoff_count_as_walking(self):
        self.step(False, False, 5)
        self.physical['robot', 'body_pose_w'][0, 1:, 0] += .3
        self.step(True, True)
        self.state['maneuver_target_displacement'][:, 0] += .3
        self.assertEqual(self.land(), 0.)

    def test_handoff_keeps_standing_height_and_landing_feet(self):
        self.land()
        landing = self.mdp._foot_positions(self.physical).clone()
        self.physical['robot', 'body_pose_w'][0, 0, 2] = .6
        self.physical['robot', 'body_pose_w'][0, 1:, 0] += .5
        self.state['jump_step'][:] = 99
        self.step(True, True)
        self.assertEqual(self.state['jump_index'].item(), 1)
        torch.testing.assert_close(self.state['jump_stance'], landing)
        self.assertAlmostEqual(self.state['maneuver_origin'][0, 2].item(), .8, places=5)
        self.assertEqual(self.state['maneuver_height'].item(), 0.)

    def test_landing_on_the_last_step_sets_the_next_stance(self):
        self.step(False, False, 10)
        self.physical['robot', 'body_pose_w'][0, 1:, 0] += .05
        self.state['jump_step'][:] = 99
        self.step(True, True)
        self.assertEqual(self.state['jump_index'].item(), 1)
        torch.testing.assert_close(self.state['jump_stance'], self.mdp._foot_positions(self.physical))

    def test_continuation_is_random(self):
        rng = self.mdp.initial_state(4096, 1, torch.device('cpu'))['command_rng'].clone()
        rng[:] = torch.randint(1, 2147483647, rng.shape)
        drawn = self.mdp._lookahead(rng, torch.zeros(4096, 1, dtype=torch.long))['jump_continue']
        self.assertAlmostEqual(drawn.float().mean().item(), .5, delta=.05)

    def test_value_bound_allows_one_payment_per_slot(self):
        bounds, gamma = self.touchdown.bounds, .99
        best = 150 * (1 + gamma ** 11 / (1 - gamma ** 100))
        self.assertAlmostEqual(bounds.discounted(gamma)[1], best, places=3)
