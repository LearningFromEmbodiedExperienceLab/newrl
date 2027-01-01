import math
import unittest

import torch
from tensordict import TensorDict

from newrl.tasks.maneuver.configs import G1Jump, G1JumpStream
from newrl.tasks.maneuver.mdp import ManeuverReward
from newrl.tasks.maneuver.stream import StreamObservation, StreamReward
from newrl.utils.math import quat_from_yaw


class JumpStreamTests(unittest.TestCase):
    def setUp(self):
        self.mdp = G1JumpStream(jumps=2).mdp
        self.state = self.mdp.initial_state(2, 1, torch.device('cpu'))
        self.state['maneuver_origin'][:, 2] = .8
        self.state['maneuver_previous_quat'][:, 3] = 1.
        self.state['maneuver_grounded'][:] = True
        self.state['maneuver_target_displacement'][:, 0] = 1.
        self.state['maneuver_target_rotation'][:] = math.pi / 2
        self.state['jump_continue'][:] = True
        self.state['jump_next'][:] = torch.tensor([1., 0., 1.5 * math.pi])
        self.reward = StreamReward(self.mdp.goal, weight=150.)
        self.observe = StreamObservation(self.mdp.goal)
        pose = torch.zeros(2, 1, 7)
        pose[:, 0, 0] = torch.tensor([1.05, 1.3])
        pose[:, 0, 2] = .95
        pose[:, 0, 3:] = quat_from_yaw(torch.full((2,), math.pi / 2))
        self.physical = TensorDict({'robot': {'body_pose_w': pose},
                                    'feet_ground': {'loaded': torch.zeros(2, 1, dtype=torch.bool)}}, [2])

    def land(self):
        for _ in range(self.mdp.goal.min_air_steps):
            self.mdp._advance_task_state(self.physical, self.state)
        self.physical['feet_ground', 'loaded'][:] = True
        self.physical['robot', 'body_pose_w'][..., 2] = .8

    def test_promote_on_hit_and_miss_without_reset(self):
        self.land()
        state = self.state
        state['jump_step'][:] = self.mdp.goal.horizon - 1
        state['episode_step'][:] = 500
        state['action_history'][:] = .4
        reward, active = self.reward(self.physical, state)
        self.assertTrue(active.all())
        torch.testing.assert_close(reward[:, 0], torch.tensor([150., 0.]))
        self.mdp._advance_task_state(self.physical, state)
        self.assertFalse(self.mdp.terminations['horizon'](self.physical, state).any())
        self.assertTrue((state['episode_step'] == 500).all())
        self.assertTrue((state['action_history'] == .4).all())
        self.assertTrue((state['jump_index'] == 1).all())
        self.assertTrue(state['maneuver_grounded'].all())
        for name in ('jump_continue', 'jump_next', 'jump_step', 'maneuver_rotation', 'maneuver_landed',
                     'maneuver_max_air', 'maneuver_stable_steps', 'maneuver_takeoff', 'maneuver_height'):
            self.assertFalse(state[name].any(), name)
        torch.testing.assert_close(state['maneuver_origin'], self.physical['robot', 'body_pose_w'][:, 0, :3])
        torch.testing.assert_close(state['maneuver_target_displacement'], torch.tensor([[0., 1.], [0., 1.]]))
        command = self.observe(self.physical, state)
        torch.testing.assert_close(command[:, :5], torch.tensor([[1., 0., 1.5 * math.pi, 1., 0.]]).expand(2, -1))
        self.assertFalse(self.reward(self.physical, state)[0].any())

    def test_single_jump_matches_original_recovery(self):
        self.state['jump_continue'][:] = False
        self.state['jump_next'].zero_()
        self.land()
        original = ManeuverReward(G1Jump().mdp.goal, weight=150.)
        for step in range(self.mdp.goal.min_air_steps, self.mdp.goal.horizon):
            self.state['episode_step'][:] = step
            torch.testing.assert_close(self.reward(self.physical, self.state), original(self.physical, self.state))
            self.mdp._advance_task_state(self.physical, self.state)
        self.assertTrue(self.mdp.terminations['horizon'](self.physical, self.state).all())
        self.assertTrue(self.state['maneuver_landed'].all())

    def test_third_command_and_global_time_are_hidden(self):
        other = self.state.clone()
        other['episode_step'] += 300
        other['jump_index'] += 2
        torch.testing.assert_close(self.observe(self.physical, self.state), self.observe(self.physical, other))
        self.mdp.jumps = 3
        self.land()
        self.mdp._advance_task_state(self.physical, self.state)
        self.assertTrue(self.state['jump_continue'].all())
        self.assertTrue(self.state['jump_next'].any())

    def test_prior_resets_do_not_relabel_recovery_or_replay(self):
        prior = self.state.clone()
        prior.update(self.mdp.stop_fields(prior))
        prior['maneuver_landed'][1] = True
        online = self.mdp.prepare_prior_reset(prior, self.state)
        self.assertEqual(online['jump_continue'].flatten().tolist(), [True, False])
        self.assertFalse(prior['jump_continue'].any())
        self.assertFalse(online['jump_next'][1].any())
        torch.testing.assert_close(online['jump_next'][0], self.state['jump_next'][0])

    def test_evaluation_requires_every_jump_and_final_recovery(self):
        total = torch.tensor([150., 300.])
        self.assertFalse(self.mdp.episode_success('task', total, self.state).any())
        self.state['jump_continue'].zero_()
        self.state['jump_index'][:] = 1
        self.assertEqual(self.mdp.episode_success('task', total, self.state).tolist(), [False, True])

    def test_scripted_commands_stop_after_last_entry(self):
        self.mdp.sequence = ((1., 0., 0.), (0., 0., math.pi), (.5, 0., 0.))
        self.mdp.jumps = None
        self.mdp._commands = torch.tensor(self.mdp.sequence)
        result = self.mdp._lookahead(self.state['command_rng'], torch.tensor([[1], [2]]))
        self.assertEqual(result['jump_continue'].flatten().tolist(), [True, False])
        torch.testing.assert_close(result['jump_next'], torch.tensor([[.5, 0., 0.], [0., 0., 0.]]))
