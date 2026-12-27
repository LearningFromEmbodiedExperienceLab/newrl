"""Rotation hindsight must match scoring the same physics under the new goal."""
import math
import unittest
from unittest.mock import patch

import torch
from tensordict import TensorDict

from newrl.algos.common.normalization import EmpiricalNormalization
from newrl.algos.common.replay import ReplayBuffer
from newrl.algos.sac import SAC, SACConfig
from newrl.tasks.locomotion.mdp import LocomotionMDP
from newrl.tasks.maneuver.configs import MANEUVER_TASKS
from newrl.tasks.maneuver.mdp import ManeuverObservation
from tests.test_maneuver_mdp import physical


class HindsightTests(unittest.TestCase):
    def test_selected_reset(self):
        mdp = MANEUVER_TASKS['G1JumpTurn']().mdp
        state = mdp.initial_state(3, 1, torch.device('cpu'))
        before = state.clone()
        ids = torch.tensor([0, 2])
        with patch.object(LocomotionMDP, 'prepare_reset', side_effect=lambda s, i: (s.clone(), {})):
            a, _ = mdp.prepare_reset(state, ids)
            b, _ = mdp.prepare_reset(before, ids)
        reset = mdp.finalize_reset(physical([0.] * 3, [True] * 3), a, ids)
        torch.testing.assert_close(state, before)
        torch.testing.assert_close(reset[1], before[1])
        torch.testing.assert_close(reset['maneuver_target_rotation'], b['maneuver_target_rotation'])
        targets = reset['maneuver_target_rotation'][ids]
        self.assertTrue(((targets >= math.pi/2) & (targets < math.pi)).all())
        self.assertNotEqual(*targets.flatten().tolist())

    def rollout(self, mdp, goals):
        # Synthetic physics has no scene-bound height or tilt sensors. Keep the horizon.
        mdp.terminations = {"horizon": mdp.terminations["horizon"]}
        mdp.rewards = {key: group for key, group in mdp.rewards.items() if key != 'regularization'}
        n = len(goals)
        state = mdp.initial_state(n, 1, torch.device('cpu'))
        state['maneuver_target_rotation'][:, 0] = torch.tensor(goals)
        state['maneuver_previous_quat'][:, 3] = 1.
        state['maneuver_origin'][:, 2] = .8
        state['maneuver_height'][:] = .1
        state['maneuver_takeoff'][:] = True
        state['maneuver_grounded'][:] = True
        state['maneuver_rotation'][:] = 2.
        length = mdp.goal.stable_steps + 1
        state['episode_step'][:] = mdp.goal.horizon - length
        read = ManeuverObservation(mdp.goal, track_rise=mdp.track_rise)
        data = physical([0.] * n, [True] * n)
        rows = []
        for step in range(length):
            current = read(data, state)
            # Second robot drifts after touchdown. Third loses support.
            data = physical([0.] * n, [True, True, step == 0])
            yaw = .6 if step else 0.
            data['robot', 'body_pose_w'][1, 0, 5:] = torch.tensor([math.sin(yaw/2), math.cos(yaw/2)])
            after, out = mdp.step(data, state, torch.zeros(n, 1), observe=False)
            out = out.select('done', 'terminated', 'reward')
            out['observation'] = TensorDict({'command': read(data, after)}, [n])
            rows.append(TensorDict({'mdp_state': state.select('episode_step'),
                                    'observation': {'command': current}, 'next': out,
                                    'hindsight': after.select('maneuver_touchdown_rotation')}, [n]))
            state = after
        return torch.stack(rows, 1)

    def test_equivalent_rewards_and_mixed_sampling(self):
        for suffix in ('', 'Sparse', 'Shaped', 'FullSparse', 'FullShaped'):
            mdp = MANEUVER_TASKS['G1JumpTurn' + suffix]().mdp
            her = mdp.make_hindsight()
            original = self.rollout(mdp, [math.pi]*3)
            expected = self.rollout(mdp, [2.]*3)
            batch = original.clone()
            batch['valid'] = torch.ones(*batch.shape, 1, dtype=torch.bool)
            yes = torch.ones(3, 1, dtype=torch.bool)
            stats = her.relabel(batch, batch['hindsight'][:, -1], batch['next', 'observation'][:, -1], yes, yes)
            torch.testing.assert_close(batch['observation'], expected['observation'])
            torch.testing.assert_close(batch['next'], expected['next'])
            self.assertEqual(batch['next', 'reward', 'task'][:, -1, 0].tolist(), [mdp.rewards['task'].step_bounds[1], 0., 0.])
            self.assertAlmostEqual(stats['her/success'].item(), 1/3)
            cfg = SACConfig(her_ratio=1., prior_data_ratio=.5, batch_size=6, actor_hidden=(8,), critic_hidden=(8,))
            width = batch['observation', 'command'].size(-1)
            learner = SAC(cfg, width, width, 1, tuple(mdp.rewards), 3)
            learner.experience.hindsight = her
            learner.experience.replay = ReplayBuffer(batch.shape[1], 3, 'cpu')
            learner.experience.prior = ReplayBuffer(batch.shape[1], 3, 'cpu')
            for replay, data in [(learner.experience.replay, original), (learner.experience.prior, original.exclude('hindsight'))]:
                replay.build(data[:, 0])
                for row in data.unbind(1):
                    replay.add(row)
            learner.experience.prior.compute_return(.99, lambda r: r['task'])
            for window in (1, 3):
                batches, online = learner.experience.sample(cfg.batch_size, window, 2)
                self.assertEqual(online, 3)
                for mixed in batches:
                    self.assertNotIn('hindsight', mixed.keys())
                    self.assertTrue((mixed['observation', 'command'][:3, :, 5] == 2.).all())
                    self.assertTrue((mixed['observation', 'command'][3:, :, 5] == math.pi).all())
            torch.testing.assert_close(learner.experience.replay.storage, original.transpose(0, 1))

    def test_touchdown_scoring_and_recovery(self):
        cfg = MANEUVER_TASKS['G1JumpTurnFullSparse']()
        self.assertEqual(cfg.mdp.goal.horizon, 193)
        self.assertEqual(cfg.mdp.goal.stable_steps * cfg.sim_dt * cfg.substeps, 2.)
        # Robot two reaches its requested heading only by pivoting after landing.
        data = self.rollout(cfg.mdp, [2., 2.6, 2.])
        rewards = data['next', 'reward']
        self.assertEqual(rewards['sparse_rotation'][:, 0, 0].tolist(), [2., 0., 2.])
        self.assertFalse(rewards['sparse_rotation'][:, 1:].any())
        self.assertEqual(rewards['sparse_recovery'][:, -1, 0].tolist(), [2., 0., 0.])
        self.assertFalse(rewards['task'][:, :-1].any())
        self.assertEqual(rewards['task'][:, -1, 0].tolist(), [cfg.mdp.rewards['task'].step_bounds[1], 0., 0.])
        self.assertEqual(data['next', 'observation', 'command'][1, -1, -1].item(), 2.)

    def test_full_range_projection_and_reset_origins(self):
        mdp = MANEUVER_TASKS['G1JumpTurnFullSparse']().mdp
        self.assertEqual(mdp.rotation_range, (0., 2*math.pi))
        batch = self.rollout(mdp, [math.pi]*3)
        batch['valid'] = torch.ones(*batch.shape, 1, dtype=torch.bool)
        memory = batch['hindsight'][:, -1].clone()
        memory['maneuver_touchdown_rotation'][:, 0] = torch.tensor([-.1, 2*math.pi+.1, 0.])
        memory['prior_reset'] = torch.tensor([[True], [False], [False]])
        complete = torch.tensor([[True], [True], [False]])
        stats = mdp.make_hindsight().relabel(batch, memory, batch['next', 'observation'][:, -1],
                                              complete, torch.ones_like(complete))
        torch.testing.assert_close(batch['observation', 'command'][:, 0, 5], torch.tensor([0., 2*math.pi, math.pi]))
        self.assertAlmostEqual(stats['her/prior_0_selected'].item(), 1/3)
        self.assertAlmostEqual(stats['her/fresh_270_selected'].item(), 1/3)
        self.assertEqual(stats['her/success'].item(), 0.)

    def test_projection_filter_and_invalid_padding(self):
        mdp = MANEUVER_TASKS['G1JumpTurnSparse']().mdp
        batch = self.rollout(mdp, [math.pi]*3)
        batch['valid'] = torch.ones(*batch.shape, 1, dtype=torch.bool)
        batch['valid'][:, -1] = False
        memory = batch['hindsight'][:, -1].clone()
        memory['maneuver_touchdown_rotation'][:, 0] = torch.tensor([1.5, .2, float('nan')])
        yes = torch.ones(3, 1, dtype=torch.bool)
        mdp.make_hindsight().relabel(batch, memory, batch['next', 'observation'][:, -1], yes, yes)
        torch.testing.assert_close(batch['observation', 'command'][:, 0, 5], torch.tensor([math.pi/2, math.pi, math.pi]))
        self.assertTrue((batch['next', 'observation', 'command'][:, -1, 5] == math.pi).all())

    def test_ring_and_discontinuities(self):
        replay = ReplayBuffer(5, 1, 'cpu')
        for step in [0, 1, 2, 0, 1, 2, 0]:
            row = TensorDict({'mdp_state': {'episode_step': torch.tensor([[step]])},
                              'next': {'done': torch.tensor([[step == 2]])}}, [1])
            if replay.storage is None:
                replay.build(row)
            replay.add(row)
        rows = torch.tensor([3, 4, 1])
        end, complete = replay.episode_end(rows, torch.zeros_like(rows), 3)
        self.assertEqual(end[:2].tolist(), [0, 0])
        self.assertEqual(complete.flatten().tolist(), [True, True, False])
        for key, value in [('done', True), ('episode_step', 0)]:
            field = replay.storage['next' if key == 'done' else 'mdp_state', key]
            field[4] = value
            self.assertFalse(replay.episode_end(rows, torch.zeros_like(rows), 3)[1][0].item())
            field[4] = 1 if key == 'episode_step' else False

    def test_low_variance(self):
        norm = EmpiricalNormalization(3)
        norm.update(torch.tensor([[0., 1., -2.], [0., 1.00001, 2.]]))
        x = torch.tensor([[1., 0., 4.]])
        y = norm.normalize(x)
        self.assertLessEqual(float(y.abs().max()), 10.001)
        self.assertEqual(y[0, 2].item(), 2.)
        torch.testing.assert_close(norm.denormalize(y), x)
