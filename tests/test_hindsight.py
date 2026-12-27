"""Rotation hindsight must match scoring the same physics under the new goal."""
import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from tensordict import TensorDict

from newrl.algos.common.normalization import EmpiricalNormalization
from newrl.algos.common.replay import ReplayBuffer
from newrl.algos.sac import SAC, SACConfig
from newrl.core.mdp import RewardGroup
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

    def rollout(self, mdp, goals, distances=None, path=None):
        """``goals`` are turns, ``distances`` jump commands. ``path`` gives each robot's X after step one."""
        # Synthetic physics has no scene-bound height or tilt sensors. Keep the horizon.
        mdp.terminations = {"horizon": mdp.terminations["horizon"]}
        mdp.rewards = {key: group for key, group in mdp.rewards.items() if key != 'regularization'}
        if 'settle' in mdp.rewards:
            # Bind by hand: the synthetic robot has one body and one joint.
            mdp.rewards['settle'] = RewardGroup({name: replace(term, _joint_ids=torch.tensor([0]), _default=torch.zeros(1))
                                                 for name, term in mdp.rewards['settle'].terms})
        n = len(goals)
        state = mdp.initial_state(n, 1, torch.device('cpu'))
        turning = 'maneuver_target_rotation' in state.keys()
        if turning:
            state['maneuver_target_rotation'][:, 0] = torch.tensor(goals)
        if distances is not None:
            state['maneuver_target_displacement'][:, 0] = torch.tensor(distances)
        state['maneuver_previous_quat'][:, 3] = 1.
        state['maneuver_origin'][:, 2] = .8
        state['maneuver_height'][:] = .1
        state['maneuver_takeoff'][:] = True
        state['maneuver_grounded'][:] = True
        # A turn under way, or a jump that keeps facing ahead.
        state['maneuver_rotation'][:] = 2. if turning else 0.
        length = mdp.goal.stable_steps + 1
        state['episode_step'][:] = mdp.goal.horizon - length
        read = ManeuverObservation(mdp.goal, track_rise=mdp.track_rise)
        data = physical([0.] * n, [True] * n)
        rows = []
        for step in range(length):
            current = read(data, state)
            # Second robot drifts after touchdown. Third loses support.
            data = physical([0.] * n, [True, True, step == 0])
            yaw = .6 if step and turning else 0.
            data['robot', 'body_pose_w'][1, 0, 5:] = torch.tensor([math.sin(yaw/2), math.cos(yaw/2)])
            data['robot', 'joint_pos'] = torch.full((n, 1), .2)
            if path is not None:
                data['robot', 'body_pose_w'][:, 0, 0] = torch.tensor(path[step > 0])
            after, out = mdp.step(data, state, torch.zeros(n, 1), observe=False)
            out = out.select('done', 'terminated', 'reward')
            out['observation'] = TensorDict({'command': read(data, after)}, [n])
            rows.append(TensorDict({'mdp_state': state.select('episode_step'),
                                    'observation': {'command': current}, 'next': out,
                                    'hindsight': after.select(*(['maneuver_touchdown_rotation'] if turning else []))},
                                    [n]))
            state = after
        return torch.stack(rows, 1)

    def test_equivalent_rewards_and_mixed_sampling(self):
        for suffix in ('', 'Sparse', 'Shaped', 'Full', 'FullSparse', 'FullShaped'):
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

    def test_distance_relabeling_matches_scoring_under_the_new_command(self):
        for suffix in ('', 'Sparse', 'Shaped'):
            mdp = MANEUVER_TASKS['G1JumpForwardRange' + suffix]().mdp
            her = mdp.make_hindsight()
            # Touchdowns at .7, .7 and .2 m. Robot two then slides .3 m, robot three is below the range.
            path = ([.7, .7, .2], [.7, 1., .2])
            original = self.rollout(mdp, [0.]*3, [1., 1., 1.], path)
            expected = self.rollout(mdp, [0.]*3, [.7, .7, 1.], path)
            batch = original.clone()
            batch['valid'] = torch.ones(*batch.shape, 1, dtype=torch.bool)
            yes = torch.ones(3, 1, dtype=torch.bool)
            end = batch['next', 'observation'][:, -1]
            stats = her.relabel(batch, TensorDict({}, [3]), end, yes, yes)
            torch.testing.assert_close(batch['observation'], expected['observation'])
            torch.testing.assert_close(batch['next'], expected['next'])
            self.assertEqual(batch['next', 'reward', 'task'][:, -1, 0].tolist(), [mdp.rewards['task'].step_bounds[1], 0., 0.])
            self.assertAlmostEqual(stats['her/relabeled'].item(), 2/3)

    def test_jump_commands_a_turn_and_a_displacement(self):
        mdp = MANEUVER_TASKS['G1Jump']().mdp
        state = mdp.initial_state(64, 1, torch.device('cpu'))
        with patch.object(LocomotionMDP, 'prepare_reset', side_effect=lambda s, i: (s.clone(), {})):
            sampled, _ = mdp.prepare_reset(state, torch.arange(64))
        reset = mdp.finalize_reset(physical([0.] * 64, [True] * 64), sampled, torch.arange(64))
        turn, displacement = reset['maneuver_target_rotation'], reset['maneuver_target_displacement']
        self.assertTrue(((turn >= 0) & (turn < 2 * math.pi)).all())
        self.assertTrue(((displacement[:, 0] >= 0) & (displacement[:, 0] < 1.2)).all())
        self.assertFalse(displacement[:, 1].any())
        self.assertLess(abs(torch.corrcoef(torch.cat((turn, displacement[:, :1]), 1).T)[0, 1].item()), .4)
        command = ManeuverObservation(mdp.goal)(physical([0.] * 64, [True] * 64), reset)
        torch.testing.assert_close(command[:, :2], displacement)
        torch.testing.assert_close(command[:, 5:6], turn)
        with self.assertRaises(ValueError):
            mdp.make_hindsight()

    def test_jump_success_needs_both_the_spot_and_the_turn(self):
        # Robot one lands as commanded, robot two turns after landing, robot three loses support.
        for distances, turns, solved in (([.7, .7, .7], [2.] * 3, True), ([1., .7, .7], [2.] * 3, False),
                                         ([.7, .7, .7], [3.] * 3, False)):
            mdp = MANEUVER_TASKS['G1Jump']().mdp
            task = self.rollout(mdp, turns, distances, ([.7] * 3, [.7] * 3))['next', 'reward', 'task']
            bound = mdp.rewards['task'].step_bounds[1]
            self.assertEqual(task[:, -1, 0].tolist(), [bound if solved else 0., 0., 0.])

    def test_distance_command_is_sampled_and_observed(self):
        mdp = MANEUVER_TASKS['G1JumpForwardRange']().mdp
        state = mdp.initial_state(64, 1, torch.device('cpu'))
        with patch.object(LocomotionMDP, 'prepare_reset', side_effect=lambda s, i: (s.clone(), {})):
            sampled, _ = mdp.prepare_reset(state, torch.arange(64))
        reset = mdp.finalize_reset(physical([0.] * 64, [True] * 64), sampled, torch.arange(64))
        distance = reset['maneuver_target_displacement'][:, :1]
        self.assertFalse(reset['maneuver_target_displacement'][:, 1].any())
        self.assertTrue(((distance >= .5) & (distance < 1.2)).all())
        self.assertGreater(distance.std().item(), .1)
        command = ManeuverObservation(mdp.goal)(physical([0.] * 64, [True] * 64), reset)
        torch.testing.assert_close(command[:, :2], torch.cat((distance, torch.zeros_like(distance)), -1))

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

    def test_settle_pays_after_touchdown_at_the_command(self):
        mdp = MANEUVER_TASKS['G1JumpTurnFull']().mdp
        # Robot two stands 2.6 rad short of its command, robot three turns after landing.
        rewards = self.rollout(mdp, [2., 4.6, 2.])['next', 'reward', 'settle']
        names = [name for name, _ in mdp.rewards['settle'].terms]
        self.assertEqual(names, ['facing', 'upright', 'stay', 'arms'])
        arms = .25 * math.exp(-.2**2 / .5**2)
        torch.testing.assert_close(rewards[0, 1], torch.tensor([.25, .25, .25, arms]))
        self.assertLess(rewards[1, 1].sum().item(), .1)
        self.assertTrue((rewards >= 0).all())

    def test_settle_ignores_a_hop_short_of_the_goal(self):
        mdp = MANEUVER_TASKS['G1JumpForward']().mdp
        state = mdp.initial_state(2, 1, torch.device('cpu'))
        state['maneuver_previous_quat'][:, 3] = 1.
        state['maneuver_origin'][:, 2] = .8
        state['maneuver_takeoff'][:] = state['maneuver_grounded'][:] = True
        data = physical([0.] * 2, [True] * 2)
        data['robot', 'body_pose_w'][0, 0, 0] = 1.
        terms = dict(mdp.rewards['settle'].terms)
        for name in ('facing', 'upright', 'stay'):
            paid = terms[name](data, state)
            torch.testing.assert_close(paid[0], torch.tensor([.25]))
            self.assertLess(paid[1].item(), .03)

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
