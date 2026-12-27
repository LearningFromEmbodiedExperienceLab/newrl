"""Task-state correctness for trajectory-optimized maneuvers."""
import math
import unittest

import torch
from tensordict import TensorDict

from newrl.tasks.maneuver.mdp import ManeuverGoal, ManeuverMDP, ManeuverObservation, ManeuverReward, _advance


def physical(angles, loaded, height=0.8):
    angles = torch.as_tensor(angles, dtype=torch.float32)
    pose = torch.zeros(len(angles), 1, 7)
    pose[..., 2] = height
    pose[:, 0, 4] = (angles / 2).sin()
    pose[:, 0, 6] = (angles / 2).cos()
    return TensorDict({'robot': {'body_pose_w': pose},
                       'feet_ground': {'loaded': torch.as_tensor(loaded).reshape(-1, 1)}}, [len(angles)])


class ManeuverTest(unittest.TestCase):
    def test_g1_winding_is_signed(self):
        from newrl.tasks.maneuver.configs import G1FrontFlip, G1JumpTurn90, G1JumpTurn270, G1RightFlip

        for factory, angle, axis in ((G1JumpTurn90, math.pi / 2, 2), (G1JumpTurn270, 3 * math.pi / 2, 2),
                                     (G1FrontFlip, 2 * math.pi, 1), (G1RightFlip, 2 * math.pi, 0)):
            with self.subTest(task=factory.__name__):
                goal = factory().mdp.goal
                mdp = ManeuverMDP(goal=goal)
                state = mdp.initial_state(2, 1, torch.device('cpu'))
                state['maneuver_origin'][:, 2] = 0.8
                state['maneuver_previous_quat'][:, 3] = 1.
                state['maneuver_grounded'][:] = True
                for i in range(1, 9 + goal.stable_steps):
                    rotation = min(i, 8) * angle / 8
                    data = physical([0., 0.], [i > 8, i > 8], height=0.9 if i <= 8 else 0.8)
                    data['robot', 'body_pose_w'][:, 0, 3 + axis] = torch.tensor([rotation / 2, -rotation / 2]).sin()
                    data['robot', 'body_pose_w'][:, 0, 6] = math.cos(rotation / 2)
                    state.update(_advance(data, state, 'robot', 0, 'feet_ground', goal))
                state['episode_step'][:] = goal.horizon - 1
                reward, _ = ManeuverReward(goal, _index=0)(data, state)
                torch.testing.assert_close(reward[:, 0], torch.tensor([10., 0.]))

    def test_flip_recovery_requires_the_starting_heading(self):
        from newrl.tasks.maneuver.configs import G1FrontFlip, G1RightFlip

        for factory in (G1FrontFlip, G1RightFlip):
            goal = factory().mdp.goal
            state = ManeuverMDP(goal=goal).initial_state(3, 1, torch.device('cpu'))
            state['maneuver_landed'][:] = state['maneuver_grounded'][:] = True
            data = physical([0., 0., 0.], [True] * 3)
            yaw = torch.tensor([.3, -.3, .4])
            data['robot', 'body_pose_w'][:, 0, 5] = (yaw / 2).sin()
            data['robot', 'body_pose_w'][:, 0, 6] = (yaw / 2).cos()
            state.update(_advance(data, state, 'robot', 0, 'feet_ground', goal))
            self.assertEqual(state['maneuver_stable_steps'][:, 0].tolist(), [1, 1, 0])

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_flips_end_on_body_contact_but_not_on_feet_or_inversion(self):
        from newrl.core.env import StatefulEnvironment
        from newrl.tasks.maneuver.configs import G1FrontFlip

        cfg = G1FrontFlip()
        cfg.num_envs = 3
        cfg.graph_capture = cfg.compile_mdp = False
        env = StatefulEnvironment(cfg)
        env.reset()
        sim, memory = env.snapshot()
        # World 1 is upside down in the air. World 2 lies on its back.
        for world, height, half_angle in ((1, 1.5, math.pi / 2), (2, .12, -math.pi / 4)):
            sim['joint_q'][world, 2] = height
            sim['joint_q'][world, 3:7] = torch.tensor([0., math.sin(half_angle), 0., math.cos(half_angle)])
        env.reset_to(sim, memory)
        ended = torch.zeros(3, dtype=torch.bool, device=env.device)
        for _ in range(4):
            out = env.step_(TensorDict({'action': torch.zeros(3, env.action_dim, device=env.device)}, [3]))['next']
            ended |= out['done'][:, 0]
        self.assertEqual(ended.tolist(), [False, False, True])

    def test_backflip_requires_backward_rotation(self):
        from newrl.tasks.maneuver.configs import AS2Backflip

        goal = AS2Backflip().mdp.goal
        mdp = ManeuverMDP(goal=goal)
        state = mdp.initial_state(2, 1, torch.device('cpu'))
        state['maneuver_origin'][:, 2] = 0.8
        state['maneuver_previous_quat'][:, 3] = 1.
        state['maneuver_grounded'][:] = True
        for i in range(1, 9 + goal.stable_steps):
            angle = min(i, 8) * 2 * math.pi / 8
            data = physical([-angle, angle], [i > 8, i > 8], height=0.9 if i <= 8 else 0.8)
            state.update(_advance(data, state, 'robot', 0, 'feet_ground', goal))
        state['episode_step'][:] = goal.horizon - 1
        reward, _ = ManeuverReward(goal, _index=0)(data, state)
        torch.testing.assert_close(reward[:, 0], torch.tensor([10., 0.]))

    def test_flip_rotation_and_terminal_success(self):
        goal = ManeuverGoal(rotation=2*math.pi, rotation_axis=(0., 1., 0.),
                            horizon=11, min_air_steps=2, stable_steps=2)
        mdp = ManeuverMDP(goal=goal, root_xy_noise=0., root_yaw_noise=0.)
        state = mdp.initial_state(2, 1, torch.device('cpu'))
        state['maneuver_origin'][:, 2] = 0.8
        state['maneuver_previous_quat'][:, 3] = 1.
        state['maneuver_grounded'][:] = True
        for i in range(1, 11):
            angle = min(i, 8)*2*math.pi/8
            data = physical([angle, 0.], [i > 8, True], height=0.9 if i <= 8 else 0.8)
            state.update(_advance(data, state, 'robot', 0, 'feet_ground', goal))
        self.assertAlmostEqual(float(state['maneuver_rotation'][0]), 2*math.pi, places=5)
        self.assertEqual(int(state['maneuver_max_air'][0]), 8)
        self.assertTrue(bool(state['maneuver_landed'][0]))
        self.assertEqual(int(state['maneuver_stable_steps'][0]), 2)
        state['episode_step'][:] = 10
        reward, active = ManeuverReward(goal, _index=0)(physical([0.,0.], [True, True]), state)
        self.assertTrue(active.all())
        torch.testing.assert_close(reward[:, 0], torch.tensor([10., 0.]))
        self.assertIn('maneuver_rotation', mdp.replay_fields)
        self.assertEqual(ManeuverObservation(goal, _index=0)(physical([0.,0.], [True,True]), state).shape, (2,31))

    def test_initial_fall_is_not_a_takeoff(self):
        goal = ManeuverGoal(min_air_steps=2)
        mdp = ManeuverMDP(goal=goal)
        state = mdp.initial_state(1, 1, torch.device('cpu'))
        state['maneuver_previous_quat'][:, 3] = 1.
        for _ in range(4):
            state.update(_advance(physical([0.], [False]), state, 'robot', 0, 'feet_ground', goal))
        state.update(_advance(physical([0.], [True]), state, 'robot', 0, 'feet_ground', goal))
        self.assertFalse(bool(state['maneuver_takeoff'][0]))
        self.assertFalse(bool(state['maneuver_landed'][0]))
        for _ in range(2):
            state.update(_advance(physical([0.], [False]), state, 'robot', 0, 'feet_ground', goal))
        state.update(_advance(physical([0.], [True]), state, 'robot', 0, 'feet_ground', goal))
        self.assertTrue(bool(state['maneuver_landed'][0]))

    def test_reset_preserves_unselected_world(self):
        mdp = ManeuverMDP()
        mdp._body_index = 0
        state = mdp.initial_state(2, 1, torch.device('cpu'))
        state['maneuver_rotation'][:] = 3.
        state['maneuver_height'][:] = 1.
        before = state.clone()
        reset = mdp.finalize_reset(physical([0.,0.], [True,True]), state, torch.tensor([1]))
        self.assertEqual(float(reset['maneuver_rotation'][0]), 3.)
        self.assertEqual(float(reset['maneuver_rotation'][1]), 0.)
        torch.testing.assert_close(state, before)


class DecomposedTest(unittest.TestCase):
    def preset(self, name):
        from newrl.tasks.maneuver.configs import cs

        mdp = cs.get('task', name).mdp
        # Synthetic physics has no scene-bound joint fields for regularization.
        mdp.rewards = {key: group for key, group in mdp.rewards.items() if key != 'regularization'}
        mdp._body_index = 0
        state = mdp.initial_state(2, 1, torch.device('cpu'))
        state['maneuver_origin'][:, 2] = 0.8
        state['maneuver_previous_quat'][:, 3] = 1.
        return mdp, state

    def test_terminal_partial_credit(self):
        mdp, state = self.preset('AS2ForwardJumpSparse')
        state['episode_step'][:] = mdp.goal.horizon - 2
        state['maneuver_grounded'][:] = True
        state['maneuver_air_steps'][0] = 5
        state['maneuver_height'][:] = .1
        data = physical([0., 0.], [False, True])
        state, out = mdp.step(data, state, torch.zeros(2, 1), observe=False)
        self.assertTrue(all(not value.any() for value in out['reward'].values()))
        # First world lands in place, 30 cm short. Second world never jumped.
        _, out = mdp.step(physical([0., 0.], [True, True]), state, torch.zeros(2, 1), observe=False)
        self.assertTrue(out['terminated'].all())
        self.assertEqual({k: v[:, 0].tolist() for k, v in out['reward'].items()}, {
            'task': [0., 0.], 'sparse_flight': [1., 0.], 'sparse_height': [1., 0.],
            'sparse_rotation': [2., 0.], 'sparse_touchdown': [0., 0.], 'sparse_recovery': [0., 0.]})

    def test_shaping_terminal_and_restored_suffix(self):
        mdp, state = self.preset('AS2ManeuverShaped')
        state['episode_step'][:] = mdp.goal.horizon - 18
        rows = []
        for i in range(18):
            data = physical([0., 0.], [i == 0 or i >= 7, True], .8 if i == 0 or i >= 7 else .9)
            state, out = mdp.step(data, state, torch.zeros(2, 1), observe=False)
            rows.append(out['reward'])
            if i == 3:
                saved = state.clone()
            if i == 4:
                restored, step = mdp.step(data, saved, torch.zeros(2, 1), observe=False)
                torch.testing.assert_close(step, out)
                torch.testing.assert_close(restored, state)
        self.assertEqual(rows[-1]['task'][:, 0].tolist(), [mdp.rewards['task'].step_bounds[1], 0.])
        self.assertEqual(rows[3]['shaped_rotation'][0].item(), 0.)
        self.assertGreater(rows[6]['shaped_rotation'][0].item(), 0.)
        for key in mdp.rewards:
            if key != 'task':
                total = sum(.99**i * row[key] for i, row in enumerate(rows))
                torch.testing.assert_close(total, torch.zeros_like(total))
        suffix = sum(.99**i * row['shaped_height'] for i, row in enumerate(rows[4:]))
        torch.testing.assert_close(suffix[:, 0], torch.tensor([-1., 0.]))
        reset = mdp.finalize_reset(data, saved, torch.tensor([1]))
        self.assertGreater(reset['maneuver_rise'][0].item(), .09)
        self.assertEqual(reset['maneuver_support_z'][1].item(), 0.)
        self.assertIn('maneuver_rise', mdp.replay_fields)

    def test_task_registration(self):
        from newrl.tasks.maneuver.configs import cs

        for task in ('AS2Maneuver', 'AS2ForwardJump', 'AS2Backflip', 'G1Maneuver', 'G1JumpTurn',
                     'G1JumpTurn90', 'G1JumpTurn270', 'G1FrontFlip', 'G1RightFlip', 'G1JumpForward', 'G1JumpForwardRange'):
            for suffix in ('', 'Sparse', 'Shaped'):
                cfg = cs.get('task', task + suffix)
                self.assertEqual(cfg.name, task + suffix)
                settle = task.startswith('G1JumpForward')
                self.assertEqual(len(cfg.mdp.rewards), (7 if suffix else 2) + settle)
                self.assertEqual(cfg.mdp.track_rise, suffix == 'Shaped')


@unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
class ManeuverEnvironmentTest(unittest.TestCase):
    def test_masked_reset_graph(self):
        from newrl.core.env import StatefulEnvironment
        from newrl.tasks.maneuver.configs import AS2Maneuver

        cfg = AS2Maneuver()
        cfg.num_envs = 2
        env = StatefulEnvironment(cfg)
        env.reset()
        self.assertTrue(env.use_reset_graph)
        mask = torch.tensor([True, False], device=env.device)
        out = env.reset_masked(mask)
        self.assertEqual(out['observation', 'command'].shape, (2, 31))
        env.step_(TensorDict({'action': torch.zeros(2, env.action_dim, device=env.device)}, [2]))

    def test_checkpoint_continuation_and_partial_restore(self):
        from newrl.core.env import StatefulEnvironment
        from newrl.tasks.maneuver.configs import AS2Maneuver

        cfg = AS2Maneuver()
        cfg.num_envs = 3
        cfg.graph_capture = False
        cfg.compile_mdp = False
        env = StatefulEnvironment(cfg)
        env.reset()
        action = TensorDict({'action': torch.zeros(3, env.action_dim, device=env.device)}, [3])
        for _ in range(3):
            env.step_(action.clone())
        sim, memory = env.snapshot()
        first = env.step_(action.clone())['next']
        env.restore(sim, memory)
        second = env.step_(action.clone())['next']
        torch.testing.assert_close(first['observation'], second['observation'], atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(first['reward'], second['reward'], atol=2e-3, rtol=2e-3)
        _, before = env.snapshot()
        ids = torch.tensor([1], device=env.device)
        env.reset_to(sim[ids], memory[ids], env_ids=ids)
        _, after = env.snapshot()
        torch.testing.assert_close(after[ids], memory[ids])
        torch.testing.assert_close(after[torch.tensor([0, 2], device=env.device)],
                                   before[torch.tensor([0, 2], device=env.device)])


if __name__ == '__main__':
    unittest.main()
