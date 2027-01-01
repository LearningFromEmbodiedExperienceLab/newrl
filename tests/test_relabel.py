import unittest
from typing import override

import torch
from tensordict import TensorDict

from newrl.algos.common.relabel import join_segments, replay_segment
from newrl.algos.common.replay import ReplayBuffer
from newrl.core.env import StatefulEnvironment
from newrl.tasks.maneuver.configs import G1JumpChain


class RelabelTests(unittest.TestCase):
    """Replaying a rollout under its own task reproduces what the environment produced."""

    @override
    def setUp(self):
        cfg = G1JumpChain()
        cfg.num_envs = 2
        self.env = env = StatefulEnvironment(cfg)
        observation = env.reset()['observation']
        action = torch.zeros(2, env.action_dim, device=env.device)
        rows, checkpoints = [], []
        for _ in range(8):
            sim, state = env.snapshot()
            checkpoints.append((sim.cpu(), state.select(*env.mdp.replay_fields).cpu()))
            decision = TensorDict({'action': action, 'observation': observation,
                                   'mdp_state': state.select('episode_step')}, [2], device=env.device)
            row = env.step_(decision)
            observation = row['next', 'observation']
            row['next', 'physical_state'] = env.scene.read(env.state, env.observables)
            rows.append(row.clone().cpu())
        self.source = ReplayBuffer(8, 2, 'cpu')
        self.source.storage, self.source.filled = torch.stack(rows), 8
        self.source.checkpoint_rows = checkpoints

    def test_own_task_round_trip(self):
        env, terminations = self.env, self.env.mdp.terminations
        segment = replay_segment(env, self.source, lambda physical, state: state)
        for key in (('observation', 'command'), ('next', 'observation', 'command')):
            torch.testing.assert_close(segment.data[key], self.source.storage[key])
        torch.testing.assert_close(segment.reward['task'], self.source.storage['next', 'reward', 'task'])
        for (_, replayed), (_, recorded) in zip(segment.checkpoints, self.source.checkpoint_rows, strict=True):
            for name in ('jump_step', 'maneuver_origin', 'command_rng', 'action_history'):
                torch.testing.assert_close(replayed[name], recorded[name])
        self.assertIs(env.mdp.terminations, terminations)
        self.assertIn('proprio', env.mdp.observations)

    def test_segments_join_in_every_world(self):
        start = lambda physical, state: state
        joined = join_segments([replay_segment(self.env, self.source, start, length) for length in (8, 3)])
        self.assertEqual((joined.filled, joined.num_envs, len(joined.checkpoint_rows)), (11, 2, 11))
        torch.testing.assert_close(joined.storage['action'][8:], self.source.storage['action'][:3])

    def test_checkpoints_taken_after_their_step_are_rejected(self):
        checkpoints = self.source.checkpoint_rows
        self.source.checkpoint_rows = checkpoints[1:] + checkpoints[-1:]
        with self.assertRaisesRegex(ValueError, 'before its step'):
            replay_segment(self.env, self.source, lambda physical, state: state)
