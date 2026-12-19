"""Short-context command conversion and replay boundary checks."""
import math
import unittest

import torch
from tensordict import TensorDict

from newrl.algos.common.replay import ReplayBuffer
from newrl.tasks.locomotion.configs import AS2LocoFlat, AS2LocoParkourDiverse
from newrl.tasks.locomotion.hindsight import RootMotion, TrajectoryHindsight, TwistHindsight, relative_pose
from newrl.utils.math import quat_from_yaw


class MotionTests(unittest.TestCase):
    def test_pose_and_yaw_wrap(self):
        origin = torch.tensor([[0., 1., math.pi/2], [1., 2., math.pi-.1]])
        target = torch.tensor([[0., 2., math.pi], [1., 2., -math.pi+.1]])
        torch.testing.assert_close(relative_pose(origin, target),
                                   torch.tensor([[1., 0., math.pi/2], [0., 0., .2]]))
        pose = torch.cat((torch.zeros(2, 3), quat_from_yaw(origin[:, 2])), -1)
        physical = TensorDict({'robot': {'body_pose_w': pose[:, None],
                              'body_twist_w': torch.tensor([[[0., 2., 0., 0., 0., .4]]]).expand(2, 1, 6)}}, [2])
        measured = RootMotion('robot', 0)(physical, None)
        torch.testing.assert_close(measured[0, 3:], torch.tensor([2., 0., .4]))

    def test_rolling_path_and_bootstrap(self):
        mdp = AS2LocoFlat().mdp
        mdp.hindsight, mdp.hindsight_steps = 'trajectory', 2
        her = mdp.make_hindsight()
        self.assertEqual(her.context_steps(2), 4)
        future = torch.zeros(1, 4, 6)
        future[0, :, 0] = torch.tensor([1., 3., 6., 10.])
        now, after, score = her.targets(torch.zeros(1, 1, 6), future, 2)
        torch.testing.assert_close(now[0, :, ::3], torch.tensor([[1., 3.], [2., 5.]]))
        torch.testing.assert_close(after[0, :, ::3], torch.tensor([[2., 5.], [3., 7.]]))
        torch.testing.assert_close(now[:, 1], after[:, 0])
        torch.testing.assert_close(score.sum(-1), torch.full((1, 2), 3.2))
        self.assertLess(her.score(torch.ones(3), torch.zeros(3)).sum().item(), .01)

    def test_parkour_to_twist(self):
        mdp = AS2LocoParkourDiverse().mdp
        mdp.hindsight, mdp.hindsight_steps = 'twist', 3
        her = mdp.make_hindsight()
        self.assertEqual(her.context_steps(2), 3)
        future = torch.zeros(3, 3, 6)
        future[:, :, 3] = torch.tensor([0., 1., 2.])
        future[:, :, 5] = .5
        obs = TensorDict({'motion': future[:, :2], 'command': torch.ones(3, 2, 7)}, [3, 2])
        reward = {'tracking': torch.zeros(3, 2, 1), 'gait': torch.randn(3, 2, 2)}
        batch = TensorDict({'observation': obs, 'valid': torch.ones(3, 2, 1, dtype=torch.bool),
                            'next': {'observation': obs.clone(), 'reward': reward}}, [3, 2])
        before = batch.clone()
        her.relabel(batch, None, {'motion': future}, torch.tensor([[True], [False], [True]]),
                    torch.tensor([[True], [True], [False]]))
        for state in (batch, batch['next']):
            torch.testing.assert_close(state['observation', 'command'][0],
                                       torch.tensor([[0., 0., 0., 1., 1., 0., .5]]).expand(2, -1))
        torch.testing.assert_close(batch['next', 'reward', 'tracking'][0, :, 0],
                                   torch.tensor([2*math.exp(-4)-.5+1.2, 3.2]))
        torch.testing.assert_close(batch[1:], before[1:])
        torch.testing.assert_close(batch['next', 'reward', 'gait'], before['next', 'reward', 'gait'])
        with self.assertRaises(ValueError):
            TrajectoryHindsight(0)

    def test_instantaneous_and_longer_backup(self):
        her = TwistHindsight(1, separate=False)
        self.assertEqual(her.context_steps(3), 3)
        future = torch.randn(2, 3, 6)
        goal, after, _ = her.targets(None, future, 3)
        torch.testing.assert_close(goal, future[:, :1, 3:].expand(-1, 3, -1))
        torch.testing.assert_close(after, goal)

    def test_future_ring(self):
        buffer = ReplayBuffer(5, 2, 'cpu')
        for i in range(7):
            row = TensorDict({'mdp_state': {'episode_step': torch.tensor([[i], [i]])},
                              'next': {'done': torch.tensor([[False], [i == 4]])}}, [2])
            if buffer.storage is None:
                buffer.build(row)
            buffer.add(row)
        indices, complete = buffer.future(torch.tensor([3, 3, 2, 0]), torch.tensor([0, 1, 1, 0]), 3)
        self.assertEqual(indices[0].tolist(), [3, 4, 0])
        self.assertEqual(complete.flatten().tolist(), [True, False, True, False])
        buffer.storage['mdp_state', 'episode_step'][4, 0] = 20
        self.assertFalse(buffer.future(torch.tensor([3]), torch.tensor([0]), 3)[1].item())
