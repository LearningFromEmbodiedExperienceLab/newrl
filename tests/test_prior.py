"""Load-time reward changes require only archived tensors."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from newrl.algos.common.prior import load_prior
from newrl.algos.common.replay import ARCHIVE_VERSION, ReplayBuffer
from newrl.core.mdp.base import MDP
from newrl.core.mdp.groups import RewardGroup
from newrl.mdp.rewards import ActionRate, JointAcc2, JointEnergy1, Survival


class PriorTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "prior.pt"
        self.data = {
            "action": torch.tensor([[[2.], [5.], [1.]]]),
            "mdp_state": {"episode_step": torch.tensor([[[0], [1], [0]]])},
            "next": {
                "terminated": torch.tensor([[[False], [True], [False]]]),
                "done": torch.tensor([[[False], [True], [False]]]),
                "reward": {"old": torch.zeros(1, 3, 1)},
            },
        }

    def load(self, **terms):
        torch.save({"version": ARCHIVE_VERSION, "transitions": self.data}, self.path)
        mdp = MDP(rewards={"current": RewardGroup(terms)})
        return load_prior(self.path, SimpleNamespace(mdp=mdp, device="cpu"))

    def test_new_columns_and_returns(self):
        prior = self.load(alive=Survival(2.), rate=ActionRate(1.))
        reward = prior.storage["next", "reward"]
        self.assertEqual(list(reward.keys()), ["current"])
        torch.testing.assert_close(reward["current"][:, 0], torch.tensor([[2., -4.], [2., -9.], [2., -1.]]))
        prior.compute_return(.5, lambda r: r["current"].sum(-1, keepdim=True))
        self.assertEqual(prior.storage["return_to_go"].flatten().tolist(), [-5.5, -7., 1.])
        self.assertEqual(prior.storage["return_complete"].flatten().tolist(), [True, True, False])
        self.assertIn("old", ReplayBuffer.from_rollout(self.path).storage["next", "reward"])

    def test_acceleration_uses_previous_successor_and_masks_reset(self):
        self.data["next"]["physical_state"] = {"robot": {"joint_vel": torch.tensor([[[2.], [5.], [1.]]])}}
        term = JointAcc2(weight=1., _indices=torch.tensor([0]), _control_dt=0.5)
        prior = self.load(acc=term)
        self.assertEqual(prior.storage["next", "reward", "current"].flatten().tolist(), [0., -36., 0.])
        self.assertNotIn("physical_state", prior.storage["next"])

    def test_missing_torque(self):
        with self.assertRaisesRegex(ValueError, "robot/joint_torque.*rollout.py"):
            self.load(power=JointEnergy1(weight=1.))

    def test_mid_episode_requires_history(self):
        self.data["mdp_state"]["episode_step"][0, 0] = 3
        with self.assertRaisesRegex(ValueError, "action_history.*rollout.py"):
            self.load(rate=ActionRate(1.))
