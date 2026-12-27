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

    def test_partial_advantages_use_true_successor(self):
        from newrl.algos.common.prior import prior_advantages

        self.data["observation"] = {"obs": torch.zeros(1, 3, 1)}
        self.data["next"]["observation"] = {"obs": torch.tensor([[[1.], [4.], [8.]]])}
        self.data["next"]["done"].zero_()
        self.data["next"]["terminated"].zero_()
        prior = self.load(alive=Survival(1.))
        prior.compute_return(.5, lambda r: r["current"])
        batch = prior.storage[:, 0]
        batch["policy_noise"] = torch.zeros_like(batch["action"])

        class Critic:
            def __call__(self, obs, action):
                return torch.cat([obs + action, obs*0], -1).unsqueeze(1)

            def values(self, prediction, support):
                return prediction

        norm = SimpleNamespace(normalize=lambda x: x)
        cfg = SimpleNamespace(gamma=.5, policy_obs_keys=("obs",), critic_obs_keys=("obs",),
                              target_q_aggregation="min")
        agent = SimpleNamespace(cfg=cfg, experience=SimpleNamespace(prior=prior, replay=prior), actor_target=lambda x: (x*0, x*0),
                                critic=Critic(), critic_target=Critic(), policy_norm=norm, critic_norm=norm,
                                _support=lambda: None,
                                units=SimpleNamespace(groups=("current",), divisor=lambda: 2.))
        metrics = prior_advantages(agent, batch, batch["action"]+1, lambda values: values.mean(-2))
        self.assertNotIn("prior/online_advantage", metrics)
        self.assertEqual(metrics["prior/action_advantage"], 1.)
        # The first segment ends on the reset discontinuity, the second at the archive boundary.
        expected = torch.tensor([3-.75-.25*4, 6-.5-.5*4, 2-.5-.5*8])
        torch.testing.assert_close(metrics["prior/bootstrapped_advantage"], expected.mean())
        batch["return_complete"][1] = True
        metrics = prior_advantages(agent, batch, batch["action"]+1, lambda values: values.mean(-2))
        self.assertEqual(metrics["prior/online_advantage"], 5.5)
