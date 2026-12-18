"""Logging masks, aggregation boundaries and checkpoint episode origins."""
import unittest
from unittest.mock import Mock, patch

import torch
from tensordict import TensorDict

from newrl.algos.rollout import EpisodeStats
from newrl.core.mdp import MDP, RewardGroup
from newrl.mdp.episode_ends import Timeout


class EpisodeStatsTests(unittest.TestCase):
    def setUp(self):
        self.stats = EpisodeStats(split_origins=True)
        self.mdp = MDP(
            rewards={"goal": RewardGroup({
                "dense": lambda p, s: torch.ones_like(p["value"]),
                "bonus": lambda p, s: (p["value"] * 10, p["active"]),
            })},
            metrics={"success": lambda p, s: (p["value"], p["active"])},
            terminations={"limit": Timeout(3)},
        )
        self.state = self.mdp.initial_state(2, 1, torch.device("cpu"))

    def step(self, values, active):
        physical = TensorDict({"value": torch.tensor(values).float()[:, None],
                               "active": torch.tensor(active)[:, None]}, [2])
        self.state, out = self.mdp.step(physical, self.state, torch.zeros(2, 1))
        self.stats.record(TensorDict({"next": out}, [2]))
        return out

    def test_sparse_zeros_partial_reset_and_origin(self):
        self.step([0, 0], [False, False])
        empty = self.stats.finish(self.mdp.rewards)
        self.assertNotIn("train/reward_active/goal/bonus", empty)
        self.assertNotIn("train/metric_active/success", empty)
        self.assertNotIn("train/reward_episode/goal/dense", empty)
        self.assertEqual(empty["train/reward_active/goal/dense"], 1.)
        self.step([0, 0], [False, False])
        self.stats.reset(torch.tensor([1]))
        self.stats.mark_prior(torch.tensor([False, True]))
        self.step([0, 1], [True, True])
        result = self.stats.finish(self.mdp.rewards)
        self.assertEqual(result["train/metric_active/success"], .5)
        self.assertEqual(result["train/metric_episode/success"], .5)
        self.assertEqual(result["train/reward_active/goal/bonus"], 5.)
        self.assertEqual(result["train/reward_episode/goal/bonus"], 5.)
        self.assertEqual(result["train/reward_episode/goal/dense"], 2.)
        self.assertEqual(result["train/return"], 7.)
        self.assertEqual(result["train/episode_prior/length"], 1.)
        self.assertEqual(result["train/episode_prior/return"], 11.)
        self.assertEqual(result["train/episode_prior/success"], 1.)
        self.assertEqual(result["train/episode_native/length"], 3.)
        self.assertEqual(result["train/episode_native/success"], 0.)
        self.assertFalse(self.stats.prior.any())

    def test_mask_only_affects_active_mean(self):
        self.state["episode_step"].fill_(2)
        out = self.step([1, 0], [False, True])
        self.assertEqual(out["reward", "goal"].tolist(), [[1., 10.], [1., 0.]])
        self.assertEqual(out["reward_active", "goal"].tolist(), [[True, False], [True, True]])
        result = self.stats.finish(self.mdp.rewards)
        self.assertEqual(result["train/reward_active/goal/bonus"], 0.)
        self.assertEqual(result["train/return"], 6.)
        self.assertEqual(result["train/reward_mean"], 6.)

    def test_global_mean_weights_individual_opportunities(self):
        other = EpisodeStats(split_origins=True)
        self.step([1, 0], [True, False])
        self.stats, other = other, self.stats
        self.step([0, 0], [True, True])
        remote = torch.cat([x.reshape(-1).double() for x in other.totals.values()])
        with patch("newrl.algos.rollout.reduce_sum", side_effect=lambda x: x + remote), \
             patch("newrl.algos.rollout.world_size", return_value=2):
            result = self.stats.finish(self.mdp.rewards)
        self.assertAlmostEqual(result["train/metric_active/success"], 1 / 3)
        self.assertEqual(result["train/reward_active/goal/dense"], 1.)

    def test_single_evaluation_and_invalid_mask(self):
        value = torch.ones(2, 1)
        term = Mock(return_value=(value, value.bool()))
        self.mdp.rewards = {"task": RewardGroup({"term": term})}
        self.step([0, 0], [True, False])
        term.assert_called_once()
        term.return_value = value, value
        with self.assertRaises(TypeError):
            self.mdp.compute_reward(TensorDict({}, [2]), self.state)
        term.return_value = value, value.bool().flatten()
        with self.assertRaises(ValueError):
            self.mdp.compute_reward(TensorDict({}, [2]), self.state)
