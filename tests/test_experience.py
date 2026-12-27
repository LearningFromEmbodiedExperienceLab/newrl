import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tensordict import TensorDict

from newrl.algos.common.experience import OffPolicyExperience
from newrl.algos.common.normalization import EmpiricalNormalization
from newrl.algos.common.replay import CompactField, ReplayBuffer
from newrl.algos.common.reward_units import RewardUnits


class ExperienceTests(unittest.TestCase):
    def experience(self, **options):
        units = RewardUnits(("task",), None, .9, normalize_reward=False, normalize_policy_value=False, device="cpu")
        return OffPolicyExperience(
            2, 2, window=3, buffer_steps=4, policy_norm=EmpiricalNormalization(3), critic_norm=EmpiricalNormalization(3),
            policy_obs_keys=("obs",), critic_obs_keys=("obs",), device="cpu", units=units, **options,
        )

    def build(self, experience, *, prior=None, compact=()):
        env = SimpleNamespace(mdp=SimpleNamespace(replay_fields=("episode_step", "goal")))
        with (patch("newrl.algos.common.experience.compact_observations", return_value=compact),
              patch("newrl.algos.common.experience.load_prior", return_value=prior)):
            experience._build(env)

    def prior(self, checkpoint_rows):
        prior = ReplayBuffer(3, 2, "cpu")
        for step in range(3):
            row = TensorDict({
                "observation": {"obs": torch.zeros(2, 3)}, "action": torch.zeros(2, 2),
                "mdp_state": {"episode_step": torch.full((2, 1), step)},
                "next": {"observation": {"obs": torch.zeros(2, 3)}, "reward": {"task": torch.ones(2, 1)},
                         "terminated": torch.zeros(2, 1, dtype=torch.bool), "done": torch.zeros(2, 1, dtype=torch.bool)},
            }, [2])
            if prior.storage is None:
                prior.build(row)
            prior.add(row)
        prior.checkpoint_rows = checkpoint_rows
        return prior

    def test_replay_stores_slow_observations_compactly(self):
        fields = (CompactField("camera", 4, 2),)
        experience = self.experience()
        self.build(experience, compact=fields)
        self.assertEqual(tuple(experience.replay.compact), fields)

    def test_prior_resets_need_complete_checkpoints(self):
        for rows, message in (([], "checkpointed archive"), ([(0, {"episode_step": 0})], "goal")):
            with self.assertRaisesRegex(ValueError, message):
                self.build(self.experience(prior_data="prior.pt", prior_reset_probability=.5), prior=self.prior(rows))
        # Without prior resets the archive is only sampled, so checkpoints are optional.
        experience = self.experience(prior_data="prior.pt", prior_data_ratio=.5)
        self.assertEqual(experience.prior_ratio, 0.)
        self.build(experience, prior=self.prior([]))
        self.assertEqual(experience.prior_ratio, .5)
        self.assertIn("return_to_go", experience.prior.storage.keys())


if __name__ == "__main__":
    unittest.main()
