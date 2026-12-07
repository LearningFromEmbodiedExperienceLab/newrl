import unittest
from dataclasses import replace
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from newrl.algos.genpo import GenPOConfig
from newrl.algos.ppo_symaug import PPOSymAugConfig
from newrl.mdp.base import ObservationGroup
from newrl.mdp.observations import velocity_command
from newrl.utils.symmetry import SymmetryTransform, mirrored


class SymmetryTests(unittest.TestCase):
    def test_mirrored_fills_reverse_partners(self):
        source = {
            "fl_hx": ("fr_hx", -1),
            "fl_hy": ("fr_hy", 1),
            "arm_sh0": ("arm_sh0", -1),
            "base_link": "base_link",
            "fl_foot": "fr_foot",
        }
        filled = mirrored(source)
        self.assertEqual(
            filled,
            {
                "fl_hx": ("fr_hx", -1),
                "fr_hx": ("fl_hx", -1),
                "fl_hy": ("fr_hy", 1),
                "fr_hy": ("fl_hy", 1),
                "arm_sh0": ("arm_sh0", -1),
                "base_link": ("base_link", 1),
                "fl_foot": ("fr_foot", 1),
                "fr_foot": ("fl_foot", 1),
            },
        )
        self.assertNotIn("fr_hx", source)

    def test_mirrored_rejects_conflicts(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            mirrored({"a": ("b", 1), "b": ("a", -1)})

    def test_name_pairs_expand_in_observation_order(self):
        feet = SymmetryTransform.from_names(
            ("robot/RF_FOOT", "robot/LF_FOOT"),
            {"LF_FOOT": ("RF_FOOT", 1), "RF_FOOT": ("LF_FOOT", 1)},
            (1, -1, 1),
        )
        command = velocity_command.symmetry_transform(None)
        mirror = SymmetryTransform.cat([command, feet])
        observation = torch.arange(1.0, 10.0)
        expected = torch.tensor([1, -2, -3, 7, -8, 9, 4, -5, 6]).float()
        torch.testing.assert_close(mirror(observation), expected)
        torch.testing.assert_close(mirror(expected), observation)

    def test_rejects_incomplete_mirror_specs(self):
        with self.assertRaisesRegex(ValueError, "twice"):
            SymmetryTransform((1, 0), (1, -1))
        with self.assertRaisesRegex(ValueError, "was not selected"):
            SymmetryTransform.from_names(("left",), {"left": ("right", 1)})
        group = ObservationGroup({"custom": SimpleNamespace(shape=torch.Size((1,)))})
        with self.assertRaisesRegex(ValueError, "custom.*does not declare a mirror"):
            group.symmetry_transform(None)

    def test_mirrored_actor_update_and_checkpoint(self):
        obs_keys = ("command",)
        group = ObservationGroup({"velocity": velocity_command})
        env = SimpleNamespace(
            mdp=SimpleNamespace(observations={"command": group}),
            scene=SimpleNamespace(
                action_symmetry_transform=lambda: SymmetryTransform((1, 0), (-1, -1))
            ),
            action_dim=2,
            device=torch.device("cpu"),
            observation_symmetry_transform=lambda groups: group.symmetry_transform(None),
        )
        for config_type in (PPOSymAugConfig, GenPOConfig):
            with self.subTest(algo=config_type.algo_id):
                cfg = config_type(
                    policy_obs_keys=obs_keys,
                    critic_obs_keys=obs_keys,
                    actor_hidden=(8,),
                    critic_hidden=(8,),
                    num_epochs=1,
                    num_minibatches=1,
                    symmetry_coef=1.0,
                )
                policy = cfg.build(env)
                generator = torch.Generator().manual_seed(4)
                shape = (2, 4)
                features = torch.randn(*shape, 3, generator=generator)
                batch = TensorDict(
                    {
                        "observation": {"command": features},
                        ("next", "reward"): {"tracking": features[..., :1]},
                        ("next", "done"): torch.zeros(*shape, 1, dtype=torch.bool),
                        ("next", "terminated"): torch.zeros(*shape, 1, dtype=torch.bool),
                    },
                    batch_size=shape,
                )
                policy.act(batch)
                batch["next", "observation"] = batch["observation"].clone()
                from newrl.algos.common.batch import record_values
                record_values(batch, lambda obs: policy.critic(policy.critic_norm.normalize(obs["command"])))
                batch = batch.exclude("observation", ("next", "observation"))
                norm_count = policy.policy_norm.count.clone()
                metrics = policy._train_batch(batch)
                self.assertGreater(metrics["actor/symmetry_loss"], 0.0)
                self.assertLess(abs(metrics["actor/approx_kl"]), 1e-6)
                torch.testing.assert_close(policy.policy_norm.count, norm_count)
                restored = cfg.build(env)
                restored.load_training_state_dict(policy.training_state_dict())
                torch.testing.assert_close(restored.state_dict(), policy.state_dict())


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class PPOSymAugCaptureTests(unittest.TestCase):
    def test_capture_matches_eager_and_resets_after_restore(self):
        env = _symmetry_env(torch.device("cuda"))
        cfg = PPOSymAugConfig(
            policy_obs_keys=("command",), critic_obs_keys=("command",),
            actor_hidden=(16, 16), critic_hidden=(16, 16),
            capture_update=True, symmetry_coef=1.0,
        )
        captured = cfg.build(env)
        eager = replace(cfg, capture_update=False).build(env)
        eager.load_state_dict(captured.state_dict())
        batch = _symaug_update_batch(captured)
        for _ in range(6):
            torch.testing.assert_close(
                captured._update(batch), eager._update(batch), atol=1e-5, rtol=1e-5,
            )
            for expected, actual in zip(eager.parameters(), captured.parameters(), strict=True):
                torch.testing.assert_close(expected, actual, atol=2e-5, rtol=2e-5)
        self.assertIsNotNone(captured._update.graph)
        captured.load_training_state_dict(captured.training_state_dict())
        self.assertIsNone(captured._update.graph)
        self.assertEqual(captured._update.warmup, 3)
        for _ in range(4):
            captured._update(batch)
        self.assertIsNotNone(captured._update.graph)


def _symmetry_env(device=torch.device("cpu")):
    group = ObservationGroup({"velocity": velocity_command})
    return SimpleNamespace(
        mdp=SimpleNamespace(observations={"command": group}),
        scene=SimpleNamespace(
            action_symmetry_transform=lambda: SymmetryTransform((1, 0), (-1, -1))
        ),
        action_dim=2,
        device=device,
        observation_symmetry_transform=lambda groups: group.symmetry_transform(None),
    )


def _symaug_update_batch(policy, n=8):
    device = policy.device
    policy_dim = policy.policy_norm.sum.numel()
    critic_dim = policy.critic_norm.sum.numel()
    action_dim = policy.actor.mean.out_features
    return TensorDict(
        {
            "policy_observation": torch.randn(n, policy_dim, device=device),
            "critic_observation": torch.randn(n, critic_dim, device=device),
            "mirrored_policy_observation": torch.randn(n, policy_dim, device=device),
            "action": torch.randn(n, action_dim, device=device),
            "action_log_prob": torch.zeros(n, 1, device=device),
            "adv": torch.randn(n, 1, device=device),
            "raw_advantage": torch.randn(n, 1, device=device),
            "ret": torch.randn(n, 1, device=device),
        },
        batch_size=[n],
        device=device,
    )
