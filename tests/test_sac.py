"""SAC critic and environment regression tests."""

import math
import unittest
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import torch
from tensordict import TensorDict

from newrl.algos.common.critics import build_critic
from newrl.algos.sac import SAC, SACConfig
from tests.helpers import assert_capture_matches_eager
from newrl.algos.common.batch import stack_groups
from newrl.algos.common.actor_loss import ActionRegressionLoss, PathwiseLoss, gate_by_agreement
from newrl.algos.common.normalization import RewardNormalization
from newrl.algos.common.support import ValueSupport
from newrl.core.mdp import RewardBounds, RewardGroup
from newrl.mdp.rewards import Survival
from newrl.algos.common.policy_evaluation import n_step_return
from newrl.algos.common.modules import hold_out_net, std_ceiling_penalty
from newrl.algos.common.optimizer import MuonAdamW
from newrl.tasks.locomotion.configs import AS2WLocoFlat
from newrl.core.env import StatefulEnvironment
from newrl.algos.common.replay import ARCHIVE_VERSION, ReplayBuffer, ReplaySymmetry, replay_value_means, sample_replay_batches
from newrl.utils.symmetry import SymmetryTransform


class SACCriticTests(unittest.TestCase):
    def test_reward_normalization_uses_mdp_bound_and_scales_targets(self):
        self.assertFalse(SACConfig().normalize_reward)
        with self.assertRaisesRegex(ValueError, "scalar critic"):
            SACConfig(critic="c51", normalize_reward=True)
        cfg = SACConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,),
                        policy_obs_keys=("obs",), critic_obs_keys=("obs",),
                        batch_size=4, n_steps=1, num_critics=1, gamma=0.5, normalize_reward=True)
        learner = SAC(cfg, 1, 1, 1, ("reward",), 1, return_bounds=((-math.inf, 4.0),))
        learner.return_norm.update(torch.full((2, 16, 1), 4.0), torch.zeros(2, 16, 1, dtype=torch.bool))
        scale = learner.return_norm.scale()[0]
        self.assertGreater(float(scale), 1.0)
        obs = torch.zeros(4, 1, 1)
        batch = TensorDict({
            "observation": {"obs": obs},
            "action": torch.zeros(4, 1, 1),
            "valid": torch.ones(4, 1, 1, dtype=torch.bool),
            "next": {"observation": {"obs": obs},
                     "reward": {"reward": torch.ones(4, 1, 1)},
                     "terminated": torch.zeros(4, 1, 1, dtype=torch.bool),
                     "done": torch.zeros(4, 1, 1, dtype=torch.bool)},
            "target_action_noise": torch.zeros(4, 1, 1),
            "target_smoothing_noise": torch.zeros(4, 1, 1),
        }, batch_size=[4, 1])
        metrics = learner._update_critic_batch(batch)
        torch.testing.assert_close(metrics["reward/scale"], scale)
        # Normalized critic rewards are r / std only, with no extra 1 - gamma factor.
        batch["next", "terminated"] = batch["next", "done"] = torch.ones(4, 1, 1, dtype=torch.bool)
        with torch.no_grad():
            prediction = learner.critic(obs[:, 0], batch["action"][:, 0])[..., 0]
            expected = (prediction - torch.stack((1 / scale, torch.zeros(())))).square().sum((-1, -2)).mean()
        torch.testing.assert_close(learner._update_critic_batch(batch)["critic/loss"], expected)
        # Without normalization the divisor is the effective horizon, 1 / (1 - gamma).
        plain = SAC(replace(cfg, normalize_reward=False), 1, 1, 1, ("reward",), 1)
        torch.testing.assert_close(plain.units.divisor(), torch.tensor([2.]))

    def test_muon_partition_and_checkpoint(self):
        cfg = SACConfig(muon=True, critic="scalar", actor_hidden=(8, 8), critic_hidden=(8, 8))
        learner = SAC(cfg, 3, 3, 2, ("reward",), 1)
        for module, optimizer in ((learner.actor, learner.actor_optimizer),
                                  (learner.critic, learner.critic_optimizer)):
            self.assertIsInstance(optimizer, MuonAdamW)
            muon = {id(p) for group in optimizer.muon.param_groups for p in group["params"]}
            expected = {id(p) for p in module.parameters()
                        if p.ndim == 2 and not getattr(p, "_non_muon", False)}
            self.assertEqual(muon, expected)
            self.assertTrue(muon)
            sum(p.square().sum() for p in module.parameters()).backward()
            optimizer.step()
        restored = SAC(cfg, 3, 3, 2, ("reward",), 1)
        restored.load_training_state_dict(learner.training_state_dict())
        self.assertTrue(restored.actor_optimizer.muon.state)
        self.assertTrue(restored.critic_optimizer.muon.state)
        for expected, actual in zip(learner.parameters(), restored.parameters(), strict=True):
            torch.testing.assert_close(expected, actual)

    def test_swiglu_trunk_matches_the_residual_size_and_trains(self):
        from newrl.algos.common.modules import build_body
        for width in (384, 512):
            sizes = [sum(p.numel() for p in build_body(100, (width, width), kind).parameters())
                     for kind in ("residual", "swiglu")]
            self.assertAlmostEqual(sizes[1] / sizes[0], 1, delta=.01)
        cfg = SACConfig(actor_architecture="swiglu", critic_architecture="swiglu", actor_hidden=(8, 8),
                        critic_hidden=(8, 8), num_atoms=11)
        agent = SAC(cfg, 3, 4, 2, ("a", "b"), 2)
        block = agent.critic.nets[0][0].blocks[0]
        x = torch.randn(7, 8)
        gate, value = block.up(block.norm(x)).chunk(2, -1)
        torch.testing.assert_close(block(x), x + block.down(torch.nn.functional.silu(gate) * value))
        muon_params = {id(p) for group in agent.critic_optimizer.muon.param_groups for p in group["params"]}
        self.assertIn(id(block.up.weight), muon_params)
        self.assertNotIn(id(agent.critic.nets[0][0].input.weight), muon_params)
        obs, action = torch.randn(7, 4), torch.randn(7, 2)
        agent.critic(obs, action).square().mean().backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in agent.critic.parameters()))

    def test_residual_architecture_and_config(self):
        from newrl.algos.common.modules import ResidualMLP
        self.assertEqual((SACConfig().actor_architecture, SACConfig().critic_architecture), ("residual", "residual"))
        for kind, muon, norm in (("scalar", False, "rms"), ("c51", True, "rms"), ("classification", False, "layer"),
                                 ("c51", False, "layer"), ("scalar", True, "layer"), ("classification", True, "rms"),
                                 ("quantile", True, "rms")):
            with self.subTest(critic=kind, muon=muon, norm=norm):
                cfg = SACConfig(critic=kind, muon=muon, actor_architecture="residual",
                                critic_architecture="residual", actor_hidden=(8, 8),
                                critic_hidden=(8, 8), num_atoms=11, residual_norm=norm)
                agent = SAC(cfg, 3, 4, 2, ("a", "b"), 2)
                self.assertIsInstance(agent.actor.body, ResidualMLP)
                norm_type = torch.nn.RMSNorm if norm == "rms" else torch.nn.LayerNorm
                self.assertIsInstance(agent.actor.body.norm, norm_type)
                self.assertIsInstance(agent.critic.nets[0][0].blocks[0].norm, norm_type)
                self.assertEqual(len(agent.actor.body.blocks), 2)
                obs, action = torch.randn(7, 4), torch.randn(7, 2)
                prediction = agent.critic(obs, action)
                # Two reward groups plus the entropy head.
                self.assertEqual(prediction.shape[-2], 3)
                target, _, _ = agent.critic.target(
                    prediction.detach(), torch.randn(7, 3), torch.ones(7, 1) * 0.9, agent._support(),
                )
                loss = agent.critic.loss(prediction, target).mean()
                agent.critic_optimizer.zero_grad()
                loss.backward()
                agent.critic_optimizer.step()
                if muon:
                    muon_params = {id(p) for group in agent.critic_optimizer.muon.param_groups for p in group["params"]}
                    self.assertNotIn(id(agent.critic.nets[0][0].input.weight), muon_params)
                    self.assertIn(id(agent.critic.nets[0][0].blocks[0].layers[0].weight), muon_params)
                    self.assertNotIn(id(agent.critic.nets[0][-1].weight), muon_params)
                other = SAC(cfg, 3, 4, 2, ("a", "b"), 2)
                other.load_training_state_dict(agent.training_state_dict())
                torch.testing.assert_close(agent.critic(obs, action), other.critic(obs, action))
        for architecture in ("residual", "swiglu"):
            with self.assertRaisesRegex(ValueError, "equal"):
                SACConfig(actor_architecture=architecture, actor_hidden=(8, 16))
        with self.assertRaisesRegex(ValueError, "architecture"):
            SACConfig(critic_architecture="unknown")
        with self.assertRaisesRegex(ValueError, "norm"):
            SACConfig(residual_norm="batch")
        with self.assertRaisesRegex(ValueError, "amp"):
            SACConfig(amp="fp16")

    def test_hold_out_restores_flags_and_preserves_input_gradients(self):
        module = torch.nn.Linear(2, 1)
        module.bias.requires_grad_(False)
        value = torch.ones(1, 2, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "sentinel"):
            with hold_out_net(module, module):
                module(value).sum().backward()
                self.assertIsNone(module.weight.grad)
                self.assertIsNotNone(value.grad)
                raise RuntimeError("sentinel")
        self.assertTrue(module.weight.requires_grad)
        self.assertFalse(module.bias.requires_grad)

    def test_n_step_truncation_and_termination(self):
        reward = torch.tensor([[[1.], [2.], [100.]], [[1.], [2.], [100.]]])
        done = torch.tensor([[[False], [True], [False]], [[False], [True], [False]]])
        terminated = torch.tensor([[[False], [False], [False]], [[False], [True], [False]]])
        total, discount, index = n_step_return(
            reward, terminated, done, torch.ones_like(done), gamma=0.5,
        )
        torch.testing.assert_close(total, torch.tensor([[2.], [2.]]))
        torch.testing.assert_close(discount, torch.tensor([[0.25], [0.]]))
        self.assertEqual(index.tolist(), [1, 1])

    def test_symmetry_pairs_whole_windows_before_normalization(self):
        env = Mock(device="cpu")
        swap = SymmetryTransform([1, 0], [-1, -1])
        flip = SymmetryTransform([0], [-1])
        env.scene.action_symmetry_transform.return_value = swap
        env.observation_symmetry_transform.side_effect = [swap, flip]
        symmetry = ReplaySymmetry(env, ("actor", "actor", "private"))
        x = torch.arange(12).float().reshape(2, 3, 2)
        batch = TensorDict({
            "action": x,
            "observation": {"actor": x + 1, "private": x[..., :1]},
            "valid": x[..., :1] > 0,
            "next": {"observation": {"actor": x + 2, "private": x[..., 1:]},
                     "reward": {"tracking": x}, "done": x[..., :1] > 5},
        }, batch_size=[2, 3])
        original = batch.clone()
        paired = symmetry.pair(batch)
        self.assertEqual(paired.batch_size, (4, 3))
        torch.testing.assert_close(batch, original)
        torch.testing.assert_close(paired[::2], original)
        mirrored = paired[1::2]
        torch.testing.assert_close(mirrored["action"], -x.flip(-1))
        for key in ("observation", ("next", "observation")):
            torch.testing.assert_close(mirrored[key]["actor"], -original[key]["actor"].flip(-1))
            torch.testing.assert_close(mirrored[key]["private"], -original[key]["private"])
        for key in ("valid", ("next", "done"), ("next", "reward")):
            torch.testing.assert_close(mirrored[key], original[key])

    def test_prior_loading_returns_and_sampling(self):
        cfg = SACConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,),
                        policy_obs_keys=("obs",), critic_obs_keys=("obs",),
                        gamma=0.5, prior_fraction=0.5, prior_fraction_seed=4,
                        prior_data_ratio=0.5, batch_size=4, n_steps=2)
        worlds, steps = 4, 3
        obs = torch.arange(worlds).float().reshape(worlds, 1, 1).expand(-1, steps, -1)
        done = torch.tensor([False, True, False]).reshape(1, steps, 1).expand(worlds, -1, -1)
        sample = TensorDict({
            "observation": {"obs": obs},
            "mdp_state": {"episode_step": torch.tensor([0, 1, 0]).reshape(1, steps, 1).expand(worlds, -1, -1)},
            "action": torch.zeros(worlds, steps, 1),
            "next": {"observation": {"obs": obs}, "reward": {"reward": torch.ones(worlds, steps, 1)},
                     "terminated": done, "done": done, "truncated": torch.zeros_like(done)},
        }, batch_size=[worlds, steps])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prior.pt"
            torch.save({"version": ARCHIVE_VERSION, "transitions": sample.to_dict()}, path)
            learner = SAC(cfg, 1, 1, 1, ("reward",), 1)
            learner.experience.prior = ReplayBuffer.from_rollout(path)
            learner.experience.prior.subsample_envs(cfg.prior_fraction, cfg.prior_fraction_seed)
            learner.experience.prior.compute_return(cfg.gamma, lambda rewards: rewards["reward"])
            self.assertEqual(learner.experience.prior.storage.batch_size, torch.Size([3, 2]))
            torch.testing.assert_close(learner.experience.prior.storage["return_to_go"][:, 0, 0], torch.tensor([1.5, 1., 1.]))
            self.assertEqual(learner.experience.prior.storage["return_complete"][:, 0, 0].tolist(), [True, True, False])
            learner.experience.replay = ReplayBuffer(3, 1, "cpu")
            for row in range(steps):
                transition = sample[:1, row].select(
                    "observation", "action", ("mdp_state", "episode_step"),
                    ("next", "observation"), ("next", "reward"),
                    ("next", "done"), ("next", "terminated"),
                )
                if learner.experience.replay.storage is None:
                    learner.experience.replay.build(transition)
                learner.experience.replay.add(transition)
            (mixed,), online = sample_replay_batches(learner.experience.replay, learner.experience.prior, 4, 0.5, 2, 1)
            self.assertEqual(online, 2)
            self.assertEqual(mixed.batch_size, torch.Size([4, 2]))
            self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in learner.train_op().values()))

            env = Mock(device="cpu")
            mirror = SymmetryTransform([0], [-1])
            env.scene.action_symmetry_transform.return_value = mirror
            env.observation_symmetry_transform.return_value = mirror
            learner.experience.replay.symmetry = ReplaySymmetry(env, ("obs",))
            (mixed,), online = sample_replay_batches(learner.experience.replay, learner.experience.prior, 4, 0.5, 2, 1)
            self.assertEqual(online, 4)
            self.assertEqual(mixed.batch_size, (8, 2))
            self.assertFalse(mixed["return_to_go"][:online].any())
            self.assertTrue(mixed["return_to_go"][online:, 0].all())
            torch.testing.assert_close(mixed["observation", "obs"][::2], -mixed["observation", "obs"][1::2])
            # Every batch of a phase keeps the online prefix and adjacent reflections.
            batches, online = sample_replay_batches(learner.experience.replay, learner.experience.prior, 4, 0.5, 2, 3)
            self.assertEqual((len(batches), online), (3, 4))
            for mixed in batches:
                self.assertEqual(mixed.batch_size, (8, 2))
                self.assertFalse(mixed["return_to_go"][:online].any())
                self.assertFalse(mixed["return_complete"][:online].any())
                self.assertTrue(mixed["return_to_go"][online:, 0].all())
                torch.testing.assert_close(mixed["observation", "obs"][::2], -mixed["observation", "obs"][1::2])
            self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in learner.train_op().values()))

    def test_window_value_means_by_source(self):
        # Three windows, one prior, then each paired with its reflection.
        value = torch.tensor([[[1., 3.], [3., 5.]], [[9., 9.], [100., 100.]],
                              [[12., 14.], [200., 200.]]]).repeat_interleave(2, 0)
        rows = (value < 100).float()
        metrics = replay_value_means(value, 3, .5, rows)
        self.assertEqual(metrics["critic/value_mean"].item(), 5.)
        self.assertEqual(metrics["critic/prior_value_mean"].item(), 13.)
        self.assertEqual(set(replay_value_means(value, 3, 1., rows)), {"critic/prior_value_mean"})

    def test_critic_value_terminated_uses_first_step_mask(self):
        cfg = SACConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,),
                        policy_obs_keys=("obs",), critic_obs_keys=("obs",),
                        batch_size=4, n_steps=1, num_critics=2, normalize_reward=False)
        learner = SAC(cfg, 1, 1, 1, ("reward",), 1)
        terminated = torch.tensor([False, True, False, True]).reshape(4, 1, 1)
        obs = torch.linspace(0, 3, 4).reshape(4, 1, 1)
        batch = TensorDict({
            "observation": {"obs": obs},
            "action": torch.zeros(4, 1, 1),
            "valid": torch.ones(4, 1, 1, dtype=torch.bool),
            "next": {"observation": {"obs": obs},
                     "reward": {"reward": torch.ones(4, 1, 1)},
                     "terminated": terminated,
                     "done": terminated},
            "target_action_noise": torch.zeros(4, 1, 1),
            "target_smoothing_noise": torch.zeros(4, 1, 1),
        }, batch_size=[4, 1])
        obs0 = learner.critic_norm.normalize(stack_groups(batch["observation"][:, 0], cfg.critic_obs_keys))
        with torch.no_grad():
            # Raw reward units times 1 - gamma; both critics are averaged, as in value_mean.
            values = learner.critic.values(learner.critic(obs0, batch["action"][:, 0]), None)
            # Task heads only; the entropy head is logged separately.
            value = (values[..., :-1] * learner.units.divisor() * (1 - cfg.gamma)).sum(-1)
            entropy_value = values[..., -1]
            expected_terminated = value[terminated[:, 0, 0]].mean()
        metrics = learner._update_critic_batch(batch)
        torch.testing.assert_close(metrics["critic/value_mean"], value.mean())
        self.assertNotIn("critic/prior_value_mean", metrics)
        torch.testing.assert_close(metrics["critic/entropy_value_mean"], entropy_value.mean())
        torch.testing.assert_close(metrics["critic/value_terminated"], expected_terminated)
        self.assertFalse(torch.allclose(metrics["critic/value_terminated"], metrics["critic/value_mean"]))
        learner.experience.prior = ReplayBuffer(1, 1, "cpu")
        with torch.no_grad():
            values = learner.critic.values(learner.critic(obs0, batch["action"][:, 0]), None)
            value = (values[..., :-1] * learner.units.divisor() * (1 - cfg.gamma)).sum(-1)
        metrics = learner._update_critic_batch(batch)
        torch.testing.assert_close(metrics["critic/value_mean"], value[:3].mean())
        torch.testing.assert_close(metrics["critic/prior_value_mean"], value[3:].mean())

    def test_unlogged_critic_update_learns_identically(self):
        for critic in ("scalar", "c51", "classification", "quantile"):
            with self.subTest(critic=critic):
                torch.manual_seed(0)
                cfg = SACConfig(critic=critic, actor_hidden=(8,), critic_hidden=(8,), num_atoms=11,
                                policy_obs_keys=("obs",), critic_obs_keys=("obs",), batch_size=8, n_steps=2)
                logged = SAC(cfg, 3, 3, 2, ("reward",), 1)
                unlogged = SAC(cfg, 3, 3, 2, ("reward",), 1)
                unlogged.load_state_dict(logged.state_dict())
                for _ in range(3):
                    done = torch.rand(8, 2, 1) < 0.3
                    batch = TensorDict({
                        "observation": {"obs": torch.randn(8, 2, 3)}, "action": torch.randn(8, 2, 2),
                        "valid": torch.ones(8, 2, 1, dtype=torch.bool),
                        "next": {"observation": {"obs": torch.randn(8, 2, 3)},
                                 "reward": {"reward": torch.randn(8, 2, 1)}, "terminated": done, "done": done},
                        "target_action_noise": torch.randn(8, 2, 2), "target_smoothing_noise": torch.randn(8, 2, 2),
                    }, batch_size=[8, 2])
                    expected = logged._update_critic_batch(batch)
                    actual = unlogged._update_critic_batch(batch, diagnostics=False)
                    self.assertEqual(set(actual.keys()), {"critic/loss"})
                    torch.testing.assert_close(actual["critic/loss"], expected["critic/loss"])
                torch.testing.assert_close(dict(unlogged.state_dict()), dict(logged.state_dict()))

    def test_log_proportional_entropy_strategy(self):
        for alpha_init, expected_sign in ((1e-3, -1.), (1e-3, 1.)):
            cfg = SACConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,),
                            policy_obs_keys=("obs",), critic_obs_keys=("obs",), batch_size=4,
                            n_steps=1, entropy_strategy="log_proportional", alpha_gain=0.05,
                            alpha_init=alpha_init,
                            # A tiny target sigma puts the entropy above target; a huge one below.
                            target_entropy_sigma=1e-3 if expected_sign < 0 else 10.)
            learner = SAC(cfg, 1, 1, 3, ("reward",), 1)
            self.assertIsNone(learner.alpha_optimizer)
            self.assertNotIn("alpha_optimizer", learner.training_state_dict())
            batch = TensorDict({"observation": {"obs": torch.randn(4, 1)},
                                "policy_noise": torch.randn(4, 3)}, [4])
            with torch.no_grad():
                entropy = learner.actor.distribution(learner.policy_norm.normalize(batch["observation", "obs"])).entropy()
            gap = (entropy.sum(-1).mean() - learner.target_entropy) / 3
            before = learner.log_alpha.detach().clone()
            metrics = learner._update_actor_batch(batch)
            torch.testing.assert_close(metrics["actor/entropy_gap"], gap)
            torch.testing.assert_close(learner.log_alpha.detach(), before - 0.05 * gap)
            self.assertEqual(torch.sign(learner.log_alpha.detach() - before).item(), expected_sign)
            restored = SAC(cfg, 1, 1, 3, ("reward",), 1)
            restored.load_training_state_dict(learner.training_state_dict())
            torch.testing.assert_close(restored.log_alpha, learner.log_alpha)
        with self.assertRaisesRegex(ValueError, "entropy_strategy"):
            SACConfig(entropy_strategy="sgd")
        with self.assertRaises(ValueError):
            SACConfig(alpha_gain=0.)

    def test_policy_q_source(self):
        for source in ("online", "target"):
            with self.subTest(source=source):
                torch.manual_seed(0)
                cfg = SACConfig(critic="c51", num_atoms=11, actor_hidden=(8,), critic_hidden=(8,),
                                policy_obs_keys=("obs",), critic_obs_keys=("obs",), batch_size=4,
                                n_steps=1, policy_q_source=source, normalize_policy_value=False)
                learner = SAC(cfg, 2, 2, 3, ("a", "b"), 1)
                with torch.no_grad():
                    for parameter in learner.critic_target.parameters():
                        parameter.add_(0.5 * torch.randn_like(parameter))
                batch = TensorDict({"observation": {"obs": torch.randn(4, 2)},
                                    "policy_noise": torch.randn(4, 3)}, [4])
                critic = learner.critic if source == "online" else learner.critic_target
                with torch.no_grad():
                    distribution = learner.actor.distribution(learner.policy_norm.normalize(batch["observation", "obs"]))
                    action = distribution.mean + distribution.stddev * batch["policy_noise"]
                    log_prob = distribution.log_prob(action).sum(-1, keepdim=True)
                    values = critic.values(critic(batch["observation", "obs"], action),
                                           learner._support()).mean(-2).sum(-1, keepdim=True)
                    expected = (learner.log_alpha.exp() * log_prob * learner.entropy_scale - values
                                + 0.01 * (distribution.mean / cfg.soft_bound).pow(6).sum(-1, keepdim=True)
                                + std_ceiling_penalty(distribution.stddev, cfg.max_std)).mean()
                target_before = [p.clone() for p in learner.critic_target.parameters()]
                metrics = learner._update_actor_batch(batch)
                torch.testing.assert_close(metrics["actor/loss"], expected)
                self.assertTrue(all(p.grad is None for p in learner.critic.parameters()))
                for before, after in zip(target_before, learner.critic_target.parameters()):
                    torch.testing.assert_close(before, after)
                    self.assertFalse(after.requires_grad)
        with self.assertRaisesRegex(ValueError, "policy_q_source"):
            SACConfig(policy_q_source="ema")

    def test_nstep_diagnostics(self):
        cfg = SACConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,),
                        policy_obs_keys=("obs",), critic_obs_keys=("obs",), batch_size=4, n_steps=3)
        learner = SAC(cfg, 2, 2, 3, ("a", "b"), 1)
        obs = torch.randn(4, 3, 2)
        with torch.no_grad():
            mean, std = learner.actor(learner.policy_norm.normalize(obs))
        # Replayed actions one standard deviation away in every coordinate give z = 1.
        action = mean + std
        valid = torch.tensor([[True, True, True], [True, True, False], [True, False, False], [True, True, True]])
        batch = TensorDict({"observation": {"obs": obs}, "action": action,
                            "valid": valid.unsqueeze(-1)}, [4, 3])
        torch.manual_seed(7)
        metrics = learner._nstep_diagnostics(batch)
        torch.testing.assert_close(metrics["critic/action_mismatch_z"], torch.tensor(1.))
        torch.manual_seed(7)
        later = obs[:, 1:]
        with torch.no_grad():
            distribution = learner.actor.distribution(learner.policy_norm.normalize(later))
            fresh = distribution.sample()
            scale = learner.units.divisor() * (1 - cfg.gamma)

            def value(sample):
                return (learner.critic.values(learner.critic(later, sample), None).mean(-2)[..., :-1] * scale).sum(-1)

            advantage = value(action[:, 1:]) - value(fresh)
        bias = (advantage * torch.tensor([0.99, 0.99 ** 2]) * valid[:, 1:].float()).sum(-1)
        torch.testing.assert_close(metrics["critic/nstep_bias"], bias.mean())
        torch.testing.assert_close(metrics["critic/nstep_bias_abs"], bias.abs().mean())
        # Rows whose window ends after the first transition contribute no bias.
        self.assertEqual(bias[2].item(), 0.)

    def test_entropy_head_targets(self):
        cfg = SACConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,), num_critics=1,
                        policy_obs_keys=("obs",), critic_obs_keys=("obs",), batch_size=4, n_steps=1,
                        normalize_reward=False, gamma=0.5, target_action_noise=0.)
        learner = SAC(cfg, 1, 1, 2, ("a", "b"), 1)
        terminated = torch.tensor([False, True, False, False]).reshape(4, 1, 1)
        batch = TensorDict({
            "observation": {"obs": torch.randn(4, 1, 1)},
            "action": torch.randn(4, 1, 2),
            "valid": torch.ones(4, 1, 1, dtype=torch.bool),
            "next": {"observation": {"obs": torch.randn(4, 1, 1)},
                     "reward": {"a": torch.full((4, 1, 1), 2.), "b": torch.full((4, 1, 1), -4.)},
                     "terminated": terminated, "done": terminated},
            "target_action_noise": torch.randn(4, 1, 2),
            "target_smoothing_noise": torch.zeros(4, 1, 2),
        }, [4, 1])
        with torch.no_grad():
            next_obs = batch["next", "observation", "obs"][:, 0]
            distribution = learner.actor_target.distribution(next_obs)
            action = distribution.mean + distribution.stddev * batch["target_action_noise"][:, 0]
            log_prob = distribution.log_prob(action).sum(-1, keepdim=True)
            successor = learner.critic_target.values(learner.critic_target(next_obs, action), None)[:, 0]
            discount = 0.5 * (~terminated[:, 0]).float()
            bonus = -learner.log_alpha.exp() * log_prob * learner.entropy_scale
            # Task heads see only their rewards (scaled by 1 - gamma); the entropy head only the bonus.
            expected = torch.cat((
                torch.tensor([[1., -2.]]) + discount * successor[:, :2],
                discount * (bonus + successor[:, 2:]),
            ), -1)
            prediction = learner.critic(batch["observation", "obs"][:, 0], batch["action"][:, 0])
            loss = learner.critic.loss(prediction, expected).mean()
        torch.testing.assert_close(learner._update_critic_batch(batch)["critic/loss"], loss)

    def test_replay_window_stops_at_episode_boundary(self):
        replay = ReplayBuffer(3, 1, "cpu")
        for step, done in ((0, False), (1, True), (0, False)):
            row = TensorDict({
                "mdp_state": {"episode_step": torch.tensor([[step]])},
                "next": {"done": torch.tensor([[done]])},
            }, batch_size=[1])
            if replay.storage is None:
                replay.build(row)
            replay.add(row)
        sample = replay.sample_windows(1, 3).batch
        self.assertEqual(sample["valid"].flatten().tolist(), [True, True, False])

    def test_target_aggregation(self):
        for kind in ("scalar", "classification", "c51", "quantile"):
            for aggregation in ("min", "mean"):
                with self.subTest(kind=kind, aggregation=aggregation):
                    cfg = SACConfig(critic=kind, num_atoms=41, critic_hidden=(16,),
                                    actor_hidden=(16,), target_q_aggregation=aggregation)
                    critic = build_critic(cfg, 3, 2, 2)
                    # Per-head supports with different ranges and spacings.
                    support = None if kind in ("scalar", "quantile") else torch.stack(
                        (torch.linspace(-2, 2, 41), torch.linspace(-3, 1, 41)))
                    predictions = critic(torch.randn(7, 3), torch.randn(7, 2))
                    values = critic.values(predictions, support)
                    reduced = values.min(-2).values if aggregation == "min" else values.mean(-2)
                    reward = torch.tensor([[0.2, -0.4]]).expand(7, -1)
                    target, scalar, _ = critic.target(predictions, reward, torch.full((7, 1), 0.5), support)
                    expected = reward + 0.5 * reduced
                    torch.testing.assert_close(scalar, expected)
                    if kind == "quantile":
                        target = target.mean(-1)
                    elif kind != "scalar":
                        target = (target * support).sum(-1)
                    torch.testing.assert_close(target, expected, atol=0.02 if kind == "classification" else 1e-5, rtol=0)
        with self.assertRaisesRegex(ValueError, "aggregation"):
            SACConfig(policy_q_aggregation="max")

    def test_quantile_loss_recovers_the_target_distribution(self):
        cfg = SACConfig(critic="quantile", num_atoms=8, num_critics=1, critic_hidden=(16,), actor_hidden=(16,))
        critic = build_critic(cfg, 3, 2, 1)
        # Values far outside any default support: 25% at -50 and 75% at 300.
        target = torch.tensor([-50., 300., 300., 300.]).repeat(8).reshape(1, 1, 32)
        predictions = torch.zeros(1, 1, 1, 8, requires_grad=True)
        optimizer = torch.optim.Adam([predictions], lr=1.)
        for _ in range(1500):
            optimizer.zero_grad()
            critic.loss(predictions, target).sum().backward()
            optimizer.step()
        expected = torch.tensor([-50.] * 2 + [300.] * 6)
        torch.testing.assert_close(predictions.detach().flatten(), expected, atol=2., rtol=0)
        torch.testing.assert_close(critic.values(predictions.detach(), None).flatten(),
                                   torch.tensor([212.5]), atol=2., rtol=0)

    def test_actor_aggregation(self):
        for aggregation in ("min", "mean"):
            with self.subTest(aggregation=aggregation):
                cfg = SACConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,),
                                policy_obs_keys=("obs",), critic_obs_keys=("obs",), batch_size=4,
                                n_steps=1, policy_q_aggregation=aggregation, normalize_policy_value=False)
                learner = SAC(cfg, 1, 1, 1, ("a", "b"), 1)
                batch = TensorDict({"observation": {"obs": torch.randn(4, 1)},
                                    "policy_noise": torch.zeros(4, 1)}, [4])
                with torch.no_grad():
                    obs = learner.policy_norm.normalize(batch["observation", "obs"])
                    action = learner.actor.distribution(obs).mean
                    values = learner.critic.values(learner.critic(learner.critic_norm.normalize(batch["observation", "obs"]), action), None)
                    reduced = values.min(-2).values if aggregation == "min" else values.mean(-2)
                    distribution = learner.actor.distribution(obs)
                    log_prob = distribution.log_prob(action).sum(-1, keepdim=True)
                    expected = (learner.log_alpha.exp() * log_prob * learner.entropy_scale
                                - reduced.sum(-1, keepdim=True)
                                + 0.01 * (action / cfg.soft_bound).pow(6).sum(-1, keepdim=True)
                                + std_ceiling_penalty(distribution.stddev, cfg.max_std)).mean()
                metrics = learner._update_actor_batch(batch)
                torch.testing.assert_close(metrics["actor/loss"], expected)

    def test_action_gradient_clip_bounds_outlier_states_and_keeps_the_loss(self):
        def update(clip, outlier):
            torch.manual_seed(0)
            learner = SAC(SACConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,), muon=False,
                                    policy_obs_keys=("obs",), critic_obs_keys=("obs",), batch_size=8,
                                    n_steps=1, action_grad_clip=clip), 1, 1, 2, ("a",), 1)
            # Q is linear in the action with a slope set by the observation.
            learner.critic.forward = lambda obs, action, per_critic: (
                (obs * action).sum(-1, keepdim=True)[:, None, :, None].expand(-1, 2, 2, 1))
            obs = torch.ones(8, 1)
            obs[0] = outlier
            loss, *_ = learner._actor_loss(torch.ones(8, 1), obs, torch.randn(8, 2), None, torch.ones(2))
            loss.backward()
            return loss.detach(), learner.actor.head.bias.grad.clone()
        raw_loss, raw = update(0., 100.)
        clipped_loss, clipped = update(3., 100.)
        torch.testing.assert_close(clipped_loss, raw_loss)
        torch.testing.assert_close(clipped, update(0., 3.)[1])
        self.assertGreater(raw.norm(), 5 * clipped.norm())
        torch.testing.assert_close(update(3., 1.)[1], update(0., 1.)[1])
        for bad in (-1., math.inf):
            with self.assertRaisesRegex(ValueError, "action_grad_clip"):
                SACConfig(action_grad_clip=bad)

    def test_critic_agreement_scales_gradients_by_cosine(self):
        # Rows: parallel, orthogonal, opposed, 60 degrees apart, and no gradient at all.
        first = torch.tensor([[1., 0.], [1., 0.], [1., 0.], [2., 0.], [0., 0.]])
        second = torch.tensor([[3., 0.], [0., 2.], [-2., 0.], [.5, .75 ** .5], [0., 0.]])
        expected = (first + second) * torch.tensor([1., 0., 0., .5, 0.]).unsqueeze(-1)
        torch.testing.assert_close(gate_by_agreement(torch.stack((first, second))), expected)

        def update(agreement):
            torch.manual_seed(0)
            learner = SAC(SACConfig(critic="c51", num_atoms=11, actor_hidden=(8,), critic_hidden=(8,), muon=False,
                                    policy_obs_keys=("obs",), critic_obs_keys=("obs",), batch_size=8,
                                    n_steps=1, critic_agreement=agreement), 1, 1, 2, ("a",), 1)
            loss, *_ = learner._actor_loss(torch.randn(8, 1), torch.randn(8, 1), torch.randn(8, 2),
                                           learner._support(), learner.units.actor_scale())
            loss.backward()
            return loss.detach(), learner.actor.head.weight.grad.clone()
        (raw_loss, raw), (gated_loss, gated) = update(False), update(True)
        torch.testing.assert_close(gated_loss, raw_loss)
        self.assertFalse(torch.allclose(gated, raw))
        for invalid in ({"num_critics": 1}, {"policy_q_aggregation": "min"}):
            with self.assertRaisesRegex(ValueError, "critic_agreement"):
                SACConfig(critic_agreement=True, **invalid)

    def test_regression_starts_with_the_pathwise_gradient(self):
        torch.manual_seed(0)
        start, slope = torch.randn(6, 3), torch.randn(6, 3)
        slope[0] = 0
        shared = dict(soft_bound=1., max_std=1., entropy_scale=1., num_critics=2, aggregation="min", grad_clip=0., agreement=False)
        pathwise, regression = PathwiseLoss(**shared), ActionRegressionLoss(**shared, target_step=.1)

        def value(action):
            return (slope * action).sum(-1, keepdim=True).sin()

        def gradient(term, at, feedback):
            sample = at.clone().requires_grad_()
            term(sample, feedback).sum().backward()
            return sample.grad

        def critic_values(action):
            # Two critics and two heads. The minimum is taken per head, before summing them to value().
            total = value(action)
            return torch.stack((torch.cat((total - 1, 5 + 0 * total), -1), torch.cat((total + 9, 1 + 0 * total), -1)), 1)
        feedback = pathwise.query_critic(start, critic_values)
        expected = gradient(lambda action, _: -value(action), start, None)
        for loss in (pathwise, regression):
            torch.testing.assert_close(gradient(loss.critic_term, start, feedback), expected)
        torch.testing.assert_close(pathwise.critic_term(start, feedback), -value(start))
        # Targets lie at the requested RMS distance, and rows without gradient stay put.
        rms = feedback.gradient[1:].square().mean().sqrt()
        target = start + .1 * feedback.gradient / rms
        torch.testing.assert_close(gradient(regression.critic_term, target, feedback), torch.zeros(6, 3), atol=1e-6, rtol=0)
        torch.testing.assert_close((target - start)[1:].square().mean().sqrt(), torch.tensor(.1))
        torch.testing.assert_close(target[0], start[0])
        # Without any gradient the loss vanishes instead of dividing by zero.
        slope.zero_()
        flat = regression.critic_term(start + 1, regression.query_critic(start, critic_values))
        torch.testing.assert_close(flat, torch.zeros(6, 1))

    def test_actor_epochs_reuse_or_refresh_the_critic(self):
        def update(**overrides):
            torch.manual_seed(0)
            cfg = SACConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,), muon=False, batch_size=8,
                            policy_obs_keys=("obs",), critic_obs_keys=("obs",), n_steps=1, **overrides)
            learner = SAC(cfg, 1, 1, 2, ("a",), 1)
            calls, forward = [], learner.critic.forward
            learner.critic.forward = lambda *args, **kwargs: (calls.append(1), forward(*args, **kwargs))[1]
            batch = TensorDict({"observation": {"obs": torch.randn(8, 1)}, "policy_noise": torch.randn(8, 2)}, [8])
            metrics = learner._update_actor_batch(batch)
            return len(calls), metrics, learner.actor.head.bias.detach().clone(), learner.log_alpha.detach().clone()
        one, fresh, fixed = update(), update(actor_epochs=4), update(actor_epochs=4, actor_target_step=.03)
        self.assertEqual((one[0], fresh[0], fixed[0]), (1, 4, 1))
        self.assertNotIn("actor/action_shift", one[1].keys())
        for repeated in (fresh, fixed):
            # The temperature and metrics follow the policy before its first step.
            torch.testing.assert_close(repeated[3], one[3])
            for key in ("actor/entropy", "actor/grad_norm", "action"):
                torch.testing.assert_close(repeated[1][key], one[1][key])
            self.assertGreater(repeated[1]["actor/action_shift"], 0)
            self.assertFalse(torch.allclose(repeated[2], one[2]))
        self.assertFalse(torch.allclose(fresh[2], fixed[2]))
        for invalid, field in (({"actor_epochs": 0}, "actor_epochs"), ({"actor_target_step": .1}, "actor_target_step"),
                               ({"actor_epochs": 2, "actor_target_step": -1.}, "actor_target_step")):
            with self.assertRaisesRegex(ValueError, field):
                SACConfig(**invalid)

    def test_group_targets_and_losses(self):
        for kind in ("scalar", "c51", "classification"):
            with self.subTest(kind=kind):
                cfg = SACConfig(critic=kind, num_atoms=11, critic_hidden=(16,), actor_hidden=(16,))
                critic = build_critic(cfg, 3, 2, 2)
                support = None if kind == "scalar" else torch.linspace(-1, 1, 11).repeat(2, 1)
                obs, action = torch.randn(7, 3), torch.randn(7, 2)
                predictions = critic(obs, action)
                reward = torch.tensor([[0.2, -0.4]]).expand(7, -1)
                target, _, _ = critic.target(predictions, reward, torch.zeros(7, 1), support)
                if kind == "scalar":
                    torch.testing.assert_close(target, reward)
                else:
                    torch.testing.assert_close(target.sum(-1), torch.ones(7, 2))
                    expected = (target * support).sum(-1)
                    torch.testing.assert_close(expected, reward, atol=0.02, rtol=0)
                loss = critic.loss(predictions, target.detach()).mean()
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is not None for p in critic.parameters()))


    def test_actor_weights_groups_by_reward_divisor(self):
        # Two groups with different return scales: the actor sums raw-unit values,
        # Q_g * D_g * (1 - gamma), not the critic-unit values Q_g.
        cfg = SACConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,), num_critics=1,
                        policy_obs_keys=("obs",), critic_obs_keys=("obs",), batch_size=4,
                        n_steps=1, normalize_reward=True, normalize_policy_value=False, gamma=0.5)
        learner = SAC(cfg, 1, 1, 2, ("a", "b"), 1, return_bounds=((0.0, 2.0), (-math.inf, 0.0)))
        reward = torch.cat((torch.full((2, 16, 1), 4.0), torch.full((2, 16, 1), -0.1)), -1)
        learner.return_norm.update(reward * torch.rand_like(reward), torch.zeros(2, 16, 1, dtype=torch.bool))
        divisor = learner.units.divisor()
        self.assertGreater(float(divisor[0] / divisor[1]), 10.0)
        batch = TensorDict({"observation": {"obs": torch.randn(4, 1)},
                            "policy_noise": torch.randn(4, 2)}, [4])
        with torch.no_grad():
            obs = learner.policy_norm.normalize(batch["observation", "obs"])
            distribution = learner.actor.distribution(obs)
            action = distribution.mean + distribution.stddev * batch["policy_noise"]
            log_prob = distribution.log_prob(action).sum(-1, keepdim=True)
            values = learner.critic.values(learner.critic(obs, action), None).mean(-2)
            soft = (values[..., :2] * divisor * 0.5).sum(-1, keepdim=True) + values[..., 2:]
            expected = (learner.log_alpha.exp() * log_prob * learner.entropy_scale - soft
                        + 0.01 * (distribution.mean / cfg.soft_bound).pow(6).sum(-1, keepdim=True)
                        + std_ceiling_penalty(distribution.stddev, cfg.max_std)).mean()
        torch.testing.assert_close(learner._update_actor_batch(batch)["actor/loss"], expected)

    def test_actor_std_starts_at_ceiling_with_live_gradient(self):
        def make(**overrides):
            cfg = SACConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,),
                            policy_obs_keys=("obs",), critic_obs_keys=("obs",), **overrides)
            return SAC(cfg, 3, 3, 2, ("a",), 1)

        obs = torch.randn(5, 3)
        _, std = make(max_std=0.8).actor(obs)
        torch.testing.assert_close(std, torch.full((5, 2), 0.8))
        actor = make(init_std=0.2).actor
        _, std = actor(obs)
        torch.testing.assert_close(std, torch.full((5, 2), 0.2))
        # Far below the floor the std settles at min_std.
        with torch.no_grad():
            actor.head.bias[2:] = -50.0
        _, std = actor(obs)
        torch.testing.assert_close(std, torch.full((5, 2), 1e-3))

        actor = make().actor
        _, std = actor(obs)
        (std.log().sum() + std_ceiling_penalty(std, 1.0).sum()).backward()
        self.assertGreater(float(actor.head.bias.grad[2:].abs().min()), 0.9)
        above = torch.full((1, 2), 1.1)
        torch.testing.assert_close(std_ceiling_penalty(above, 1.0), 2 * math.log(1.1) ** 2 * torch.ones(1, 1))
        torch.testing.assert_close(std_ceiling_penalty(torch.full((1, 2), 0.5), 1.0), torch.zeros(1, 1))
        for overrides in ({"min_std": 0.0}, {"max_std": 1e-3}, {"init_std": 1.5}, {"init_std": 1e-3}):
            with self.subTest(**overrides), self.assertRaises(ValueError):
                make(**overrides)

    def test_reward_normalization_keeps_raw_units_until_two_samples(self):
        norm = RewardNormalization(0.9, 20.0)
        torch.testing.assert_close(norm.scale(), torch.ones(1))
        norm.update(torch.full((1, 1, 1), 3.0), torch.zeros(1, 1, 1, dtype=torch.bool))
        torch.testing.assert_close(norm.scale(), torch.ones(1))
        norm.update(torch.full((1, 1, 1), 3.0), torch.zeros(1, 1, 1, dtype=torch.bool))
        # Two samples: the carried returns are 3 and 3 + 0.9 * 3, so the scale is their std.
        returns = torch.tensor([3.0, 5.7])
        torch.testing.assert_close(norm.scale(), returns.var(correction=0).sqrt().unsqueeze(0))

    def test_policy_value_normalization_makes_alpha_dimensionless(self):
        cfg = SACConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,), num_critics=1,
                        policy_obs_keys=("obs",), critic_obs_keys=("obs",), batch_size=4,
                        n_steps=1, normalize_reward=True, gamma=0.5)
        bounds = ((0.0, 2.0), (-math.inf, 0.0))
        reward = torch.rand(2, 16, 2) * torch.tensor([4.0, -0.1])
        done = torch.zeros(2, 16, 1, dtype=torch.bool)
        batch = TensorDict({"observation": {"obs": torch.randn(4, 1)},
                            "policy_noise": torch.randn(4, 2)}, [4])
        losses = []
        for factor in (1.0, 1000.0):
            torch.manual_seed(0)
            learner = SAC(cfg, 1, 1, 2, ("a", "b"), 1, return_bounds=bounds)
            for step in range(16):
                learner.return_norm.update(factor * reward[:, step:step + 1], done[:, step:step + 1])
                learner.value_norm.update(factor * reward[:, step:step + 1].sum(-1, keepdim=True),
                                          done[:, step:step + 1])
            # Task heads convert with D_g / S, where S is the total discounted-return std.
            total = RewardNormalization(0.5, 2.0)
            total.update(factor * reward.sum(-1, keepdim=True), done)
            expected = learner.units.divisor() / total.scale()
            torch.testing.assert_close(learner.units.actor_scale(), torch.cat((expected, torch.ones(1))))
            metrics = learner._update_actor(batch.clone(), 4)
            torch.testing.assert_close(metrics["actor/value_scale"], total.scale()[0])
            losses.append(metrics["actor/loss"])
        # Scaling every reward by 1000 leaves the actor objective, and alpha's meaning, unchanged.
        torch.testing.assert_close(losses[0], losses[1])

    def test_value_support_anchors_and_adapts(self):
        support = ValueSupport([(0.0, 2.0), (-math.inf, 1.0), (-math.inf, math.inf)], 11, margin=0.1,
                               quantile=0.1, expand_rate=0.5, shrink_rate=0.01, initial_span=1.0)
        torch.testing.assert_close(support.core, torch.tensor([[0., 2.], [0., 1.], [-1., 1.]]))
        torch.testing.assert_close(support.edges()[0], torch.tensor([-0.2, 2.2]))
        atoms = support()
        self.assertEqual(atoms.shape, (3, 11))
        torch.testing.assert_close(atoms[:, 1:] - atoms[:, :-1], (atoms[:, 1:2] - atoms[:, :1]).expand(-1, 10))
        # Targets far below every head; one outlier above is outside the quantile.
        targets = torch.linspace(-5, -4, 21).unsqueeze(-1).repeat(1, 3)
        targets[-1] = 100.0
        support.update(targets, torch.zeros(21, dtype=torch.bool))
        # The 0.1 and 0.9 quantiles of 21 sorted targets are entries 2 and 18.
        low, high = -4.9, -4.1
        torch.testing.assert_close(support.core[0], torch.tensor([0., 2.]))
        torch.testing.assert_close(support.core[1], torch.tensor([0.5 * low, 1.0]))
        # The entropy head's low end widens fast; its high end narrows slowly.
        torch.testing.assert_close(support.core[2], torch.tensor([0.5 * (low - 1), 1 + 0.01 * (high - 1)]))
        # Targets inside the core narrow an adaptive end by the slow rate only.
        before = support.core.clone()
        support.update(torch.zeros(21, 3), torch.zeros(21, dtype=torch.bool))
        torch.testing.assert_close(support.core[1, 0], before[1, 0] + 0.01 * (0.0 - before[1, 0]))
        torch.testing.assert_close(support.core[0], before[0])
        # A constant target cannot collapse the support below its minimum width.
        for _ in range(2000):
            support.update(torch.zeros(21, 3), torch.zeros(21, dtype=torch.bool))
        self.assertGreaterEqual(float((support.core[:, 1] - support.core[:, 0]).min()), 1e-4 - 1e-7)
        restored = ValueSupport([(0.0, 2.0), (-math.inf, 1.0), (-math.inf, math.inf)], 11, margin=0.1,
                                quantile=0.1, expand_rate=0.5, shrink_rate=0.01, initial_span=1.0)
        restored.load_state_dict(support.state_dict())
        torch.testing.assert_close(restored(), support())
        with self.assertRaisesRegex(ValueError, "narrower"):
            ValueSupport([(0.0, 0.0)], 11, margin=0.1, quantile=0.1, expand_rate=0.5,
                         shrink_rate=0.01, initial_span=1.0)

    def test_value_support_always_contains_the_terminal_value(self):
        def make(bounds):
            return ValueSupport(bounds, 11, margin=0.1, quantile=0.01, expand_rate=0.5,
                                shrink_rate=0.01, initial_span=1.0)

        # Adaptive cores start around zero even when initial_span would leave it out.
        torch.testing.assert_close(make([(-5.0, math.inf), (-math.inf, 3.0)]).core,
                                   torch.tensor([[-5.0, 0.0], [0.0, 3.0]]))
        for bounds in ([(0.5, 2.0)], [(-2.0, -0.5)], [(1.0, math.inf)], [(-math.inf, -1.0)]):
            with self.subTest(bounds=bounds), self.assertRaisesRegex(ValueError, "contain zero"):
                make(bounds)
        # Living targets far from zero and no terminations: the ends track them but keep zero.
        support = make([(-math.inf, 4.0), (-math.inf, math.inf), (-math.inf, math.inf)])
        living = torch.tensor([2.5, 1.5, -0.05]).expand(2048, 3).clone()
        living += 0.3 * torch.randn(2048, 3) * torch.tensor([1.0, 1.0, 0.1])
        none = torch.zeros(2048, dtype=torch.bool)
        for _ in range(3000):
            support.update(living, none)
        self.assertTrue(bool((support.core[:, 0] <= 0).all() & (support.core[:, 1] >= 0).all()))
        self.assertLess(float(support.core[1, 1]), 3.0)
        self.assertLess(float(support.core[2, 0]), -0.05)
        # A support restored from before the invariant regains zero on its next update.
        support.core.copy_(torch.tensor([[2.0, 4.0], [0.7, 2.0], [-0.07, -0.04]]))
        support.update(living, none)
        self.assertTrue(bool((support.core[:, 0] <= 0).all() & (support.core[:, 1] >= 0).all()))

    def test_value_support_covers_every_terminal_target(self):
        support = ValueSupport([(-math.inf, 4.0), (-math.inf, math.inf)], 11, margin=0.1, quantile=0.01,
                               expand_rate=0.5, shrink_rate=0.01, initial_span=1.0)
        living = torch.tensor([2.5, 1.5]).expand(2048, 2).clone()
        terminal = torch.zeros(2048, dtype=torch.bool)
        # One terminal row in 2048, far below the quantile and below zero.
        living[7] = torch.tensor([-0.3, 9.0])
        terminal[7] = True
        support.update(living, terminal)
        # Adaptive ends cover it at once: the first head's low end jumps from 0.025 to
        # -0.3, while the second's, starting at -1, already covers it and narrows slowly.
        # The anchored high end stays put.
        torch.testing.assert_close(support.core[:, 0], torch.tensor([-0.3, -1.0 + 0.01 * 2.5]))
        torch.testing.assert_close(support.core[:, 1], torch.tensor([4.0, 9.0]))
        # The same row unmarked is an outlier the quantiles ignore.
        plain = ValueSupport([(-math.inf, 4.0), (-math.inf, math.inf)], 11, margin=0.1, quantile=0.01,
                             expand_rate=0.5, shrink_rate=0.01, initial_span=1.0)
        plain.update(living, torch.zeros(2048, dtype=torch.bool))
        self.assertGreater(float(plain.core[0, 0]), -0.3)
        self.assertLess(float(plain.core[1, 1]), 9.0)
        with self.assertRaisesRegex(ValueError, "each target row"):
            support.update(living, terminal[:10])

    def test_categorical_terminal_targets_are_not_clipped(self):
        torch.manual_seed(0)
        cfg = SACConfig(critic="c51", num_atoms=101, actor_hidden=(8,), critic_hidden=(8,),
                        policy_obs_keys=("obs",), critic_obs_keys=("obs",), batch_size=4,
                        n_steps=1, num_critics=1)
        # Unbounded penalties below, as in locomotion reward groups.
        learner = SAC(cfg, 1, 1, 2, ("tracking", "regularization"), 1,
                      return_bounds=((-math.inf, 370.0), (-math.inf, 100.0)))
        # Living-value targets, with a terminating row in every other batch: far
        # rarer than the quantile, as in the G1 runs whose supports drifted.
        terminal_reward = torch.tensor([0.01, -0.08, 0.0])
        for step in range(3000):
            targets = torch.tensor([2.5, 1.4, -0.05]).expand(2048, 3) + 0.1 * torch.randn(2048, 3)
            terminal = torch.zeros(2048, dtype=torch.bool)
            if step % 2 == 0:
                targets[0], terminal[0] = terminal_reward, True
            learner.value_support.update(targets, terminal)
        support = learner._support()
        reward = terminal_reward.expand(4, 3)
        predictions = learner.critic(torch.zeros(4, 1), torch.zeros(4, 2)).float()
        probabilities, scalar, _ = learner.critic.target(predictions, reward, torch.zeros(4, 1), support)
        torch.testing.assert_close(scalar, reward)
        # The projection keeps the target's mean, so the critic can learn it.
        torch.testing.assert_close((probabilities * support).sum(-1), reward, atol=1e-5, rtol=0)

    def test_categorical_supports_anchor_return_bounds(self):
        cfg = SACConfig(critic="c51", num_atoms=11, actor_hidden=(8,), critic_hidden=(8,),
                        policy_obs_keys=("obs",), critic_obs_keys=("obs",), batch_size=4,
                        n_steps=1, support_margin=0.1, gamma=0.5)
        # Raw returns at gamma = 0.5 are twice the per-step critic units.
        bounds = ((0.0, 5.0), (0.0, 2.0), (-math.inf, 0.8))
        learner = SAC(cfg, 1, 1, 2, ("tracking", "survival", "penalty"), 1, return_bounds=bounds)
        # Only infinite ends adapt.
        torch.testing.assert_close(learner.value_support.core[:3],
                                   torch.tensor([[0.0, 2.5], [0.0, 1.0], [-0.6, 0.4]]))
        obs = torch.zeros(4, 1, 1)
        batch = TensorDict({
            "observation": {"obs": obs},
            "action": torch.zeros(4, 1, 2),
            "valid": torch.ones(4, 1, 1, dtype=torch.bool),
            "next": {"observation": {"obs": obs},
                     "reward": {"tracking": torch.full((4, 1, 1), 2.5), "survival": torch.ones(4, 1, 1),
                                "penalty": torch.full((4, 1, 1), -50.0)},
                     "terminated": torch.zeros(4, 1, 1, dtype=torch.bool),
                     "done": torch.zeros(4, 1, 1, dtype=torch.bool)},
            "target_action_noise": torch.zeros(4, 1, 2),
            "target_smoothing_noise": torch.zeros(4, 1, 2),
        }, batch_size=[4, 1])
        metrics = learner._update_critic_batch(batch)
        # The penalty's whole target lies below its adaptive end; tracking never clips.
        torch.testing.assert_close(metrics["critic/clip_low/penalty"], torch.tensor(1.0))
        torch.testing.assert_close(metrics["critic/support_clip"], torch.tensor(1.0))
        for end in ("low", "high"):
            self.assertEqual(float(metrics[f"critic/clip_{end}/tracking"]), 0.0)
        self.assertGreater(float(metrics["critic/atoms/tracking"]), 1.0)
        self.assertLess(float(metrics["critic/support_low/penalty"]), -0.6 - 0.1)
        torch.testing.assert_close(metrics["critic/support_high/tracking"], torch.tensor(2.75))
        torch.testing.assert_close(metrics["critic/support_low/survival"], torch.tensor(-0.1))
        self.assertIn("critic/support_high/entropy", metrics.keys())
        with self.assertRaisesRegex(ValueError, "finite upper end"):
            SAC(cfg, 1, 1, 2, ("a",), 1, return_bounds=((0.0, math.inf),))

    def test_reward_group_requires_finite_upper_bounds(self):
        class Unbounded:
            bounds = RewardBounds(0.0, math.inf)

            def __call__(self, physical_state, mdp_state):
                raise AssertionError

        with self.assertRaisesRegex(ValueError, "finite upper bound"):
            RewardGroup({"bonus": Unbounded()})._initialize(None)
        group = RewardGroup({"survival": Survival(1.5), "other": Survival(-0.5)})._initialize(None)
        self.assertEqual(group.step_bounds, (1.0, 1.0))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class SACEnvironmentTests(unittest.TestCase):
    def test_batched_muon_matches_torch_muon(self):
        from newrl.algos.common.optimizer import BatchedMuon
        torch.manual_seed(0)
        shapes = ((16, 16), (16, 16), (32, 16), (16, 32))
        ref_params = [torch.nn.Parameter(torch.randn(s, device="cuda")) for s in shapes]
        batched_params = [torch.nn.Parameter(p.detach().clone()) for p in ref_params]
        ref_opt = torch.optim.Muon(ref_params, lr=5e-4, weight_decay=0.1, adjust_lr_fn="match_rms_adamw")
        batched_opt = BatchedMuon(batched_params, lr=5e-4, weight_decay=0.1, adjust_lr_fn="match_rms_adamw")
        for _ in range(5):
            grads = [torch.randn_like(p) for p in ref_params]
            for rp, bp, g in zip(ref_params, batched_params, grads, strict=True):
                rp.grad = g.clone()
                bp.grad = g.clone()
            ref_opt.step()
            batched_opt.step()
        for rp, bp in zip(ref_params, batched_params, strict=True):
            torch.testing.assert_close(bp, rp, atol=2e-4, rtol=1e-4)
        # Checkpoint state_dict is interchangeable with torch.optim.Muon.
        loaded = torch.optim.Muon(
            [torch.nn.Parameter(p.detach().clone()) for p in batched_params],
            lr=5e-4, weight_decay=0.1, adjust_lr_fn="match_rms_adamw",
        )
        loaded.load_state_dict(batched_opt.state_dict())
        self.assertEqual(len(loaded.state), len(batched_params))

    def test_capture_matches_eager_and_resets_after_restore(self):
        base = dict(warmup_steps=4, buffer_steps=12, batch_size=8, n_steps=3, update_every=1,
                    utd_ratio=1, num_atoms=11, actor_hidden=(16, 16), critic_hidden=(16, 16),
                    capture_update=True)
        variants = [(dict(critic=kind, muon=muon), 1e-5, 2e-5)
                    for muon in (False, True) for kind in ("scalar", "c51", "classification")]
        # The residual row also covers the optimizer-free temperature update and the
        # target-critic actor loss under capture.
        variants.append((dict(critic="c51", muon=True, n_steps=2,
                              actor_architecture="residual", critic_architecture="residual",
                              entropy_strategy="log_proportional", policy_q_source="target",
                              action_grad_clip=3., critic_agreement=True, actor_epochs=3, actor_target_step=.03),
                         2e-5, 3e-5))
        variants.append((dict(critic="c51", muon=True, actor_architecture="swiglu", critic_architecture="swiglu"),
                         2e-5, 3e-5))
        env = StatefulEnvironment(replace(AS2WLocoFlat(), num_envs=2, graph_capture=False))
        for overrides, metric_tol, parameter_tol in variants:
            with self.subTest(**overrides):
                cfg = SACConfig(**base | overrides)
                captured = cfg.build(env)
                eager = replace(cfg, capture_update=False).build(env)
                captured.warmup(env, env.reset())
                eager.load_state_dict(captured.state_dict())
                critic_batch = captured.experience.replay.sample_windows(cfg.batch_size, cfg.n_steps).batch
                actor_batch = captured.experience.replay.sample_windows(cfg.batch_size, 1).batch[:, 0]

                def critic_inputs():
                    critic_batch["target_action_noise"] = torch.randn_like(critic_batch["action"])
                    critic_batch["target_smoothing_noise"] = torch.randn_like(critic_batch["action"])
                    return critic_batch

                def actor_inputs():
                    actor_batch["policy_noise"] = torch.randn_like(actor_batch["action"])
                    return actor_batch

                assert_capture_matches_eager(
                    self, captured, eager,
                    {"_critic_update_unlogged": critic_inputs, "_critic_update": critic_inputs,
                     "_actor_update": actor_inputs},
                    metric_tol=metric_tol, parameter_tol=parameter_tol,
                )
                self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in captured.train_op().values()))

    def test_rollout_update_and_checkpoint(self):
        env = StatefulEnvironment(replace(AS2WLocoFlat(), num_envs=2, substeps=3, graph_capture=True))
        for kind in ("scalar", "c51", "classification"):
            with self.subTest(kind=kind):
                cfg = SACConfig(critic=kind, warmup_steps=4, buffer_steps=12,
                                batch_size=8, n_steps=3, update_every=1, utd_ratio=1,
                                num_atoms=11, actor_hidden=(32,), critic_hidden=(32,))
                learner = cfg.build(env)
                carry = env.reset()
                carry, stats = learner.warmup(env, carry)
                self.assertEqual(stats.frames, 8)
                metrics = learner.train_op()
                self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in metrics.values()))
                self.assertTrue({
                    "actor/entropy", "actor/grad_norm", "critic/grad_norm",
                    "critic/value_mean", "critic/value_terminated", "reward/scale",
                    "critic/action_mismatch_z", "critic/nstep_bias", "critic/nstep_bias_abs",
                }.issubset(metrics))
                from newrl.utils.memory import replay_bytes
                storage = learner.experience.replay.storage
                expected = sum(value.untyped_storage().nbytes() for value in storage.values(True, True))
                self.assertEqual(replay_bytes(learner), expected)
                checkpoint = learner.training_state_dict()
                other = replace(cfg).build(env)
                other.load_training_state_dict(checkpoint)
                a = learner.eval().act(carry.clone(), deterministic=True)["action"]
                b = other.eval().act(carry.clone(), deterministic=True)["action"]
                torch.testing.assert_close(a, b)
                _, stats = learner.collect(env, carry)
                self.assertEqual(stats.frames, 2 * cfg.update_every)


if __name__ == "__main__":
    unittest.main()
