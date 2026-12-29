"""CPU checks for GAE, normalization, the PPO update, and rollout assembly."""

import io
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from tensordict import TensorDict

from newrl.algos.common.modules import NormalActor
from newrl.algos.common.normalization import EmpiricalNormalization, ReturnNormalization
from newrl.algos.common.optimizer import MuonAdamW
from newrl.algos.common.policy_evaluation import generalized_advantage
from newrl.algos.ppo import PPO, PPOConfig
from tests.helpers import assert_capture_matches_eager, assert_compiled_loss_matches_eager
from newrl.algos.rollout import EpisodeStats, collect_rollout


class AdvantageTests(unittest.TestCase):
    def test_truncation_bootstraps_and_termination_does_not(self):
        reward = torch.tensor([[[1.0], [1.0]]])
        value = torch.zeros_like(reward)
        next_value = torch.tensor([[[0.0], [10.0]]])
        continuing = torch.zeros_like(reward, dtype=torch.bool)
        truncated = torch.tensor([[[False], [True]]])
        terminated = truncated.clone()

        truncated_adv, _ = generalized_advantage(
            reward, continuing, truncated, value, next_value, gamma=0.5, lam=1.0
        )
        terminated_adv, _ = generalized_advantage(
            reward, terminated, truncated, value, next_value, gamma=0.5, lam=1.0
        )

        self.assertTrue(torch.allclose(truncated_adv, torch.tensor([[[4.0], [6.0]]])))
        self.assertTrue(torch.allclose(terminated_adv, torch.tensor([[[1.5], [1.0]]])))

    def test_done_stops_the_trace_at_an_episode_boundary(self):
        reward = torch.tensor([[[1.0], [10.0]]])
        value = torch.zeros_like(reward)
        next_value = torch.zeros_like(reward)
        terminated = torch.zeros_like(reward, dtype=torch.bool)
        done = torch.tensor([[[True], [False]]])
        advantage, returns = generalized_advantage(
            reward, terminated, done, value, next_value, gamma=0.5, lam=1.0
        )
        self.assertTrue(torch.allclose(advantage, torch.tensor([[[1.0], [10.0]]])))
        self.assertTrue(torch.allclose(returns, advantage))


class NormalizationTests(unittest.TestCase):
    def test_merge_counts_shared_decayed_history_once(self):
        left = EmpiricalNormalization(2, decay=0.9)
        left.update(torch.ones(3, 2))
        right = EmpiricalNormalization(2, decay=0.9)
        right.load_state_dict(left.state_dict())
        expected = EmpiricalNormalization(2, decay=0.9)
        expected.load_state_dict(left.state_dict())
        initial = tuple(v.clone() for v in (left.sum, left.sum_sq, left.count))
        for step in range(4):
            a = torch.full((3, 2), float(step))
            b = torch.full((3, 2), float(step + 2))
            left.update(a)
            right.update(b)
            expected.update(torch.cat((a, b)))
        history = [v * 0.9**4 for v in initial]
        remote = torch.cat([
            (v - h).reshape(-1)
            for v, h in zip((right.sum, right.sum_sq, right.count), history, strict=True)
        ])
        with patch("newrl.algos.common.normalization.reduce_sum", side_effect=lambda x: x.add_(remote)):
            left.merge(initial, 4)
        torch.testing.assert_close(left.state_dict(), expected.state_dict())

    def test_eval_keeps_observation_statistics_fixed(self):
        norm = EmpiricalNormalization(2, decay=1.0)
        norm(torch.zeros(4, 2))
        values = torch.ones(4, 2)
        expected = norm.normalize(values)
        norm.eval()
        torch.testing.assert_close(norm(values), expected)
        self.assertEqual(float(norm.count), 4.0)
        norm.train()
        norm(values)
        self.assertEqual(float(norm.count), 8.0)

    def test_freeze_keeps_observation_statistics_fixed(self):
        norm = EmpiricalNormalization(2, decay=1.0)
        first = torch.zeros(4, 2)
        second = torch.ones(4, 2)
        norm(first)
        mean, std = norm.mean_std()
        with norm.freeze():
            frozen = norm(second)
            self.assertEqual(float(norm.count), 4.0)
        self.assertTrue(torch.allclose(frozen, (second - mean) / std))
        norm(second)
        self.assertEqual(float(norm.count), 8.0)

    def test_vectorized_return_normalization_matches_per_group(self):
        from newrl.algos.common.normalization import RewardNormalization
        torch.manual_seed(0)
        reward = torch.randn(3, 5, 2) * torch.tensor([1.0, 10.0])
        done = torch.rand(3, 5, 1) < 0.3
        for make in (lambda bound: ReturnNormalization(0.9, groups=len(bound)),
                     lambda bound: RewardNormalization(0.9, bound)):
            joint = make((1.0, 2.0))
            columns = [make((bound,)) for bound in (1.0, 2.0)]
            for chunk in (slice(0, 2), slice(2, 5)):
                joint.update(reward[:, chunk], done[:, chunk])
                for index, column in enumerate(columns):
                    column.update(reward[:, chunk, index:index + 1], done[:, chunk])
            torch.testing.assert_close(joint.scale(), torch.cat([column.scale() for column in columns]))
            torch.testing.assert_close(joint.returns, torch.cat([column.returns for column in columns], -1))
        with self.assertRaisesRegex(ValueError, "reward shape"):
            ReturnNormalization(0.9, groups=2).update(torch.zeros(3, 5, 1), torch.zeros(3, 5, 1, dtype=torch.bool))

    def test_return_scale_resets_after_done(self):
        norm = ReturnNormalization(gamma=1.0)
        reward = torch.tensor([[[1.0], [1.0]], [[1.0], [1.0]]])
        done = torch.tensor([[[True], [False]], [[False], [False]]])
        norm.update(reward, done)
        self.assertEqual(float(norm.returns[0]), 1.0)
        self.assertEqual(float(norm.returns[1]), 2.0)


class RolloutTests(unittest.TestCase):
    def test_masked_collection_matches_indexed_carry_and_terminal_rows(self):
        def run(masked):
            env = _ScriptedEnvironment()
            env.use_reset_graph = masked
            masks = []

            def reset_masked(mask):
                masks.append(mask.clone())
                return env.reset(mask)

            env.reset_masked = reset_masked
            policy = _RecordingPolicy()
            policy.rows = []
            stats = EpisodeStats()
            carry, _ = collect_rollout(env, policy, 1, env.reset(), stats)
            torch.testing.assert_close(carry["critic_observation"][0], torch.zeros(2))
            torch.testing.assert_close(carry["critic_observation"][1], torch.tensor([1., 10.]))
            carry, _ = collect_rollout(env, policy, 1, carry, stats)
            return carry, policy.rows, masks

        eager, expected, _ = run(False)
        captured, actual, masks = run(True)
        self.assertEqual([mask.tolist() for mask in masks], [[True, False], [False, False]])
        torch.testing.assert_close(captured, eager)
        torch.testing.assert_close(actual, expected)
        self.assertNotIn("done", captured)

    def test_successor_is_kept_when_a_world_resets(self):
        env = _ScriptedEnvironment()
        policy = _RecordingPolicy()
        policy.rows = []
        carry, _ = collect_rollout(env, policy, 2, env.reset(), EpisodeStats())
        batch = torch.stack(policy.rows, dim=1)
        self.assertEqual(tuple(batch.batch_size), (2, 2))
        torch.testing.assert_close(batch["next", "reward", "tracking"], torch.ones(2, 2, 1))
        self.assertTrue(
            torch.equal(batch["policy_observation"][:, 0], torch.tensor([[0.0], [0.0]]))
        )
        self.assertTrue(
            torch.equal(
                batch["next", "critic_observation"][:, 0],
                torch.tensor([[1.0, 10.0], [1.0, 10.0]]),
            )
        )
        self.assertTrue(
            torch.equal(
                batch["policy_observation"][:, 1], torch.tensor([[50.0], [1.0]])
            )
        )
        self.assertTrue(
            torch.equal(carry["observation", "state"], torch.tensor([[51.0], [2.0]]))
        )
        self.assertEqual(
            batch["mdp_state", "episode_step"].tolist(), [[[0], [0]], [[0], [1]]]
        )
        self.assertEqual(carry["mdp_state", "episode_step"].tolist(), [[1], [2]])


class MetricCollectionTests(unittest.TestCase):
    def test_episode_windows_ignore_rollout_boundaries_and_empty_windows_omit_rates(self):
        env = _ScriptedEnvironment()
        policy = _RecordingPolicy()
        policy.rows = []
        totals = EpisodeStats(interval=2)
        carry, first = collect_rollout(env, policy, 1, env.reset(), totals)
        self.assertEqual(first.episode_windows, [])
        carry, second = collect_rollout(env, policy, 4, carry, totals)
        self.assertEqual(second.frames, 8)
        self.assertEqual([offset for offset, _ in second.episode_windows], [2, 6])
        ended, empty = [values for _, values in second.episode_windows]
        self.assertEqual(ended["train/truncation_rate"], 1)
        self.assertEqual(ended["train/truncation/timeout"], 1)
        self.assertEqual(ended["train/termination/fall"], 0)
        self.assertEqual(empty, {
            "train/episodes": 1, "train/episodes_in_window": 0, "train/reward_mean": 1.0,
            "train/metric_active/feet_contact": 2.0, "train/reward_active/tracking/tracking": 1.0,
        })
        env._observation[0] = 0
        _, third = collect_rollout(env, policy, 1, carry, totals)
        _, final = third.episode_windows[0]
        self.assertEqual(final["train/return"], 5)
        self.assertEqual(final["train/episode_len"], 5)

    def test_metrics_are_reported_per_frame_and_kept_out_of_the_rollout(self):
        cfg = PPOConfig(
            policy_obs_keys=("state",), critic_obs_keys=("state",),
            actor_hidden=(8,), critic_hidden=(8,), update_every=3,
        )
        policy = PPO(cfg, policy_dim=1, critic_dim=1, action_dim=2)
        policy.episode_stats = EpisodeStats(interval=3)
        env = _ScriptedEnvironment()
        _, stats = policy.collect(env, env.reset())
        # Every collected frame scores 2.0, and the mean is per frame, not per episode.
        self.assertEqual(stats.frames, 6)
        self.assertAlmostEqual(stats.episode_windows[0][1]["train/metric_active/feet_contact"], 2.0, places=6)
        self.assertNotIn("metrics", policy.rollout.storage["next"].keys())


class PPOTests(unittest.TestCase):
    def test_collection_preserves_actor_inputs(self):
        cfg = PPOConfig(
            policy_obs_keys=("state",), critic_obs_keys=("state",),
            actor_hidden=(8,), critic_hidden=(8,),
        )
        policy = PPO(cfg, policy_dim=1, critic_dim=1, action_dim=2)
        env = _ScriptedEnvironment()
        cfg.update_every = 3
        policy.collect(env, env.reset())
        batch = policy.rollout.storage.transpose(0, 1)
        with torch.no_grad():
            actual = policy.actor.log_prob(batch["policy_observation"], batch["action"])
        torch.testing.assert_close(actual, batch["action_log_prob"])
        self.assertNotIn("raw_policy", batch.keys())
        self.assertEqual(policy.policy_norm.count.item(), 0)
        self.assertEqual(policy.critic_norm.count.item(), 0)

    def test_asymmetric_statistics_update_once_after_all_epochs(self):
        for decay in (1., .99):
            cfg = PPOConfig(
                policy_obs_keys=("state",), critic_obs_keys=("privileged",),
                actor_hidden=(8,), critic_hidden=(8,), update_every=4,
                num_minibatches=2, num_epochs=2, observation_decay=decay,
            )
            policy = PPO(cfg, policy_dim=2, critic_dim=3, action_dim=2)
            actor = torch.randn(4, 4, 2) + 1
            critic = torch.randn(4, 4, 3) - 1
            batch = _random_batch(4, 4, 3, 2)
            batch["observation"] = TensorDict({"state": actor, "privileged": critic}, [4, 4])
            policy.policy_norm.update(torch.ones(2, 2))
            policy.critic_norm.update(torch.zeros(2, 3))
            policy.act(batch)
            torch.testing.assert_close(batch["raw_policy"], actor)
            counts = []
            hook = policy.critic.register_forward_pre_hook(
                lambda *_: counts.append((policy.policy_norm.count.item(), policy.critic_norm.count.item()))
            )
            policy._train_batch(batch.exclude("observation"))
            hook.remove()
            self.assertEqual(counts, [(2., 2.)] * 4)
            for norm, raw, prior in ((policy.policy_norm, actor, 1.), (policy.critic_norm, critic, 0.)):
                history = 2 * decay**cfg.update_every
                torch.testing.assert_close(norm.count.item(), history + 16)
                torch.testing.assert_close(norm.sum, raw.sum((0, 1)) + prior * history)
                torch.testing.assert_close(norm.sum_sq, raw.square().sum((0, 1)) + prior * history)

    def test_cached_values_follow_resets_and_rollout_boundaries(self):
        cfg = PPOConfig(policy_obs_keys=("state",), critic_obs_keys=("state",),
                        actor_hidden=(8,), critic_hidden=(8,))
        policy = PPO(cfg, policy_dim=1, critic_dim=1, action_dim=2)
        env = _ScriptedEnvironment()
        cfg.update_every = 2
        carry, _ = policy.collect(env, env.reset())
        batch = policy.rollout.storage.transpose(0, 1).clone()
        with torch.no_grad():
            expected = policy.critic(policy.critic_norm.normalize(batch["critic_observation"]))
            torch.testing.assert_close(batch["value"], expected)
            torch.testing.assert_close(batch["next", "value"][1, 0], batch["value"][1, 1])
            previous = carry["value"].clone()
            for parameter in policy.critic.parameters():
                parameter.add_(0.5)
            expected = policy.critic(policy.critic_norm.normalize(carry["observation", "state"]))
        policy.collect(env, carry)
        next_batch = policy.rollout.storage.transpose(0, 1)
        torch.testing.assert_close(next_batch["value"][:, 0], expected)
        self.assertFalse(torch.equal(previous, expected))

    def test_training_checkpoint_restores_model_normalizers_and_optimizer(self):
        for muon in (False, True):
            with self.subTest(muon=muon):
                cfg = PPOConfig(
                    muon=muon,
                    normalize_reward=True,
                    actor_hidden=(8, 8),
                    critic_hidden=(8, 8),
                    num_epochs=1,
                    num_minibatches=2,
                )
                dims = dict(policy_dim=3, critic_dim=3, action_dim=2)
                policy = PPO(cfg, **dims)
                batch = _random_batch(num_envs=4, steps=4, policy_dim=3, action_dim=2)
                policy.policy_norm.update(batch["policy_observation"])
                policy._train_batch(batch)
                checkpoint = io.BytesIO()
                torch.save(policy.training_state_dict(), checkpoint)
                checkpoint.seek(0)
                restored = PPO(cfg, **dims)
                restored.load_training_state_dict(torch.load(checkpoint, weights_only=True))
                torch.testing.assert_close(restored.state_dict(), policy.state_dict())

                torch.manual_seed(0)
                expected = policy._train_batch(batch)
                torch.manual_seed(0)
                actual = restored._train_batch(batch)
                self.assertEqual(actual, expected)
                torch.testing.assert_close(restored.state_dict(), policy.state_dict())

    def test_muon_updates_hidden_matrices_and_restores_live_groups(self):
        cfg = PPOConfig(
            muon=True,
            actor_hidden=(8, 8),
            critic_hidden=(8, 8),
            num_epochs=1,
            num_minibatches=2,
            weight_decay=0.02,
        )
        policy = PPO(cfg, policy_dim=3, critic_dim=3, action_dim=2)
        optimizer = policy.optimizer
        self.assertIsInstance(optimizer, MuonAdamW)
        expected = [
            policy.actor.backbone.layers[3].weight,
            policy.critic.backbone.layers[3].weight,
        ]
        muon_params = [
            p for group in optimizer.muon.param_groups for p in group["params"]
        ]
        self.assertEqual([id(p) for p in muon_params], [id(p) for p in expected])
        all_params = [p for group in optimizer.param_groups for p in group["params"]]
        self.assertCountEqual(map(id, all_params), map(id, policy.parameters()))
        self.assertTrue(
            all(group["weight_decay"] == cfg.weight_decay for group in optimizer.param_groups)
        )

        tracked = (*muon_params, policy.actor.mean.weight)
        before = [p.detach().clone() for p in tracked]
        batch = _random_batch(num_envs=4, steps=4, policy_dim=3, action_dim=2)
        metrics = policy._train_batch(batch)
        for previous, parameter in zip(before, tracked, strict=True):
            self.assertFalse(torch.equal(previous, parameter))
        self.assertTrue(torch.isfinite(torch.tensor(metrics["actor/approx_kl"])))
        self.assertEqual(metrics["actor/lr"], cfg.lr)

        restored = PPO(cfg, policy_dim=3, critic_dim=3, action_dim=2).optimizer
        restored.load_state_dict(optimizer.state_dict())
        self.assertTrue(restored.muon.state)
        self.assertTrue(restored.adamw.state)
        restored.param_groups[0]["lr"] = 0.001
        self.assertEqual(restored.adamw.param_groups[0]["lr"], 0.001)
        restored.param_groups[-1]["lr"] = 0.002
        self.assertEqual(restored.muon.param_groups[-1]["lr"], 0.002)

    def test_muon_falls_back_to_adamw_with_no_eligible_matrices(self):
        cfg = PPOConfig(muon=True, actor_hidden=(8,), critic_hidden=(8,))
        policy = PPO(cfg, policy_dim=3, critic_dim=3, action_dim=2)
        self.assertIsInstance(policy.optimizer, torch.optim.AdamW)

    def test_rejects_scalar_batches_without_feature_dimension(self):
        policy = PPO(PPOConfig(), policy_dim=3, critic_dim=3, action_dim=2)
        batch = _random_batch(num_envs=4, steps=4, policy_dim=3, action_dim=2)
        batch["action_log_prob"] = batch["action_log_prob"].squeeze(-1)
        with self.assertRaisesRegex(ValueError, "action_log_prob.*shape"):
            policy._train_batch(batch)

    def test_reward_scale_and_update(self):
        torch.manual_seed(0)
        policy = PPO(
            PPOConfig(
                num_epochs=2,
                num_minibatches=2,
                actor_hidden=(8,),
                critic_hidden=(8,),
                gamma=0.5,
                lam=1.0,
                lr=1e-2,
                clamp_reward=True,
            ),
            policy_dim=3,
            critic_dim=3,
            action_dim=2,
        )
        batch = _random_batch(num_envs=4, steps=4, policy_dim=3, action_dim=2)
        expected = batch["next", "reward", "tracking"].sum(-1, keepdim=True)
        expected = expected + batch["next", "reward", "regularization"]
        policy.critic.head.weight.data.zero_()
        policy.critic.head.bias.data.zero_()
        with torch.no_grad():
            value = policy.critic(batch["critic_observation"])
        self.assertTrue(torch.allclose(value, torch.zeros_like(value)))
        before = policy.policy_norm.count.clone()
        actor_before = policy.actor.mean.weight.detach().clone()
        with patch(
            "newrl.algos.ppo.generalized_advantage", wraps=generalized_advantage
        ) as gae:
            metrics = policy._train_batch(batch)
        torch.testing.assert_close(gae.call_args.args[0], expected.clamp_min(0) * 0.5)
        self.assertTrue(torch.equal(policy.policy_norm.count, before + 16))
        self.assertGreater(float(policy.critic_norm.count), 0.0)
        self.assertFalse(torch.equal(policy.actor.mean.weight, actor_before))
        self.assertTrue(
            all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
        )
        self.assertIn("actor/policy_loss", metrics)
        self.assertEqual(
            metrics["critic/neg_rew_ratio"], float((expected <= 0).float().mean())
        )

    def test_std_stays_inside_its_bounds(self):
        actor = NormalActor(4, 3, hidden=(8,), min_std=0.05, max_std=0.4)
        scale = actor.scale()
        self.assertTrue(torch.all(scale > 0.05))
        self.assertTrue(torch.all(scale < 0.4))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class PPOCaptureTests(unittest.TestCase):
    def test_capture_matches_eager_and_resets_after_restore(self):
        for muon in (False, True):
            with self.subTest(muon=muon):
                cfg = PPOConfig(
                    muon=muon, capture_update=True,
                    actor_hidden=(16, 16), critic_hidden=(16, 16),
                )
                dims = dict(policy_dim=8, critic_dim=8, action_dim=4, device="cuda")
                captured = PPO(cfg, **dims)
                eager = PPO(replace(cfg, capture_update=False), **dims)
                eager.load_state_dict(captured.state_dict())
                batch = _update_batch(captured)
                assert_capture_matches_eager(self, captured, eager, {"_update": batch})

    def test_compiled_loss_matches_eager(self):
        cfg = PPOConfig(capture_update=False, amp="none", actor_hidden=(16, 16), critic_hidden=(16, 16))
        dims = dict(policy_dim=8, critic_dim=8, action_dim=4, device="cuda")
        compiled = PPO(cfg, **dims)
        eager = PPO(replace(cfg, compile_update=False), **dims)
        eager.load_state_dict(compiled.state_dict())
        assert_compiled_loss_matches_eager(compiled, eager, _update_batch(compiled))

    def test_bf16_trunks_keep_fp32_outputs_and_a_unit_first_ratio(self):
        cfg = PPOConfig(policy_obs_keys=("state",), critic_obs_keys=("state",))
        policy = PPO(cfg, policy_dim=8, critic_dim=8, action_dim=4, device="cuda")
        dtypes = []
        hook = policy.actor.backbone.layers[0].register_forward_hook(lambda _, __, out: dtypes.append(out.dtype))
        batch = _update_batch(policy, 4096)
        acted = policy.act(TensorDict({"observation": {"state": torch.randn(4096, 8, device="cuda")}}, [4096]))
        hook.remove()
        self.assertEqual(dtypes, [torch.bfloat16])
        self.assertEqual(acted["action"].dtype, torch.float32)
        self.assertEqual(policy.critic(batch["critic_observation"]).dtype, torch.float32)
        for key in ("policy_observation", "action", "action_log_prob"):
            batch[key] = acted[key]
        _, metrics = policy._loss_fn(batch)
        self.assertLess(abs(float(metrics["actor/approx_kl"])), 1e-5)
        self.assertTrue(all(p.dtype == torch.float32 for p in policy.parameters()))

    def test_capture_survives_reward_normalization(self):
        cfg = PPOConfig(
            capture_update=True, normalize_reward=True, num_epochs=1, num_minibatches=4,
            actor_hidden=(8,), critic_hidden=(8,),
        )
        policy = PPO(cfg, policy_dim=3, critic_dim=3, action_dim=2, device="cuda")
        batch = _random_batch(num_envs=4, steps=4, policy_dim=3, action_dim=2).to("cuda")
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in policy._train_batch(batch).values()))
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in policy._train_batch(batch).values()))
        self.assertIsNotNone(policy._update.graph)


class RecordValuesTests(unittest.TestCase):
    def test_only_reset_worlds_are_reevaluated(self):
        from newrl.algos.common.batch import NEXT_VALUE, VALUE, record_values

        transition = TensorDict({
            "observation": {"x": torch.tensor([[1.], [2.], [3.]])},
            "mdp_state": {"episode_step": torch.tensor([[4], [0], [7]])},
            "next": {"observation": {"x": torch.tensor([[5.], [6.], [7.]])}},
            VALUE: torch.tensor([[-1.], [-1.], [-1.]]),
        }, [3])
        record_values(transition, lambda observation: 10 * observation["x"])
        self.assertEqual(transition[VALUE].tolist(), [[-1.], [20.], [-1.]])
        self.assertEqual(transition[NEXT_VALUE].tolist(), [[50.], [60.], [70.]])


class _RecordingPolicy:
    """Write the same fields PPO would, without knowing about the collector."""

    def act(self, tensordict):
        observation = tensordict["observation"]
        tensordict["policy_observation"] = observation["state"]
        tensordict["critic_observation"] = torch.cat(
            [observation["state"], observation["extra"]], dim=-1
        )
        tensordict["action"] = torch.zeros(tensordict.batch_size[0], 2)
        tensordict["action_log_prob"] = torch.zeros(tensordict.batch_size[0], 1)
        return tensordict

    def record(self, transition):
        observation = transition["next", "observation"]
        transition["next", "critic_observation"] = torch.cat(
            [observation["state"], observation["extra"]], dim=-1
        )

        self.rows.append(transition.exclude("observation", ("next", "observation")).clone())


class _ScriptedEnvironment:
    def __init__(self):
        from types import SimpleNamespace
        self.mdp = SimpleNamespace(rewards={"tracking": SimpleNamespace(keys=("tracking",))})
        self.num_envs = 2
        self.device = torch.device("cpu")
        self.nan_guard = True
        self.guard_delay = 0
        self._observation = torch.zeros(self.num_envs, 1)
        self._episode_step = torch.zeros(self.num_envs, 1, dtype=torch.long)

    def reset(self, env_ids=None):
        if env_ids is None:
            self._observation[:] = 0
            self._episode_step[:] = 0
        else:
            self._observation[env_ids] = 50
            self._episode_step[env_ids] = 0
        return self._transition(
            torch.zeros(self.num_envs, 1),
            torch.zeros(self.num_envs, 1, dtype=torch.bool),
        )

    def step_(self, sim_inputs):
        self._observation = self._observation + 1
        self._episode_step += 1
        done = torch.zeros(self.num_envs, 1, dtype=torch.bool)
        done[0, 0] = bool(self._observation[0, 0] == 1)
        sim_inputs["next"] = self._transition(torch.ones(self.num_envs, 1), done)
        return sim_inputs

    def _transition(self, reward, done):
        return TensorDict(
            {
                "observation": TensorDict(
                    {
                        "state": self._observation.clone(),
                        "extra": self._observation.clone() + 9,
                    },
                    batch_size=[self.num_envs],
                ),
                "mdp_state": TensorDict(
                    {"episode_step": self._episode_step.clone()},
                    batch_size=[self.num_envs],
                ),
                "reward": {"tracking": reward},
                "metrics": {"feet_contact": 2 * reward},
                "terminated": torch.zeros_like(done),
                "truncated": done,
                "termination_terms": {"fall": torch.zeros_like(done)},
                "truncation_terms": {"timeout": done},
                "done": done,
            },
            batch_size=[self.num_envs],
        )


def _update_batch(policy, n=8):
    device = policy.device
    policy_dim = policy.policy_norm.sum.numel()
    critic_dim = policy.critic_norm.sum.numel()
    action_dim = policy.actor.mean.out_features
    return TensorDict(
        {
            "policy_observation": torch.randn(n, policy_dim, device=device),
            "critic_observation": torch.randn(n, critic_dim, device=device),
            "action": torch.randn(n, action_dim, device=device),
            "action_log_prob": torch.zeros(n, 1, device=device),
            "adv": torch.randn(n, 1, device=device),
            "raw_advantage": torch.randn(n, 1, device=device),
            "ret": torch.randn(n, 1, device=device),
        },
        batch_size=[n],
        device=device,
    )


def _random_batch(num_envs, steps, policy_dim, action_dim):
    observation = torch.randn(num_envs, steps, policy_dim)
    return TensorDict(
        {
            "policy_observation": observation,
            "critic_observation": observation.clone(),
            "value": torch.randn(num_envs, steps, 1),
            ("next", "value"): torch.randn(num_envs, steps, 1),
            "action": torch.randn(num_envs, steps, action_dim),
            "action_log_prob": torch.zeros(num_envs, steps, 1),
            ("next", "reward"): {
                "tracking": torch.randn(num_envs, steps, 2),
                "regularization": -torch.rand(num_envs, steps, 1),
            },
            ("next", "terminated"): torch.zeros(num_envs, steps, 1, dtype=torch.bool),
            ("next", "done"): torch.zeros(num_envs, steps, 1, dtype=torch.bool),
        },
        batch_size=[num_envs, steps],
    )


if __name__ == "__main__":
    unittest.main()
