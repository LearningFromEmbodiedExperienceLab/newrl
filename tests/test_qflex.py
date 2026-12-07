"""Qflex: SAC with Q-guided flow exploration."""

import copy
import tempfile
import unittest
from dataclasses import fields, replace
from pathlib import Path
from typing import override

import torch
from tensordict import TensorDict

from newrl.algos.qflex import Qflex, QflexConfig
from newrl.algos.common.modules import std_ceiling_penalty
from newrl.algos.sac import SAC, SACConfig


def small(**kwargs) -> QflexConfig:
    return QflexConfig(critic="scalar", actor_hidden=(16,), critic_hidden=(16,), flow_hidden=(16,),
                       policy_obs_keys=("obs",), critic_obs_keys=("obs",), batch_size=8, n_steps=2,
                       flow_steps=4, ascent_steps=3, **kwargs)


def learner(**kwargs) -> Qflex:
    return Qflex(small(**kwargs), 3, 3, 2, ("one", "two"), 2)


def critic_batch(seed: int = 0) -> TensorDict:
    generator = torch.Generator().manual_seed(seed)
    done = torch.tensor([[False, False], [True, False]] + [[False, True]] * 6).unsqueeze(-1)
    terminated = torch.zeros_like(done)
    terminated[1, 0] = True
    return TensorDict({
        "observation": {"obs": torch.randn(8, 2, 3, generator=generator)},
        "action": torch.randn(8, 2, 2, generator=generator),
        "valid": torch.ones(8, 2, 1, dtype=torch.bool),
        "next": {"observation": {"obs": torch.randn(8, 2, 3, generator=generator)},
                 "reward": {"one": torch.randn(8, 2, 1, generator=generator),
                            "two": torch.randn(8, 2, 1, generator=generator)},
                 "terminated": terminated, "done": done},
        "target_action_noise": torch.randn(8, 2, 2, generator=generator),
        "target_smoothing_noise": torch.randn(8, 2, 2, generator=generator),
    }, [8, 2])


def actor_batch(seed: int = 1) -> TensorDict:
    generator = torch.Generator().manual_seed(seed)
    return TensorDict({
        "observation": {"obs": torch.randn(8, 3, generator=generator)},
        "policy_noise": torch.randn(8, 2, generator=generator),
        "flow_time": torch.rand(8, 1, generator=generator),
    }, [8])


class LinearValue:
    """Replace the actor objective with sum(weights * action) per sample, in the first group's head."""

    def __init__(self, weights: torch.Tensor) -> None:
        self.weights = weights

    def __call__(self, obs: torch.Tensor, action: torch.Tensor, critic=None) -> torch.Tensor:
        value = (self.weights * action).sum(-1, keepdim=True)
        # Heads for groups "one" and "two", then the entropy head.
        return torch.cat((value, torch.zeros_like(value), torch.zeros_like(value)), -1)


class QflexTests(unittest.TestCase):
    def test_without_flow_matches_sac(self):
        cfg = small()
        shared = {item.name: getattr(cfg, item.name) for item in fields(SACConfig)
                  if item.name != "name" and hasattr(cfg, item.name)}
        torch.manual_seed(0)
        sac = SAC(SACConfig(**shared), 3, 3, 2, ("one", "two"), 2)
        agent = Qflex(replace(cfg, exploration="gaussian"), 3, 3, 2, ("one", "two"), 2)
        # Gaussian exploration builds no flow, so the state matches SAC key for key.
        agent.load_state_dict(sac.state_dict())
        for step in range(3):
            torch.testing.assert_close(agent._update_critic_batch(critic_batch(step)),
                                       sac._update_critic_batch(critic_batch(step)))
            batch = actor_batch(step)
            expected = sac._update_actor_batch(batch.clone())
            actual = agent._update_actor_batch(batch.clone())
            for key in ("actor/loss", "actor/alpha", "actor/entropy", "actor/grad_norm"):
                torch.testing.assert_close(actual[key], expected[key])
            torch.testing.assert_close(actual["executed_action"], expected["action"])
        state = sac.state_dict()
        for key, value in agent.state_dict().items():
            torch.testing.assert_close(value, state[key])
        td = TensorDict({"observation": {"obs": torch.randn(5, 3)}}, [5])
        torch.testing.assert_close(agent.act(td.clone(), deterministic=True)["action"],
                                   sac.act(td.clone(), deterministic=True)["action"])

    def test_untrained_flow_is_identity(self):
        agent = learner()
        obs = torch.randn(5, 3)
        initial = torch.randn(5, 2)
        torch.testing.assert_close(agent.flow.integrate(obs, initial, 4), initial)
        td = TensorDict({"observation": {"obs": obs}}, [5])
        torch.testing.assert_close(agent.act(td, deterministic=True)["action"], agent.actor(obs)[0])

    def test_euler_integration(self):
        agent = learner()

        class TimeVelocity(torch.nn.Module):
            @override
            def forward(self, obs, action, time):
                return time.expand_as(action) * 2

        agent.flow.forward = TimeVelocity().forward
        # Left-endpoint Euler with 4 steps: 2 * (0 + 1/4 + 2/4 + 3/4) / 4 = 0.75.
        torch.testing.assert_close(agent.flow.integrate(torch.zeros(3, 3), torch.zeros(3, 2), 4),
                                   torch.full((3, 2), 0.75))

    def test_ascent_is_scale_free_and_projected(self):
        agent = learner(ascent_step_size=0.1, max_displacement=10.)
        initial = torch.zeros(4, 2)
        weights = torch.tensor([[3., 4.], [3., 4.], [6., 8.], [0., 1.]])
        results = []
        for scale in (1., 1000.):
            agent._policy_value = LinearValue(weights * scale)
            results.append(agent._improve_actions(torch.zeros(4, 3), initial))
        torch.testing.assert_close(results[0], results[1])
        # Each step moves step_size * g / rms(|g|) with rms over the batch.
        norms = weights.norm(dim=-1, keepdim=True)
        rms = norms.square().mean().sqrt()
        torch.testing.assert_close(results[0], 3 * 0.1 * weights / rms)
        agent = learner(ascent_step_size=1., max_displacement=0.25)
        agent._policy_value = LinearValue(weights)
        endpoint = agent._improve_actions(torch.zeros(4, 3), initial)
        torch.testing.assert_close(endpoint.norm(dim=-1), torch.full((4,), 0.25))
        torch.testing.assert_close(endpoint / endpoint.norm(dim=-1, keepdim=True), weights / norms)
        self.assertFalse(endpoint.requires_grad)

    def test_flow_matching_update(self):
        agent = learner()
        agent.policy_norm.update(torch.randn(16, 3))
        before = copy.deepcopy(agent)
        batch = actor_batch()
        metrics = agent._update_actor_batch(batch.clone())
        # Recompute the flow-matching loss with the pre-update networks.
        obs = before.policy_norm.normalize(batch["observation", "obs"])
        distribution = before.actor.distribution(obs)
        initial = distribution.mean + distribution.stddev * batch["policy_noise"]
        endpoint = before._improve_actions(before.critic_norm.normalize(batch["observation", "obs"]), initial.detach())
        time = batch["flow_time"]
        velocity = before.flow(obs, initial.lerp(endpoint, time), time)
        expected = (velocity - (endpoint - initial)).square().sum(-1).mean()
        torch.testing.assert_close(metrics["flow/loss"], expected)
        self.assertGreater(metrics["explore/ascent_displacement"].item(), 0)
        self.assertGreater(metrics["explore/ascent_gain"].item(), 0)
        self.assertFalse(all(torch.equal(a, b) for a, b in zip(agent.flow.parameters(), before.flow.parameters())))
        self.assertTrue({"flow/loss", "flow/grad_norm", "explore/noise_cost", "explore/ascent_gain",
                         "explore/ascent_displacement", "explore/flow_gain", "explore/flow_displacement",
                         "executed_action"}.issubset(metrics.keys()))

    def test_flow_learns_constant_improvement(self):
        torch.manual_seed(0)
        agent = learner(ascent_step_size=1., max_displacement=0.5, lr=3e-3)
        direction = torch.tensor([[0.6, 0.8]])
        agent._policy_value = LinearValue(direction.expand(8, -1))
        for step in range(300):
            agent._update_actor_batch(actor_batch(step))
        # Probe the training distribution: fresh observations and the actor's own samples.
        batch = actor_batch(1000)
        obs = agent.policy_norm.normalize(batch["observation", "obs"])
        with torch.no_grad():
            distribution = agent.actor.distribution(obs)
            initial = distribution.mean + distribution.stddev * batch["policy_noise"]
            moved = agent.flow.integrate(obs, initial, agent.cfg.flow_steps) - initial
        torch.testing.assert_close(moved, (0.5 * direction).expand(8, -1), atol=0.05, rtol=0)

    def test_exploration_modes(self):
        weights = torch.tensor([[0.6, 0.8]])
        td = TensorDict({"observation": {"obs": torch.randn(5, 3)}}, [5])
        gaussian = learner(exploration="gaussian")
        self.assertIsNone(gaussian.flow)
        self.assertNotIn("flow_optimizer", gaussian.training_state_dict())
        ascent = learner(exploration="ascent")
        ascent.load_state_dict(gaussian.state_dict())
        ascent._policy_value = LinearValue(weights)
        obs = td["observation", "obs"]
        # Deterministic acting returns the Gaussian mean, deployable without the critic.
        torch.testing.assert_close(ascent.act(td.clone(), deterministic=True)["action"], ascent.actor(obs)[0])
        torch.manual_seed(3)
        sample = gaussian.act(td.clone())["action"]
        torch.manual_seed(3)
        guided = ascent.act(td.clone())["action"]
        torch.testing.assert_close(guided, ascent._improve_actions(obs, sample))
        self.assertGreater((guided - sample).norm(dim=-1).min().item(), 0)
        metrics = ascent._update_actor_batch(actor_batch())
        self.assertTrue({"explore/noise_cost", "explore/ascent_gain", "explore/ascent_displacement"}.issubset(metrics.keys()))
        self.assertFalse(any(key.startswith("flow/") for key in metrics.keys()))
        metrics = gaussian._update_actor_batch(actor_batch())
        self.assertIn("explore/noise_cost", metrics.keys())
        self.assertFalse(any(key.startswith("explore/ascent") for key in metrics.keys()))
        with self.assertRaises(ValueError):
            QflexConfig(exploration="langevin")

    def test_ascent_accumulates_no_parameter_gradients(self):
        agent = learner(exploration="ascent")
        agent._improve_actions(torch.randn(8, 3), torch.randn(8, 2))
        self.assertTrue(all(p.grad is None for p in agent.critic.parameters()))

    def test_entropy_can_be_disabled(self):
        agent = learner(entropy=False)
        log_alpha = agent.log_alpha.detach().clone()
        metrics = agent._update_actor_batch(actor_batch())
        self.assertEqual(metrics["actor/alpha"].item(), 0.)
        torch.testing.assert_close(agent.log_alpha.detach(), log_alpha)
        reference = learner(entropy=False)
        reference.load_state_dict(agent.state_dict())
        with torch.no_grad():
            reference.log_alpha.fill_(5.)
        # A disabled temperature never enters the Bellman target.
        torch.testing.assert_close(agent._update_critic_batch(critic_batch())["critic/loss"],
                                   reference._update_critic_batch(critic_batch())["critic/loss"])

    def test_log_proportional_entropy_strategy(self):
        agent = learner(entropy_strategy="log_proportional", alpha_gain=0.05)
        self.assertIsNone(agent.alpha_optimizer)
        before = agent.log_alpha.detach().clone()
        metrics = agent._update_actor_batch(actor_batch())
        torch.testing.assert_close(agent.log_alpha.detach(), before - 0.05 * metrics["actor/entropy_gap"])
        disabled = learner(entropy=False, entropy_strategy="log_proportional")
        before = disabled.log_alpha.detach().clone()
        disabled._update_actor_batch(actor_batch())
        torch.testing.assert_close(disabled.log_alpha.detach(), before)

    def test_policy_q_source(self):
        losses = {}
        for source in ("online", "target"):
            torch.manual_seed(0)
            agent = learner(policy_q_source=source, exploration="gaussian", normalize_policy_value=False)
            with torch.no_grad():
                for parameter in agent.critic_target.parameters():
                    parameter.add_(0.5 * torch.randn_like(parameter))
            critic = agent.critic if source == "online" else agent.critic_target
            batch = actor_batch()
            with torch.no_grad():
                obs = batch["observation", "obs"]
                distribution = agent.actor.distribution(obs)
                action = distribution.mean + distribution.stddev * batch["policy_noise"]
                values = agent._policy_value(obs, action, critic).sum(-1, keepdim=True)
                log_prob = distribution.log_prob(action).sum(-1, keepdim=True)
                expected = (agent._alpha() * log_prob * agent.entropy_scale - values
                            + 0.01 * (distribution.mean / agent.cfg.soft_bound).pow(6).sum(-1, keepdim=True)
                            + std_ceiling_penalty(distribution.stddev, agent.cfg.max_std)).mean()
            losses[source] = agent._update_actor_batch(batch)["actor/loss"]
            torch.testing.assert_close(losses[source], expected)
            self.assertTrue(all(p.grad is None for p in agent.critic.parameters()))
        self.assertFalse(torch.allclose(losses["online"], losses["target"]))

    def test_config_validation(self):
        for kwargs in ({"ascent_steps": 0}, {"flow_steps": 0}, {"max_displacement": 0.}, {"entropy_strategy": "sgd"}, {"policy_q_source": "ema"},
                       {"ascent_step_size": float("inf")}, {"policy_q_aggregation": "max"},
                       {"flow_architecture": "residual", "flow_hidden": (8, 16)}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                QflexConfig(**kwargs)

    def test_checkpoint_round_trip(self):
        agent = learner()
        agent._update_critic_batch(critic_batch())
        agent._update_actor_batch(actor_batch())
        restored = learner()
        restored.load_training_state_dict(copy.deepcopy(agent.training_state_dict()))
        for model in (agent, restored):
            model._update_critic_batch(critic_batch(5))
            model._update_actor_batch(actor_batch(5))
        for key, value in restored.state_dict().items():
            torch.testing.assert_close(value, agent.state_dict()[key])


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class QflexEnvironmentTests(unittest.TestCase):
    def test_capture_matches_eager(self):
        from newrl.tasks.locomotion import AS2WLocoFlat
        from newrl.env import StatefulEnvironment

        for entropy in (True, False):
            with self.subTest(entropy=entropy):
                cfg = QflexConfig(critic="c51", entropy=entropy, warmup_steps=4, buffer_steps=12,
                                  batch_size=8, n_steps=3, update_every=1, utd_ratio=1, num_atoms=11,
                                  actor_hidden=(16, 16), critic_hidden=(16, 16), flow_hidden=(16, 16),
                                  flow_steps=3, ascent_steps=3,
                                  capture_update=True)
                env = StatefulEnvironment(replace(AS2WLocoFlat(), num_envs=2, graph_capture=False))
                captured = cfg.build(env)
                eager = replace(cfg, capture_update=False).build(env)
                captured.warmup(env, env.reset())
                eager.load_state_dict(captured.state_dict())
                critic = captured.replay.sample_windows(cfg.batch_size, cfg.n_steps)
                actor = captured.replay.sample_windows(cfg.batch_size, 1)[:, 0]
                for _ in range(6):
                    critic["target_action_noise"] = torch.randn_like(critic["action"])
                    critic["target_smoothing_noise"] = torch.randn_like(critic["action"])
                    actor["policy_noise"] = torch.randn_like(actor["action"])
                    actor["flow_time"] = torch.rand_like(actor["action"][:, :1])
                    for graph, plain, data in ((captured._critic_update, eager._critic_update, critic),
                                               (captured._actor_update, eager._actor_update, actor)):
                        torch.testing.assert_close(graph(data), plain(data), atol=3e-5, rtol=3e-5)
                    for expected, actual in zip(eager.parameters(), captured.parameters(), strict=True):
                        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
                self.assertIsNotNone(captured._actor_update.graph)
                captured.load_training_state_dict(captured.training_state_dict())
                self.assertIsNone(captured._actor_update.graph)

    def test_compiled_ascent_acting(self):
        from newrl.tasks.locomotion import AS2WLocoFlat
        from newrl.env import StatefulEnvironment

        cfg = QflexConfig(exploration="ascent", num_atoms=11, actor_hidden=(32,), critic_hidden=(32,),
                          ascent_steps=3, warmup_steps=2, buffer_steps=4, batch_size=8, n_steps=1)
        env = StatefulEnvironment(replace(AS2WLocoFlat(), num_envs=4, graph_capture=False))
        agent = cfg.build(env)
        carry = env.reset()
        # The trainer compiles act with fullgraph=True; ascent must trace without breaks.
        action = torch.compile(agent.act, fullgraph=True)(carry.clone())["action"]
        self.assertEqual(action.shape, (4, env.action_dim))
        # Compiled sampling uses its own RNG, so compare the ascent on fixed inputs.
        obs = torch.randn(4, agent.critic_norm.sum.numel(), device=env.device)
        initial = torch.randn(4, env.action_dim, device=env.device)
        with torch.no_grad():
            compiled = torch.compile(agent._improve_actions, fullgraph=True)(obs, initial)
        torch.testing.assert_close(compiled, agent._improve_actions(obs, initial), atol=1e-5, rtol=1e-5)
        self.assertGreater((compiled - initial).norm(dim=-1).min().item(), 0)
        for mode in ("gaussian", "ascent"):
            other = replace(cfg, exploration=mode).build(env)
            batch, _ = other.warmup(env, carry)
            metrics = other.train_op()
            self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in metrics.values()))

    def test_rollout_prior_update_and_checkpoint(self):
        from newrl.tasks.locomotion import AS2WLocoFlat
        from newrl.env import StatefulEnvironment

        cfg = QflexConfig(warmup_steps=4, buffer_steps=12, batch_size=8, n_steps=2, update_every=1,
                          utd_ratio=1, num_atoms=11, actor_hidden=(32,), critic_hidden=(32,),
                          flow_hidden=(32,), flow_steps=3, ascent_steps=3)
        env = StatefulEnvironment(replace(AS2WLocoFlat(), num_envs=2, substeps=3, graph_capture=True))
        agent = cfg.build(env)
        carry, stats = agent.warmup(env, env.reset())
        batch = agent.replay.storage[:agent.replay.filled].transpose(0, 1)
        metrics = agent.train_op()
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in metrics.values()))
        self.assertTrue({"actor/entropy", "critic/value_mean", "reward/scale", "flow/loss",
                         "explore/flow_gain", "explore/ascent_gain", "explore/noise_cost",
                         "critic/action_mismatch_z", "critic/nstep_bias", "critic/nstep_bias_abs",
                         "critic/entropy_value_mean"}.issubset(metrics))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prior.pt"
            torch.save({"version": 1, "transitions": batch.to_dict()}, path)
            mixed = replace(cfg, prior_data=str(path)).build(env)
            carry, _ = mixed.warmup(env, carry)
            metrics = mixed.train_op()
            self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in metrics.values()))
            self.assertIn("prior/online_advantage", metrics)
        restored = cfg.build(env)
        restored.load_training_state_dict(agent.training_state_dict())
        torch.testing.assert_close(agent.eval().act(carry.clone(), deterministic=True)["action"],
                                   restored.eval().act(carry.clone(), deterministic=True)["action"])
        _, stats = agent.collect(env, carry)
        self.assertEqual(stats.frames, 2 * cfg.update_every)


if __name__ == "__main__":
    unittest.main()
