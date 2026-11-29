"""Qflex update ordering, boundary handling, normalization and capture."""
import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from tensordict import TensorDict

from newrl.algos.qflex import BatchRenorm, Qflex, QflexConfig


def learner(device="cpu", **kwargs):
    cfg = QflexConfig(hidden=(8,), batch_size=8, grad_step_num=2, flow_steps=2,
                      warmup_steps=2, buffer_steps=8, policy_obs_keys=("obs",),
                      critic_obs_keys=("obs",), **kwargs)
    return Qflex(cfg, 3, 3, 2, ("one", "two"), 2, device=device)


def inputs(device="cpu"):
    return TensorDict({"policy_obs": torch.randn(8, 3, device=device),
        "policy_next": torch.randn(8, 3, device=device),
        "critic_obs": torch.randn(8, 3, device=device),
        "critic_next": torch.randn(8, 3, device=device),
        "action": torch.randn(8, 2, device=device).clamp(-1, 1),
        "reward": torch.randn(8, 2, device=device),
        "terminated": torch.arange(8, device=device).remainder(2).bool().unsqueeze(-1),
        "noise": torch.randn(8, 2, device=device), "time": torch.rand(8, 1, device=device)}, [8])


class QflexTests(unittest.TestCase):
    def test_renorm_statistics_and_freeze(self):
        norm = BatchRenorm(3)
        x = torch.tensor([[1., 2., 4.], [3., 6., 8.]])
        for _ in range(12):
            before = copy.deepcopy(norm.state_dict())
            mean = x.mean(0)
            var = (x.square().mean(0) - mean.square()).clamp_min(1e-5)
            if before["count"] >= 10:
                r = ((var + 1e-5) / (before["variance"] + 1e-5)).sqrt().clamp(1/3, 3)
                d = ((mean - before["mean"]) / (before["variance"] + 1e-5).sqrt()).clamp(-5, 5)
                mean = mean - d * var.sqrt() / r
                var = var / r.square()
            expected = (x - mean) / (var + 1e-5).sqrt()
            torch.testing.assert_close(norm(x, update_stats=True), expected)
        before = copy.deepcopy(norm.state_dict())
        value = x.clone().requires_grad_()
        norm(value).sum().backward()
        self.assertIsNotNone(value.grad)
        for key, actual in norm.state_dict().items():
            torch.testing.assert_close(actual, before[key])
        torch.testing.assert_close(norm.mean, x.mean(0))

    def test_gradient_ascent_unbounded_and_detached(self):
        agent = learner(grad_step_size=10., max_action_update_norm=2.0)
        class Quadratic(nn.Module):
            def forward(self, obs, action):
                return (-(action - 3).square().sum(-1, keepdim=True)).unsqueeze(-2).expand(-1, 2, -1)
        agent.critic_target = Quadratic()
        initial = torch.zeros(8, 2)
        endpoint = agent._improve_actions(torch.zeros(8, 3), initial)
        self.assertGreater(endpoint.min().item(), 1.)
        self.assertFalse(endpoint.requires_grad)
        self.assertLess((endpoint - 3).square().sum(), (initial - 3).square().sum())

    def test_euler_and_environment_clipping(self):
        agent = learner(action_mode="official")
        class Constant(nn.Module):
            def forward(self, x):
                return torch.full_like(x[..., :2], 100.)
        agent.flow = Constant()
        obs = torch.zeros(2, 3)
        torch.testing.assert_close(agent._integrate(obs, torch.zeros(2, 2)), torch.full((2, 2), 2.))
        agent.updates.fill_(1)
        td = TensorDict({"observation": {"obs": obs}}, [2])
        action = agent.act(td, deterministic=True)["action"]
        torch.testing.assert_close(action, torch.ones_like(action))
        single = agent.act(td[:1].clone(), deterministic=True)["action"]
        torch.testing.assert_close(single, action[:1])

    def test_action_modes_reference_and_warmup(self):
        for mode in ("unbounded", "official"):
            agent = learner(action_mode=mode, warmup_std=2.5)
            with torch.no_grad():
                agent.reference.net.head.weight.zero_()
                agent.reference.net.head.bias.copy_(torch.tensor([3., -3., 0., 0.]))
                agent.flow.head.weight.zero_()
                agent.flow.head.bias.zero_()
            obs = torch.zeros(4096, 3)
            noise = torch.full((4096, 2), 0.5)
            expected = torch.tensor([3.5, -2.5]).expand(4096, -1)
            if mode == "official":
                expected = expected.tanh()
            torch.testing.assert_close(agent.reference(obs, noise), expected)
            td = TensorDict({"observation": {"obs": obs}}, [4096])
            for updates in (0, 1):
                agent.updates.fill_(updates)
                action = agent.act(td.clone(), deterministic=True)["action"]
                expected_action = torch.tensor([3., -3.]).expand(4096, -1)
                if mode == "official":
                    expected_action = expected_action.tanh()
                torch.testing.assert_close(action, expected_action)
            agent._warming_up = True
            torch.manual_seed(42)
            warmup = agent.act(td.clone())["action"]
            if mode == "official":
                self.assertLessEqual(warmup.abs().max().item(), 1.)
            else:
                self.assertGreater(warmup.abs().max().item(), 1.)
                self.assertAlmostEqual(warmup.std().item(), 2.5, delta=0.1)
                self.assertAlmostEqual(warmup.mean().item(), 0., delta=0.1)

    def test_ascent_cap_is_not_an_action_bound(self):
        agent = learner(max_action_update_norm=0.25, grad_step_size=100.)
        class LinearQ(nn.Module):
            def forward(self, obs, action):
                return action.sum(-1, keepdim=True).unsqueeze(-2).expand(-1, 2, -1)
        agent.critic_target = LinearQ()
        initial = torch.full((8, 2), 3.)
        actual = agent._improve_actions(torch.zeros(8, 3), initial)
        torch.testing.assert_close((actual - initial).norm(dim=-1), torch.full((8,), 0.5))
        self.assertTrue((actual > 3).all())

    def test_terminal_bootstrapping_and_detached_target(self):
        agent = learner()
        batch = inputs()
        reference = copy.deepcopy(agent)
        with torch.no_grad():
            next_action = reference.reference(batch["policy_next"], batch["noise"])
        predictions = reference.critic(
            torch.cat((batch["critic_obs"], batch["critic_next"])),
            torch.cat((batch["action"], next_action)), update_stats=True)
        current, successor = predictions.chunk(2)
        target = batch["reward"] + reference.cfg.gamma * (~batch["terminated"]) * successor.detach().min(-2).values
        expected = (current - target.unsqueeze(-2)).square().mean((0, 2)).sum()
        expected.backward()
        actual = agent._update_critic(batch)["critic/loss"]
        torch.testing.assert_close(actual, expected)
        for a, b in zip(agent.critic.parameters(), reference.critic.parameters()):
            torch.testing.assert_close(a.grad, b.grad)
        # Truncations still bootstrap; only terminated masks the successor value.
        torch.testing.assert_close(target[batch["terminated"].squeeze(-1)],
                                   batch["reward"][batch["terminated"].squeeze(-1)])

    def test_update_order_and_checkpoint(self):
        agent = learner()
        batch = inputs()
        original = [p.clone() for p in agent.critic_target.parameters()]
        metrics = agent._update_critic(batch)
        for before, after in zip(original, agent.critic_target.parameters()):
            torch.testing.assert_close(before, after)
        for source, target in zip(agent.critic.buffers(), agent.critic_target.buffers()):
            torch.testing.assert_close(source, target)
        frozen = copy.deepcopy(agent.critic_target.state_dict())
        metrics.update(agent._update_reference(batch))
        for key, actual in agent.critic_target.state_dict().items():
            torch.testing.assert_close(actual, frozen[key])
        metrics.update(agent._update_flow(batch))
        for source, target in zip(agent.critic.parameters(), agent.critic_target.parameters()):
            torch.testing.assert_close(source, target)
        self.assertTrue(all(torch.isfinite(v).all() for v in metrics.values()))
        self.assertTrue(all(p.grad is None for p in agent.critic_target.parameters()))
        restored = learner()
        restored.load_training_state_dict(copy.deepcopy(agent.training_state_dict()))
        for model in (agent, restored):
            model._update_critic(batch)
            model._update_reference(batch)
            model._update_flow(batch)
        for key, actual in restored.state_dict().items():
            torch.testing.assert_close(actual, agent.state_dict()[key])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_capture_parity(self):
        for mode in ("unbounded", "official"):
            eager, captured = learner("cuda", action_mode=mode), learner("cuda", capture_updates=True, action_mode=mode)
            captured.load_state_dict(eager.state_dict())
            # Exercise capture/replay on both sides of the normalization warmup.
            for _ in range(12):
                batch = inputs("cuda")
                for name in ("critic", "reference", "flow"):
                    a = getattr(eager, "_" + name + "_update")(batch)
                    b = getattr(captured, "_" + name + "_update")(batch)
                    for key in a.keys():
                        torch.testing.assert_close(a[key], b[key], atol=2e-5, rtol=2e-4)
                for key, actual in captured.state_dict().items():
                    torch.testing.assert_close(actual, eager.state_dict()[key], atol=2e-5, rtol=2e-4)
            captured.load_training_state_dict(copy.deepcopy(eager.training_state_dict()))
            self.assertIsNone(captured._flow_update.graph)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_environment_prior_and_playback(self):
        from newrl.configs import AS2WLocomotion
        from newrl.env import StatefulEnvironment
        env = StatefulEnvironment(AS2WLocomotion(num_envs=2, graph_capture=False))
        cfg = QflexConfig(hidden=(8,), batch_size=8, grad_step_num=2, flow_steps=2,
                          warmup_steps=2, buffer_steps=8)
        agent = cfg.build(env)
        batch, carry = agent.warmup(env, env.reset())
        self.assertEqual(batch.batch_size, torch.Size([2, 2]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prior.pt"
            torch.save({"version": 1, "transitions": batch.to_dict()}, path)
            mixed = replace(cfg, prior_data=str(path)).build(env)
            other_batch, _ = mixed.warmup(env, carry)
            self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in mixed.train_op(other_batch).values()))
        agent.train_op(batch)
        batch, _ = agent.collect(env, 2, carry)
        self.assertTrue(torch.isfinite(batch["action"]).all())
        saved = cfg.build(env)
        saved.load_training_state_dict(agent.training_state_dict())
        torch.testing.assert_close(agent.act(carry.clone(), deterministic=True)["action"],
                                   saved.act(carry.clone(), deterministic=True)["action"])


if __name__ == "__main__":
    unittest.main()
