"""Shared PPO information boundaries, mirror regularization and bootstrap values."""

import unittest
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from newrl.algos.common.encoders import ConvEncoderConfig
from newrl.algos.common.replay import ReplayBuffer
from newrl.algos.ppo_shared import PPOSharedConfig
from newrl.commands import with_used_observations
from newrl.commands.train import TrainConfig
from newrl.utils.config import dump, load, resolve
from newrl.utils.symmetry import SymmetryTransform


def mirror(width):
    return SymmetryTransform(list(reversed(range(width))), [1] * width)


def environment():
    shapes = {"common": (4,), "policy": (2,), "secret": (3,), "extero": (1, 5, 5), "depth": (1, 4, 4)}
    groups = {key: SimpleNamespace(spatial=len(shape) == 3, shape=torch.Size(shape))
              for key, shape in shapes.items()}
    return SimpleNamespace(
        mdp=SimpleNamespace(observations=groups), action_dim=2, device="cpu",
        observation_symmetry_transform=lambda keys: mirror(sum(shapes[k][-1] for k in keys)),
        scene=SimpleNamespace(action_symmetry_transform=lambda: mirror(2)),
    )


def observation():
    return TensorDict({key: torch.randn(4, *group.shape)
                       for key, group in environment().mdp.observations.items()}, [4])


def config(**kwargs):
    return PPOSharedConfig(
        update_every=3, num_epochs=1, num_minibatches=1,
        policy_obs_keys=("policy", "common"), critic_obs_keys=("common", "secret"),
        shared_hidden=(16,), actor_hidden=(8,), critic_hidden=(8,), **kwargs,
    )


class SharedTests(unittest.TestCase):
    def test_config(self):
        cfg = resolve(TrainConfig, ["task=AS2LocoParkourPerceptive", "algo=ppo_shared",
                                    "algo.shared_encoders.extero=cnn", "algo.critic_encoders.depth=cnn"])
        self.assertEqual(load(dump(cfg.algo)), cfg.algo)
        self.assertEqual(cfg.algo.policy_obs_keys, cfg.algo.critic_obs_keys)
        used = with_used_observations(cfg.task, cfg.algo)
        self.assertTrue({"depth", "extero"}.issubset(used.mdp.observations))
        with self.assertRaises(ValueError):
            PPOSharedConfig(symmetry_coef=-1)
        with self.assertRaisesRegex(ValueError, "common"):
            PPOSharedConfig(policy_obs_keys=("policy",), critic_obs_keys=("secret",)).build(environment())

    def test_vector_normalization_history(self):
        for kwargs in ({}, {"observation_decay": 1.0}, {"observation_decay": 0.999}):
            cfg = config(**kwargs)
            model = cfg.build(environment())
            retention = kwargs.get("observation_decay", 0.9999) ** cfg.update_every
            for norm in (model.policy_norm, model.critic_norm):
                zero = torch.zeros_like(norm.sum).expand(12, -1)
                norm.update(zero)
                norm.update(torch.ones_like(zero))
                mean, _ = norm.mean_std()
                torch.testing.assert_close(mean, torch.full_like(mean, 1 / (1 + retention)))
                self.assertAlmostEqual(norm.count.item(), 12 * (1 + retention), places=5)
            self.assertEqual(load(dump(cfg)), cfg)
        for invalid in (0, -1, 1.1, float("nan")):
            with self.assertRaisesRegex(ValueError, "observation_decay"):
                config(observation_decay=invalid)

    def test_private_vectors_and_images(self):
        small = ConvEncoderConfig((4,), 8)
        model = config(policy_encoders={"extero": small}, critic_encoders={"depth": small}).build(environment())
        self.assertFalse(model.shared_extero.names)
        obs = observation()

        def evaluate(data):
            return model.act(TensorDict({"observation": data}, [4]), deterministic=True)

        base = evaluate(obs)
        for name in ("secret", "depth", "policy", "extero"):
            other = obs.clone()
            other[name] = torch.randn_like(obs[name])
            changed = evaluate(other)
            fixed, affected = ("action", "value") if name in ("secret", "depth") else ("value", "action")
            torch.testing.assert_close(base[fixed], changed[fixed], rtol=0, atol=0)
            self.assertFalse(torch.equal(base[affected], changed[affected]))

        model.eval()
        actor_only = evaluate(obs.exclude("secret", "depth"))
        torch.testing.assert_close(base["action"], actor_only["action"])

    def test_single_trunk_pass_and_joint_gradients(self):
        cfg = config(shared_encoders={})
        model = cfg.build(environment())
        obs = observation()
        vector = torch.cat([obs[k] for k in model.policy_keys], -1)
        critic = torch.cat([obs[k] for k in model.critic_keys], -1)
        features = model._shared(vector, None)
        inputs = model._head_input(features, model.policy_extero, vector, None)
        policy_loss = model.actor.distribution(inputs).mean.sum()
        value_loss = model._value(features, critic, None).sum()
        param = model.trunk.layers[0].weight
        for loss in (policy_loss, value_loss):
            grad, = torch.autograd.grad(loss, param, retain_graph=True)
            self.assertGreater(grad.norm().item(), 0)
        calls = []
        hook = model.trunk.register_forward_hook(lambda *args: calls.append(1))
        model.act(TensorDict({"observation": obs}, [4]))
        hook.remove()
        self.assertEqual(len(calls), 1)
        params = [id(p) for group in model.optimizer.param_groups for p in group["params"]]
        self.assertCountEqual(params, [id(p) for p in model.parameters()])

    def test_rollout_and_update(self):
        torch.manual_seed(42)
        for symmetry in (0., 1.):
            cfg = config(symmetry_coef=symmetry, critic_encoders={"depth": ConvEncoderConfig((4,), 8)})
            model = cfg.build(environment())
            model.rollout = ReplayBuffer(3, 4, "cpu")
            obs = observation()
            expected = []
            for i in range(3):
                decision = model.act(TensorDict({"observation": obs}, [4]))
                successor = observation()
                expected.append(model.act(TensorDict({"observation": successor}, [4]))["value"])
                done = torch.tensor([[True], [True], [False], [False]]) & (i == 1)
                decision["next"] = TensorDict({
                    "observation": successor, "done": done, "reward": {"r": torch.randn(4, 1)},
                    "terminated": done & (torch.arange(4)[:, None] == 1),
                }, [4])
                model.record(decision)
                obs = observation().where(done.squeeze(-1), successor)
            batch = model.rollout.storage
            torch.testing.assert_close(batch["next", "value"], torch.stack(expected))
            self.assertTrue("mirrored_policy_observation" in batch)
            self.assertEqual(model.policy_norm.count.item(), 0)
            with torch.no_grad():
                reflected = batch["mirrored_policy_observation"]
                shared = model._shared(reflected, batch["extero"], model.extero_mirrors)
                mirrored_log_prob = model.actor.log_prob(
                    model._head_input(shared, model.policy_extero, reflected, None),
                    model.action_mirror(batch["action"]),
                )
                delta = mirrored_log_prob - batch["action_log_prob"]
                expected_kl = (delta.expm1() - delta).mean().item() / 2
            before = model.trunk.layers[0].weight.detach().clone()
            calls = []
            hook = model.trunk.register_forward_hook(lambda module, args, output: calls.append(output.shape[0]))
            metrics = model.train_op()
            hook.remove()
            self.assertEqual(calls, [24])
            self.assertAlmostEqual(metrics["actor/approx_kl"], expected_kl, places=6)
            self.assertEqual(metrics["actor/symmetry_loss"] > 0, bool(symmetry))
            self.assertFalse(torch.equal(model.trunk.layers[0].weight, before))
            self.assertEqual(model.policy_norm.count.item(), 12)
            restored = cfg.build(environment())
            restored.load_training_state_dict(model.training_state_dict())
            for key in ("action", "value"):
                outputs = [m.act(TensorDict({"observation": obs}, [4]), deterministic=True)[key]
                           for m in (model, restored)]
                torch.testing.assert_close(*outputs)
