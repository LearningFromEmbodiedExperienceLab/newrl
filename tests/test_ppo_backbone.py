"""PPO trunk choices preserve dimensions, gradients and checkpoint layout."""

import unittest

import torch
from torch import nn

from newrl.algos.common.modules import MLP, NormalActor, PPOBackbone, Value
from newrl.commands.train import TrainConfig
from newrl.utils.config import dump, load, resolve


class BackboneTests(unittest.TestCase):
    def test_default_preserves_mlp(self):
        torch.manual_seed(12)
        expected = MLP((5, 16, 16), nn.Mish, first_non_muon=True).orth()
        torch.manual_seed(12)
        actual = PPOBackbone().build(5, (16, 16), nn.Mish)
        torch.testing.assert_close(actual.state_dict(), expected.state_dict())

    def test_residual_shapes_and_gradients(self):
        for kind in ("residual", "swiglu"):
            for norm in (None, "layer", "rms"):
                with self.subTest(kind=kind, norm=norm):
                    cfg = PPOBackbone(kind, 12, norm)
                    x = torch.randn(3, 4, 5)
                    model = cfg.build(5, (16, 16, 16), nn.Mish)
                    self.assertTrue(model[0].weight._non_muon)
                    y = model(x)
                    self.assertEqual(y.shape, (3, 4, 16))
                    expected = 24 if kind == "swiglu" else 12
                    self.assertEqual(model[1].up.out_features, expected)
                    y.sin().sum().backward()
                    for p in model.parameters():
                        self.assertTrue(torch.isfinite(p.grad).all())
                    actor = NormalActor(5, 2, (16, 16, 8), backbone=cfg)
                    critic = Value(5, (16, 16, 8), backbone=cfg)
                    self.assertEqual(actor.distribution(x).mean.shape, (3, 4, 2))
                    self.assertEqual(critic(x).numel(), 12)

    def test_config(self):
        for name in ("ppo_shared", "ppo", "ppo_symaug"):
            cfg = resolve(TrainConfig, ["task=AS2LocoFlat", f"algo={name}", "algo.backbone.kind=swiglu",
                                        "algo.backbone.norm=rms", "algo.backbone.inner=176"])
            self.assertEqual(load(dump(cfg.algo)).backbone, PPOBackbone("swiglu", 176, "rms"))
        with self.assertRaises(ValueError):
            PPOBackbone("swiglu").build(4, (32, 16), nn.Mish)
        with self.assertRaises(ValueError):
            PPOBackbone("residual", 0).build(4, (16, 16), nn.Mish)
