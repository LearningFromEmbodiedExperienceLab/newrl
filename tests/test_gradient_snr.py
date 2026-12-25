import unittest

import torch
from torch import nn

from newrl.algos.common.gradient_snr import GradientSNR


class GradientSNRTests(unittest.TestCase):
    def test_matches_stacked_gradients_across_epochs(self):
        layer = nn.Linear(3, 2)
        monitor = GradientSNR(4, actor=(layer,))
        for _ in range(2):
            monitor.reset()
            rows = []
            for _ in range(4):
                for p in layer.parameters():
                    p.grad = torch.randn_like(p)
                row = torch.cat([p.grad.flatten() for p in layer.parameters()])
                monitor.record()
                rows.append(row)
                torch.testing.assert_close(torch.cat([p.grad.flatten() for p in layer.parameters()]), row)
            grads = torch.stack(rows)
            expected = grads.mean(0).norm() / grads.var(0).sum().sqrt()
            torch.testing.assert_close(monitor.metrics()["actor/grad_snr"], expected)

    def test_opposed_gradients_and_single_minibatch(self):
        layer = nn.Linear(2, 1, bias=False)
        monitor = GradientSNR(2, trunk=(layer,))
        monitor.reset()
        layer.weight.grad = torch.ones_like(layer.weight)
        monitor.record()
        layer.weight.grad.neg_()
        monitor.record()
        self.assertEqual(monitor.metrics()["trunk/grad_snr"].item(), 0.)
        single = GradientSNR(1, actor=(layer,))
        single.reset()
        single.record()
        self.assertEqual(single.metrics(), {})
