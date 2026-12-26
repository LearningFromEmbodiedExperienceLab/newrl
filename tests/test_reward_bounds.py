import math
import unittest
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from newrl.algos.common.support import ValueSupport, clipped_mass
from newrl.algos.sac import SAC, SACConfig
from newrl.core.mdp import PaymentGuard, PotentialBounds, RewardBounds, RewardBoundsError, RewardGroup
from newrl.mdp.rewards import Survival
from newrl.tasks.maneuver.configs import G1JumpTurn
from newrl.tasks.maneuver.mdp import ManeuverComponent, ManeuverGoal


def _group(*bounds):
    return RewardGroup({str(i): SimpleNamespace(bounds=b) for i, b in enumerate(bounds)})


class RewardBoundsTests(unittest.TestCase):
    def test_discounted_bounds_match_the_best_payment_schedule(self):
        gamma = 0.9
        for count in (None, 1, 3):
            for interval in (1, 4):
                with self.subTest(count=count, interval=interval):
                    steps = range(0, 2000 if count is None else count * interval, interval)
                    expected = 5.0 * sum(gamma**step for step in steps)
                    low, high = RewardBounds(-10.0, 5.0, count, interval).discounted(gamma)
                    self.assertAlmostEqual(high, expected)
                    self.assertAlmostEqual(low, -2 * expected)
        self.assertEqual(RewardBounds(-math.inf, 0.0, 1).discounted(gamma), (-math.inf, 0.0))
        # Zero, the value after termination, is always contained.
        self.assertEqual(RewardBounds(1.0, 1.0).discounted(0.5), (0.0, 2.0))

    def test_group_offsets_only_terms_paid_together(self):
        group = _group(RewardBounds(1.0, 1.0), RewardBounds(-3.0, 0.0), RewardBounds(0.0, 10.0, max_payments=1))
        low, high = group.discounted_bounds(0.5)
        self.assertAlmostEqual(low, -4.0)
        self.assertAlmostEqual(high, 12.0)
        self.assertEqual(group.step_bounds, (-2.0, 11.0))

    def test_potential_bounds_cover_random_trajectories_and_reject_another_discount(self):
        torch.manual_seed(0)
        gamma, bounds = 0.9, PotentialBounds(-1.0, 2.0, 0.9)
        potential = torch.rand(512, 60, dtype=torch.double) * 3 - 1
        potential[::2, -1] = 0.0
        reward = gamma * potential[:, 1:] - potential[:, :-1]
        low, high = bounds.discounted(gamma)
        returns = (reward * gamma ** torch.arange(59, dtype=torch.double)).sum(-1)
        self.assertTrue(bool(((returns >= low) & (returns <= high)).all()))
        self.assertTrue(bool(((reward >= bounds.step[0]) & (reward <= bounds.step[1])).all()))
        with self.assertRaisesRegex(ValueError, "must|match"):
            bounds.discounted(0.95)

    def test_invalid_declarations(self):
        for arguments in ((1.0, 0.0), (math.nan, 1.0), (0.0, 1.0, 0), (0.0, 1.0, None, 0)):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                RewardBounds(*arguments)
        with self.assertRaisesRegex(ValueError, "contain zero"):
            PotentialBounds(0.5, 1.0, 0.9)

    def test_jump_turn_declares_one_payment(self):
        mdp = G1JumpTurn().mdp
        low, high = mdp.rewards["task"].discounted_bounds(0.99)
        self.assertEqual((low, high), (0.0, 150.0 * (1 - 0.99) / (1 - 0.99)))
        goal = ManeuverGoal()
        self.assertEqual(ManeuverComponent(goal, weight=2.0).bounds, RewardBounds(0.0, 2.0, max_payments=1))
        self.assertEqual(ManeuverComponent(goal, weight=2.0, discount=0.99).bounds, PotentialBounds(0.0, 2.0, 0.99))


class PaymentGuardTests(unittest.TestCase):
    def setUp(self):
        self.rewards = {"dense": RewardGroup({"alive": Survival(1.0)}),
                        "event": _group(RewardBounds(0.0, 5.0, max_payments=2, min_interval=3))}
        self.guard = PaymentGuard(self.rewards, 2, torch.device("cpu"))
        self.step = torch.zeros(2, 1, dtype=torch.long)

    def pay(self, *event, done=(False, False), alive=1.0):
        self.step += 1
        done = torch.tensor(done).unsqueeze(-1)
        self.guard.check(TensorDict({
            "reward": {"dense": torch.full((2, 1), alive), "event": torch.tensor(event).unsqueeze(-1)},
            "mdp_state": {"episode_step": self.step.clone()}, "done": done,
        }, batch_size=[2]))
        self.step[done] = 0

    def test_declared_schedules_pass_across_resets(self):
        self.pay(5.0, 0.0)
        self.pay(0.0, 0.0)
        self.pay(0.0, 0.0)
        self.pay(5.0, 0.0, done=(True, False))
        # World 0 restarted, so it may pay at once; world 1 has not paid yet.
        self.pay(5.0, 5.0)

    def test_a_third_payment_raises(self):
        for amounts in ((5.0, 0.0), (0.0, 0.0), (0.0, 0.0), (5.0, 0.0), (0.0, 0.0), (0.0, 0.0)):
            self.pay(*amounts)
        with self.assertRaisesRegex(RewardBoundsError, "event/0: payment count in 1 worlds; world 0"):
            self.pay(5.0, 0.0)

    def test_an_early_payment_raises(self):
        self.pay(0.0, 5.0)
        self.pay(0.0, 0.0)
        with self.assertRaisesRegex(RewardBoundsError, "payment interval in 1 worlds; world 1"):
            self.pay(0.0, 5.0)

    def test_an_amount_outside_the_bounds_raises(self):
        with self.assertRaisesRegex(RewardBoundsError, "dense/alive: amount in 2 worlds"):
            self.pay(0.0, 0.0, alive=1.1)

    def test_a_restored_world_starts_a_new_count(self):
        self.pay(5.0, 0.0)
        self.guard.forget(torch.tensor([0]))
        self.pay(5.0, 0.0)


class SupportMetricsTests(unittest.TestCase):
    def test_clipped_mass_counts_probability_beyond_each_end(self):
        support = torch.tensor([[0.0, 1.0, 2.0]])
        locations = torch.tensor([[[-1.0, 1.0, 3.0]], [[0.0, 1.0, 2.0]]])
        probabilities = torch.tensor([[[0.2, 0.5, 0.3]], [[0.2, 0.5, 0.3]]])
        torch.testing.assert_close(clipped_mass(locations, probabilities, support),
                                   torch.tensor([[[0.2, 0.3]], [[0.0, 0.0]]]))

    def test_atoms_measure_the_resolution_values_use(self):
        support = ValueSupport([(0.0, 1.0), (0.0, 1.0)], 11, margin=0.0, quantile=0.01, expand_rate=0.5,
                               shrink_rate=0.01, initial_span=1.0)
        logits = torch.zeros(4, 2, 2, 11)
        logits[:, :, 1, 3] = 100.0
        metrics = support.metrics(("wide", "narrow"), torch.tensor([[0.0, 0.1], [0.3, 0.0]]), logits)
        torch.testing.assert_close(metrics["critic/atoms/wide"], torch.tensor(11.0))
        torch.testing.assert_close(metrics["critic/atoms/narrow"], torch.tensor(1.0))
        torch.testing.assert_close(metrics["critic/support_clip"], torch.tensor(0.3))
        torch.testing.assert_close(metrics["critic/clip_high/wide"], torch.tensor(0.1))

    def test_a_single_payment_fills_the_critic_support(self):
        cfg = SACConfig(actor_hidden=(8,), critic_hidden=(8,), policy_obs_keys=("obs",), critic_obs_keys=("obs",))
        bounds = G1JumpTurn().mdp.rewards["task"].discounted_bounds(cfg.gamma)
        learner = SAC(cfg, 1, 1, 1, ("task",), 1, return_bounds=(bounds,))
        torch.testing.assert_close(learner.value_support.edges()[0], torch.tensor([-0.03, 1.53]))


if __name__ == "__main__":
    unittest.main()
