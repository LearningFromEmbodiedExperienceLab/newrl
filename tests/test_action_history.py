"""Multi-step action history: buffer depth, ordering, resets, PreviousAction and ActionRate orders."""
import unittest
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from newrl.core.mdp import MDP, ObservationGroup, RewardGroup
from newrl.mdp.observations import PreviousAction
from newrl.mdp.rewards import ActionRate
from newrl.utils.symmetry import SymmetryTransform


def scene():
    return SimpleNamespace(entities={}, actions=SimpleNamespace(dim=2),
                           action_symmetry_transform=lambda: SymmetryTransform([1, 0], [1, 1]))


def bind(observations=None, rewards=None):
    mdp = MDP(observations=observations or {}, rewards=rewards or {})
    return mdp._initialize(scene())


class ActionHistoryTests(unittest.TestCase):
    def test_buffer_depth_is_the_largest_request(self):
        self.assertEqual(bind().initial_state(2, 2, "cpu")["action_history"].shape, (2, 1, 2))
        mdp = bind({"policy": ObservationGroup({"a": PreviousAction(steps=3)})},
                   {"r": RewardGroup({"rate": ActionRate(1.0, order=2)})})
        self.assertEqual(mdp.initial_state(2, 2, "cpu")["action_history"].shape, (2, 3, 2))
        self.assertIn("action_history", mdp.replay_fields)
        with self.assertRaises(ValueError):
            PreviousAction(steps=0)
        with self.assertRaises(ValueError):
            ActionRate(1.0, order=3)

    def test_previous_actions_are_oldest_first_and_reset_per_world(self):
        term = PreviousAction(steps=3)
        mdp = bind({"policy": ObservationGroup({"a": term})})
        self.assertEqual(mdp.observations["policy"].terms[0][1].shape, (3, 2))
        self.assertEqual(PreviousAction()._initialize(scene()).shape, (1, 2))
        state, _ = mdp.prepare_reset(mdp.initial_state(2, 2, "cpu"), slice(None))
        physical = TensorDict({}, [2])
        for value in (1.0, 2.0, 3.0, 4.0):
            state, result = mdp.step(physical, state, torch.full((2, 2), value))
        observed = result["observation", "policy"].reshape(2, 3, 2)
        torch.testing.assert_close(observed[:, :, 0], torch.tensor([[2., 3., 4.]] * 2))  # oldest first
        reset, _ = mdp.prepare_reset(state, torch.tensor([1]))
        torch.testing.assert_close(reset["action_history"][1], torch.zeros(3, 2))
        torch.testing.assert_close(reset["action_history"][0], state["action_history"][0])

    def test_action_rate_orders_and_mirroring(self):
        history = torch.tensor([[[1., 0.], [3., 1.]]])  # a[-2], a[-1]
        state = TensorDict({"action_history": history, "action": torch.tensor([[6., 1.]])}, [1])
        physical = TensorDict({}, [1])
        torch.testing.assert_close(ActionRate(1.0)(physical, state), torch.tensor([[-9.]]))  # (6-3)^2
        # Second difference 6 - 2*3 + 1 = 1, and 1 - 2*1 + 0 = -1.
        torch.testing.assert_close(ActionRate(1.0, order=2)(physical, state), torch.tensor([[-2.]]))
        mirror = PreviousAction(steps=2)._initialize(scene()).symmetry_transform(scene())
        torch.testing.assert_close(mirror(torch.tensor([[1., 2., 3., 4.]])), torch.tensor([[2., 1., 4., 3.]]))


if __name__ == "__main__":
    unittest.main()
