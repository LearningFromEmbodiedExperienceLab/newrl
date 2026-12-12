"""Explicit observation memory, temporal ordering, replay and reset semantics."""

from dataclasses import replace
import unittest
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from newrl.core.mdp import MDP, ObservationGroup
from newrl.core.mdp import History
from newrl.mdp.observations import JointPosition, JointVelocity, previous_action


class ObservationHistoryTests(unittest.TestCase):
    def build(self, steps=3):
        robot = SimpleNamespace(joint_q_indices=torch.zeros(2, 2, dtype=torch.long),
                                joint_qd_indices=torch.zeros(2, 2, dtype=torch.long),
                                model_parameters={}, body_names=())
        scene = SimpleNamespace(entities={"robot": robot})
        source = MDP(observations={"policy": ObservationGroup({
            "q": History(JointPosition("robot"), steps=steps)})})
        mdp = source._initialize(scene)
        self.assertEqual(source.replay_fields, mdp.replay_fields)
        return mdp

    def test_order_reset_purity_and_gradients(self):
        for steps in (1, 3):
            mdp = self.build(steps)
            key = mdp.replay_fields[-1]
            term = mdp.observations["policy"].terms[0][1]
            self.assertEqual(term.shape, torch.Size((steps, 2)))
            state = mdp.initial_state(2, 2, "cpu")
            initial_sample = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
            physical = TensorDict({"robot": {"joint_pos": initial_sample}}, [2])
            state, _ = mdp.prepare_reset(state, slice(None))
            state = mdp.finalize_reset(physical, state, slice(None))
            expected = initial_sample[:, None].expand(-1, steps, -1)
            torch.testing.assert_close(state[key], expected)
            state_before = state.clone()
            for _ in range(2):
                torch.testing.assert_close(mdp.compute_observation(physical, state)["policy"], expected.flatten(1))
            torch.testing.assert_close(state, state_before)
            sample = torch.tensor([[5., 6.], [7., 8.]], requires_grad=True)
            successor = TensorDict({"robot": {"joint_pos": sample}}, [2])
            next_state, result = mdp.step(successor, state, torch.zeros(2, 2))
            expected = torch.cat((expected[:, 1:], sample[:, None]), 1)
            torch.testing.assert_close(result["observation", "policy"], expected.flatten(1))
            torch.testing.assert_close(state, state_before)
            restored = mdp.restore_replay_state(next_state.select(*mdp.replay_fields))
            torch.testing.assert_close(mdp.compute_observation(successor, restored), result["observation"])
            next_state[key].sum().backward()
            torch.testing.assert_close(sample.grad, torch.ones_like(sample))
            torch.testing.assert_close(initial_sample.grad, torch.full_like(initial_sample, steps - 1))
            reset, _ = mdp.prepare_reset(next_state, torch.tensor([0]))
            reset = mdp.finalize_reset(physical, reset, torch.tensor([0]))
            torch.testing.assert_close(reset[key][0], initial_sample[0].expand(steps, -1))
            torch.testing.assert_close(reset[1], next_state[1])

    def test_symmetry_and_multidimensional_batch(self):
        from newrl.utils.symmetry import SymmetryTransform
        from dataclasses import dataclass
        @dataclass(frozen=True)
        class Reader:
            shape = torch.Size((2,))
            physical_fields = frozenset({("robot", "joint_pos")})
            def __call__(self, physical, memory):
                return physical["robot", "joint_pos"]
            def symmetry_transform(self, scene):
                return SymmetryTransform([1, 0], [-1, -1])
        mdp = MDP(observations={"policy": ObservationGroup({"q": History(Reader(), 3)})})._initialize(None)
        term = mdp.observations["policy"].terms[0][1]
        key = mdp.replay_fields[-1]
        state = mdp.initial_state(2, 2, "cpu").unsqueeze(1).expand(2, 4).clone()
        values = torch.randn(2, 4, 2)
        physical = TensorDict({"robot": {"joint_pos": values}}, [2, 4])
        next_state, result = mdp.step(physical, state, torch.zeros(2, 4, 2))
        self.assertEqual(next_state[key].shape, (2, 4, 3, 2))
        mirrored = term.symmetry_transform(None)(result["observation", "policy"])
        torch.testing.assert_close(mirrored.unflatten(-1, (3, 2)), -next_state[key].flip(-1))

    def test_config_roundtrip(self):
        from newrl.utils.config import dump, load
        term = History(JointVelocity("robot", joint_names=".*"), 4)
        restored = load(dump(term))
        self.assertEqual(term, restored)
        self.assertIsInstance(restored.term, JointVelocity)

    def test_rejects_invalid_history_sources(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            History(JointPosition("robot"), 0)
        with self.assertRaisesRegex(ValueError, "physical fields"):
            History(previous_action, 2)
        with self.assertRaisesRegex(ValueError, "without task history"):
            History(History(JointPosition("robot"), 2), 2)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_environment_checkpoint_replay_and_partial_reset(self):
        from newrl.tasks.locomotion.configs import AS2WLocoFlat
        from newrl.core.env import StatefulEnvironment, StatelessEnvironment
        cfg = replace(AS2WLocoFlat(), num_envs=2, graph_capture=True, substeps=3, deterministic=True)
        cfg.mdp.observations["history"] = ObservationGroup({
            "q": History(JointPosition("robot"), 3),
            "v": History(JointVelocity("robot"), 2)})
        live, branch = StatefulEnvironment(cfg), StatelessEnvironment(cfg)
        output = live.reset()
        sim, memory = live.snapshot()
        original = (sim.clone(), memory.clone())
        for key, term in live.mdp._observation_history.items():
            torch.testing.assert_close(memory[key], memory[key][:, -1:].expand(-1, term.steps, -1))
        torch.testing.assert_close(output["observation", "history"],
                                   torch.cat([memory[key].flatten(1) for key in live.mdp._observation_history], -1))
        for _ in range(4):
            inputs = TensorDict({"action": torch.randn(2, live.action_dim, device=live.device) * .1}, [2])
            expected = live.step_(inputs)["next"]
            sim, memory, actual = branch.step(sim, memory, inputs)
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
        _, replay_memory, replay = branch.step(*original, inputs)
        _, replay_memory2, replay2 = branch.step(*original, inputs)
        torch.testing.assert_close(replay, replay2)
        torch.testing.assert_close(replay_memory, replay_memory2)
        before = memory.clone()
        ids = torch.tensor([0], device=live.device)
        sim, memory, actual = branch.reset(sim, memory, env_ids=ids)
        torch.testing.assert_close(memory[1], before[1])
        for key, term in branch.mdp._observation_history.items():
            torch.testing.assert_close(memory[key][0], memory[key][0, -1:].expand(term.steps, -1))
