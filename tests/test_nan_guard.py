"""Fail-fast NaN guard at policy, environment and update boundaries."""

from dataclasses import replace
import math
import unittest

import torch
from torch import nn
from tensordict import TensorDict

from newrl.algos.rollout import EpisodeStats, collect_rollout
from newrl.utils.nan_guard import (
    NonFiniteError,
    check_finite,
    check_metrics_finite,
    check_module_finite,
    nonfinite_rows,
)


class FakeEnv:
    def __init__(self, nan_guard: bool) -> None:
        self.nan_guard = nan_guard
        self.steps = 0
        from types import SimpleNamespace
        self.mdp = SimpleNamespace(rewards={"task": SimpleNamespace(keys=("task",))})

    def step_(self, decision: TensorDict) -> TensorDict:
        self.steps += 1
        decision["next"] = TensorDict({
            "observation": {"obs": torch.zeros(3, 2)},
            "mdp_state": {"episode_step": torch.zeros(3, 1, dtype=torch.long)},
            "reward": {"task": torch.zeros(3, 1)},
            "terminated": torch.zeros(3, 1, dtype=torch.bool),
            "truncated": torch.zeros(3, 1, dtype=torch.bool),
            "done": torch.zeros(3, 1, dtype=torch.bool),
        }, [3])
        return decision


class NaNPolicy:
    def __init__(self) -> None:
        self.recorded = 0

    def act(self, tensordict: TensorDict) -> TensorDict:
        tensordict["action"] = torch.zeros(3, 2)
        log_prob = torch.zeros(3, 1)
        log_prob[1] = math.nan
        tensordict["action_log_prob"] = log_prob
        return tensordict

    def record(self, transition: TensorDict) -> None:
        self.recorded += 1
        self.last = transition


class NaNGuardTests(unittest.TestCase):
    def test_reports_keys_and_rows(self):
        data = TensorDict({
            "a": torch.zeros(4, 2),
            "nested": {"b": torch.tensor([[0.], [math.inf], [0.], [math.nan]])},
            "count": torch.zeros(4, 1, dtype=torch.long),
            "flag": torch.zeros(4, 1, dtype=torch.bool),
        }, [4])
        check_finite(data.exclude("nested"), "test")
        found = nonfinite_rows(data)
        self.assertEqual(list(found), ["nested/b"])
        self.assertEqual(found["nested/b"].tolist(), [1, 3])
        with self.assertRaisesRegex(NonFiniteError, r"nested/b: 2 rows \[1, 3\]"):
            check_finite(data, "test boundary")

    def test_module_and_metric_checks(self):
        module = nn.Linear(2, 2)
        module.register_buffer("stat", torch.zeros(2))
        check_module_finite(module, "update")
        module.stat[0] = math.nan
        with self.assertRaisesRegex(NonFiniteError, "stat"):
            check_module_finite(module, "update")
        check_metrics_finite({"loss": 1.0}, "update")
        with self.assertRaisesRegex(NonFiniteError, "loss"):
            check_metrics_finite({"loss": math.inf}, "update")

    def test_collector_rejects_policy_output_before_step_and_record(self):
        carry = TensorDict({"observation": {"obs": torch.zeros(3, 2)}, "mdp_state": {"episode_step": torch.zeros(3, 1, dtype=torch.long)}}, [3])
        env, policy = FakeEnv(nan_guard=True), NaNPolicy()
        with self.assertRaisesRegex(NonFiniteError, r"policy output[\s\S]*action_log_prob: 1 rows \[1\]"):
            collect_rollout(env, policy, 2, carry, EpisodeStats())
        self.assertEqual((env.steps, policy.recorded), (0, 0))
        env, policy = FakeEnv(nan_guard=False), NaNPolicy()
        _, _ = collect_rollout(env, policy, 2, carry, EpisodeStats())
        self.assertTrue(policy.last["action_log_prob"].isnan().any())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_environment_rejects_actions_and_outputs(self):
        from newrl.tasks.locomotion.configs import AS2WLocoFlat
        from newrl.core.env import StatefulEnvironment

        env = StatefulEnvironment(replace(AS2WLocoFlat(), num_envs=2, graph_capture=False))
        env.reset()
        action = torch.zeros(2, env.action_dim, device=env.device)
        env.step_(TensorDict({"action": action}, [2]))["next"]
        action[1, 0] = math.nan
        with self.assertRaisesRegex(NonFiniteError, r"environment step[\s\S]*action: 1 rows \[1\]"):
            env.step_(TensorDict({"action": action}, [2]))["next"]

        env = StatefulEnvironment(replace(AS2WLocoFlat(), num_envs=2, graph_capture=False))
        env.reset()
        # The environment binds the MDP step once, so patch what it actually calls.
        mdp_step = env._mdp_transition

        def corrupt(*args):
            state, result = mdp_step(*args)
            result["observation", "proprio"][0, 0] = math.inf
            return state, result

        env._mdp_transition = corrupt
        with self.assertRaisesRegex(NonFiniteError, r"next/observation/proprio: 1 rows \[0\][\s\S]*max \|action\|"):
            env.step_(TensorDict({"action": torch.zeros(2, env.action_dim, device=env.device)}, [2]))["next"]

        unguarded = StatefulEnvironment(replace(AS2WLocoFlat(), num_envs=2, graph_capture=False), nan_guard=False)
        unguarded.reset()
        action = torch.full((2, unguarded.action_dim), math.nan, device=unguarded.device)
        unguarded.step_(TensorDict({"action": action}, [2]))["next"]


if __name__ == "__main__":
    unittest.main()
