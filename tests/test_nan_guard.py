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
    PendingChecks,
    any_nonfinite,
    check_finite,
    check_metrics_finite,
    check_module_finite,
    floating_leaves,
    nonfinite_rows,
)


class FakeEnv:
    def __init__(self, nan_guard: bool) -> None:
        self.nan_guard = nan_guard
        self.guard_delay = 0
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
        found = nonfinite_rows(floating_leaves(data))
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

    def test_flag_is_exact(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            for bad in (math.nan, math.inf, -math.inf):
                for index in (0, 500, 999):
                    leaves = {"a": torch.ones(8, device=device), "b": torch.zeros(1000, device=device)}
                    self.assertFalse(bool(any_nonfinite(leaves)))
                    leaves["b"][index] = bad
                    self.assertTrue(bool(any_nonfinite(leaves)), (device, bad, index))
            # The sum of squares overflows here, but every value is finite.
            self.assertFalse(bool(any_nonfinite({"a": torch.full((8,), 1e30, device=device)})))

    def test_deferred_failure_names_its_step_and_first_check(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            pending = PendingChecks(2)
            row = {"x": torch.zeros(3, 1, device=device)}
            with self.assertRaisesRegex(NonFiniteError, r"first[\s\S]*x: 1 rows \[2\]") as caught:
                for step in range(6):
                    value = row["x"].clone()
                    if step == 1:
                        value[2] = math.nan
                    check_finite(TensorDict({"x": value}, [3]), "first", pending=pending)
                    check_finite(TensorDict({"x": value}, [3]), "second", pending=pending)
                    pending.commit()
                    self.assertLessEqual(step, 3)
            self.assertIn("Collection step 1;", caught.exception.__notes__[0])

    def test_overwritten_tensors_still_stop_the_run(self):
        pending, value = PendingChecks(4), torch.full((3, 1), math.nan)
        check_finite(TensorDict({"x": value}, [3]), "test", pending=pending)
        value.zero_()
        with self.assertRaisesRegex(RuntimeError, "nan_guard_delay=0"):
            pending.flush()

    def test_deferred_collection_raises_before_returning(self):
        carry = TensorDict({"observation": {"obs": torch.zeros(3, 2)}, "mdp_state": {"episode_step": torch.zeros(3, 1, dtype=torch.long)}}, [3])
        env = FakeEnv(nan_guard=True)
        env.guard_delay = 4
        with self.assertRaisesRegex(NonFiniteError, r"policy output[\s\S]*action_log_prob: 1 rows \[1\]"):
            collect_rollout(env, NaNPolicy(), 1, carry, EpisodeStats())
        self.assertIsNone(env.pending_checks)

        # A later crash caused by the bad value reports the value, not the crash.
        class Crash(NaNPolicy):
            def record(self, transition):
                raise KeyError("downstream")

        with self.assertRaisesRegex(NonFiniteError, "policy output"):
            collect_rollout(env, Crash(), 1, carry, EpisodeStats())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_deferred_environment_failures(self):
        from newrl.collision import NewtonCollisionConfig
        from newrl.core.env import SolverCapacityError, StatefulEnvironment
        from newrl.solver_adapters import SteelSimConfig
        from newrl.tasks.locomotion.configs import AnymalLocoFlat

        class Policy:
            def __init__(self, env, bad_step=None):
                self.env, self.bad_step, self.step = env, bad_step, 0

            def act(self, tensordict):
                action = torch.zeros(4, self.env.action_dim, device=self.env.device)
                if self.step == self.bad_step:
                    action[3, 0] = math.nan
                self.step += 1
                tensordict["action"] = action
                return tensordict

            def record(self, transition):
                pass

        env = StatefulEnvironment(replace(AnymalLocoFlat(), num_envs=4))
        env.guard_delay = 4
        carry, _ = collect_rollout(env, Policy(env), 12, env.reset(), EpisodeStats())
        with self.assertRaisesRegex(NonFiniteError, r"policy output[\s\S]*action: 1 rows \[3\]") as caught:
            collect_rollout(env, Policy(env, bad_step=5), 32, carry, EpisodeStats())
        self.assertIn("Collection step 5;", caught.exception.__notes__[0])

        env.reset()
        mdp_step, calls = env._mdp_transition, []

        def corrupt(*args):
            state, result = mdp_step(*args)
            calls.append(None)
            if len(calls) == 3:
                result["observation", "proprio"][1, 0] = math.inf
            return state, result

        env._mdp_transition = corrupt
        with self.assertRaisesRegex(
            NonFiniteError, r"environment step[\s\S]*proprio: 1 rows \[1\][\s\S]*World 1 action[\s\S]*World 1 joint_qd"
        ) as caught:
            collect_rollout(env, Policy(env), 32, env.reset(), EpisodeStats())
        self.assertIn("Collection step 2;", caught.exception.__notes__[0])

        env = StatefulEnvironment(replace(
            AnymalLocoFlat(), num_envs=4, collision=NewtonCollisionConfig(),
            solver=SteelSimConfig(articulation_constraint_max=1),
        ))
        env.guard_delay = 4
        with self.assertRaisesRegex(SolverCapacityError, "articulation_constraint_max"):
            collect_rollout(env, Policy(env), 32, env.reset(), EpisodeStats())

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
