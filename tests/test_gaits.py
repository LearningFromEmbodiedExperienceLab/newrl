import unittest
from dataclasses import replace

import torch

from newrl.core.env import StatefulEnvironment
from newrl.utils.config import dump, load
from newrl.tasks.locomotion.configs import A2LocoGait, SpotLocoGait
from newrl.tasks.locomotion.gaits import GAITS, GaitClock, PATTERNS


class GaitClockTests(unittest.TestCase):
    def test_presets(self):
        for factory in (A2LocoGait, SpotLocoGait):
            task = factory()
            self.assertEqual(dump(task), dump(load(dump(task))))
            with self.assertRaises(ValueError):
                replace(task.mdp, fixed_gait="invalid")
            with self.assertRaises(ValueError):
                replace(task.mdp, transition_steps=task.mdp.gait_steps)

    def test_mirror(self):
        phase = torch.rand(20, 4)
        state = dict(leg_phase=phase, cadence_duty=torch.rand(20, 2))
        clock = GaitClock()
        mirrored = clock.symmetry_transform(None)(clock(None, state))
        state["leg_phase"] = phase[:, [1, 0, 3, 2]]
        torch.testing.assert_close(mirrored, clock(None, state))

    def test_speed_limits_and_direction(self):
        mdp = A2LocoGait().mdp
        limits = torch.tensor(mdp.forward_limits)[:, None]
        raw = torch.tensor([[mdp.vx[1], -.25, .55]]).expand(4, 3)
        command = mdp._directional_twist(raw, limits)
        torch.testing.assert_close(command[:, :1], limits)
        torch.testing.assert_close(command[:, 1:] * limits, raw[:, 1:] * 1.1)
        fixed = replace(mdp, vx=(2., 2.))
        self.assertTrue(torch.equal(fixed._directional_twist(raw, limits), raw))

    def test_transitions(self):
        for factory in (A2LocoGait, SpotLocoGait):
            mdp = factory().mdp
            mdp._patterns = torch.tensor(PATTERNS)
            mdp._limits = torch.tensor(mdp.forward_limits)
            mdp._patterns[:, 4] *= mdp.cadence_scale
            mdp._dt = .02
            state = mdp.initial_state(256, 12, "cpu")
            state["episode_step"].fill_(mdp.gait_steps)
            state["gait_id"][:, 0] = torch.arange(256) % len(GAITS)
            state["command_steps_left"].fill_(mdp.hold_steps)
            state["sampled_twist"][:, 0] = mdp.vx[1]
            start = state["gait_id"].clone()
            mdp._advance_task_state(None, state)
            end = state["gait_id"]
            self.assertTrue((end != start).all())
            self.assertEqual(len(torch.unique(start * len(GAITS) + end)), 12)
            for step in range(mdp.transition_steps + 1):
                if step in (0, mdp.transition_steps):
                    pattern = mdp._patterns[(start if step == 0 else end)[:, 0]]
                    torch.testing.assert_close(state["cadence_duty"], pattern[:, 4:])
                    torch.testing.assert_close(state["velocity_command"][:, :1],
                                               mdp._limits[start if step == 0 else end])
                    expected = state["cycle"] - pattern[:, :4]
                    error = state["leg_phase"] - expected
                    torch.testing.assert_close(error, error.round())
                phase = state["leg_phase"]
                state["episode_step"] += 1
                previous = state["velocity_command"]
                extra = mdp._advance_task_state(None, state)
                torch.testing.assert_close(previous, extra["velocity_command"])
                self.assertLess(float((previous - state["velocity_command"]).abs().max()), .05)
                delta = (state["leg_phase"] - phase) % 1
                self.assertTrue(((delta > 0) & (delta < .06)).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_selective_reset_and_replay(self):
        for factory in (A2LocoGait, SpotLocoGait):
            task = replace(factory(), num_envs=8, compile_mdp=False, graph_capture=False)
            env = StatefulEnvironment(task)
            env.reset()
            mdp = env.mdp
            state = env.mdp_state
            ids = torch.tensor([0, 2], device=state.device)
            a, _ = mdp.prepare_reset(state, ids)
            b, _ = mdp.prepare_reset(state, ids)
            for key in mdp.replay_fields:
                torch.testing.assert_close(a[key], b[key])
                torch.testing.assert_close(a[key][1::2], state[key][1::2])
            self.assertTrue((a["gait_rng"][ids] != state["gait_rng"][ids]).all())
            mdp.fixed_gait = "trot"
            fixed, _ = mdp.prepare_reset(state, slice(None))
            self.assertTrue((fixed["gait_id"] == GAITS.index("trot")).all())
