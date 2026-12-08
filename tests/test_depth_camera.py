"""Verify camera refresh history across selective resets and replay."""

import unittest
from dataclasses import replace
from math import pi

import torch
from tensordict import TensorDict

from newrl.tasks.locomotion import AS2WLocoFlat
from newrl.env import StatelessEnvironment
from newrl.mdp.base import ObservationGroup
from newrl.mdp.observations import DepthCameraObservation
from newrl.sensors import DepthCameraConfig
from newrl.sensors.camera import camera_refresh_mask
from tests.helpers import assert_sensor_refresh_cycle, zero_action


class CameraClockTests(unittest.TestCase):
    def test_twenty_hz_at_fifty_control_steps_per_second(self):
        phase = torch.full((2,), 5)
        captures = [[], []]
        for step in range(1, 51):
            due = camera_refresh_mask(phase, 5, tick=2, reset=False, reset_mask=None)
            for world in range(2):
                if due[world]:
                    captures[world].append(step)
            if step == 2:
                camera_refresh_mask(phase, 5, tick=2, reset=True, reset_mask=torch.tensor([False, True]))
        self.assertEqual(captures[0], [v for k in range(0, 50, 5) for v in (k + 3, k + 5)])
        self.assertEqual(captures[1], [v + 2 for v in captures[0] if v + 2 <= 50])


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class DepthCameraTests(unittest.TestCase):
    def test_refresh_schedule_survives_partial_reset_and_replay(self):
        config = replace(AS2WLocoFlat(sphere_wheels=True), num_envs=2,
                     output_physical_fields=(
                ("front", "depth"), ("front", "valid"),
                ("short_range", "depth"), ("short_range", "valid"),
            ))
        config.sensors["front"] = DepthCameraConfig(
            width=8, height=6, pos=(1.5, 0.0, 0.3),
            rpy=(0.0, pi / 2, 0.0), update_every=3,
        )
        config.sensors["short_range"] = replace(config.sensors["front"], max_depth=0.1)
        config.mdp.observations["depth"] = ObservationGroup(
            {"front": DepthCameraObservation("front")}
        )
        env = StatelessEnvironment(config)
        depth_key = ("physical_state", "front", "depth")
        initial = assert_sensor_refresh_cycle(self, env, depth_key, zero_action(env))
        self.assertEqual(initial[depth_key].dtype, torch.float16)
        self.assertEqual(initial["observation", "depth"].dtype, torch.float16)
        self.assertTrue(initial["physical_state", "front", "valid"].all().item())
        # The short-range camera sees nothing within its depth limit.
        self.assertFalse(initial["physical_state", "short_range", "valid"].any().item())
        self.assertFalse(initial["physical_state", "short_range", "depth"].any().item())
