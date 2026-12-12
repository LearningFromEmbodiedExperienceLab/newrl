"""Verify camera outputs and refresh history across selective resets and replay."""

import unittest
from dataclasses import replace
from math import pi

import torch
from tensordict import TensorDict

from newrl.tasks.locomotion.configs import AS2WLocoFlat
from newrl.core.env import StatelessEnvironment
from newrl.core.mdp import ObservationGroup
from newrl.mdp.observations import DepthCameraObservation, RGBCameraObservation
from newrl.sensors import CameraConfig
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
class CameraTests(unittest.TestCase):
    def test_refresh_schedule_survives_partial_reset_and_replay(self):
        config = replace(AS2WLocoFlat(sphere_wheels=True), num_envs=2,
                     output_physical_fields=(
                ("front", "depth"), ("front", "valid"),
                ("short_range", "depth"), ("short_range", "valid"),
                ("front", "frame_index"),
            ))
        config.sensors["front"] = CameraConfig(
            width=8, height=6, pos=(1.5, 0.0, 0.3),
            rpy=(0.0, pi / 2, 0.0), update_every=3, outputs=("depth",),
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

    def test_rgb_and_depth_share_one_capture(self):
        """One camera emits both images, and ``frame_index`` counts its captures.

        The index is what lets a reader store one copy of each frame: it holds
        still between captures and steps once when the images change.
        """
        config = replace(AS2WLocoFlat(sphere_wheels=True), num_envs=2,
                         output_physical_fields=(
                             ("front", "rgb"), ("front", "depth"), ("front", "frame_index"),
                         ))
        config.sensors["front"] = CameraConfig(
            width=8, height=6, pos=(1.5, 0.0, 0.3), rpy=(0.0, pi / 2, 0.0),
            update_every=3, outputs=("rgb", "depth"),
        )
        config.mdp.observations["vision"] = ObservationGroup({"front": RGBCameraObservation("front")})
        env = StatelessEnvironment(config)
        sim, mdp, initial = env.reset()
        rgb = initial["physical_state", "front", "rgb"]
        self.assertEqual(rgb.dtype, torch.uint8)
        self.assertEqual(rgb.shape, torch.Size((2, 6, 8, 3)))
        self.assertEqual(initial["observation", "vision"].shape, torch.Size((2, 3, 6, 8)))
        self.assertTrue(rgb.any().item(), "the camera rendered an empty image")
        # Both images come from the same trace, so a wheel in view is near in
        # depth and lit in colour at the same pixels.
        self.assertTrue((initial["physical_state", "front", "depth"] > 0).any().item())

        index = initial["physical_state", "front", "frame_index"]
        self.assertEqual(index.shape, torch.Size((2, 1)))
        inputs = zero_action(env)
        sim, mdp, held = env.step(sim, mdp, inputs)
        torch.testing.assert_close(held["physical_state", "front", "frame_index"], index, atol=0, rtol=0)
        torch.testing.assert_close(held["physical_state", "front", "rgb"], rgb, atol=0, rtol=0)
        for _ in range(2):
            sim, mdp, stepped = env.step(sim, mdp, inputs)
        self.assertTrue(
            (stepped["physical_state", "front", "frame_index"] > index).all().item(),
            "the capture counter did not advance over a refresh interval",
        )
