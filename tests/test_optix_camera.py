"""Static OptiX camera integration and ray conventions."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import warp as wp

from newrl.core.env import StatelessEnvironment
from newrl.sensors import OptixCameraConfig
from newrl.sensors.optix_camera import StaticRenderer
from newrl.tasks.locomotion.configs import SpotLocoOffice
from newrl.utils.config import dump, load
from tests.helpers import assert_sensor_refresh_cycle, zero_action


class OptixTests(unittest.TestCase):
    def test_config(self):
        task = SpotLocoOffice(cameras=("rgb", "depth"), camera_backend="optix")
        with self.assertRaises(ValueError):
            OptixCameraConfig(rgb_samples=3)
        self.assertIsInstance(task.sensors["head"], OptixCameraConfig)
        self.assertEqual(load(dump(task)).sensors["head"], task.sensors["head"])
        with self.assertRaises(ValueError):
            SpotLocoOffice(camera_backend="unknown")

    @unittest.skipUnless(torch.cuda.is_available() and find_spec("warp_optix"), "requires CUDA and OptiX")
    def test_surface(self):
        with TemporaryDirectory() as folder, wp.ScopedDevice("cuda:0"):
            path = Path(folder) / "surface.npz"
            np.savez(
                path,
                vertices=np.array([[2, -4, -4], [2, 12, -4], [2, -4, 12]], np.float32),
                faces=np.array([[0, 1, 2]], np.int32),
                tiles=np.array([[0, 2]], np.int32),
                texels=np.array([[0, 0, 0], [240, 0, 0], [0, 240, 0], [240, 240, 0]], np.uint8),
            )
            cfg = OptixCameraConfig(surface=str(path), width=3, height=3, pos=(0.0, 0.0, 0.0), max_depth=2.0)
            renderer = StaticRenderer(cfg, "cuda:0")
            poses = wp.array([[0, 0, 0, 0, 0, 0, 1], [-1, 0, 0, 0, 0, 0, 1]], dtype=wp.transform)
            bodies = wp.array([0, 1], dtype=int)
            rgb = wp.empty((2, 3, 3), dtype=wp.vec3ub)
            depth = wp.empty((2, 3, 3), dtype=wp.float16)
            renderer.render(poses, bodies, None, None, depth)
            np.testing.assert_array_equal(depth.numpy()[0], 2.0)
            np.testing.assert_array_equal(depth.numpy()[1], 0.0)
            renderer.render(poses, bodies, None, rgb, None)
            image = rgb.numpy()[0]
            for samples in (2, 4):
                aa = StaticRenderer(replace(cfg, rgb_samples=samples), "cuda:0")
                aa.render(poses, bodies, None, rgb, depth)
                np.testing.assert_array_equal(depth.numpy()[0], 2.0)
                np.testing.assert_array_equal(depth.numpy()[1], 0.0)
                np.testing.assert_array_equal(rgb.numpy()[0, 1, 1], [60, 60, 0])
                aa.render(poses, bodies, None, rgb, None)
                np.testing.assert_array_equal(rgb.numpy()[0, 1, 1], [60, 60, 0])
            np.testing.assert_array_equal(image[1, 1], [60, 60, 0])
            # A vertical edge just beyond pixel center covers half the subrays.
            np.savez(
                path,
                vertices=np.array([[2, -4, -4], [2, 0.001, -4], [2, 0.001, 8]], np.float32),
                faces=np.array([[0, 1, 2]], np.int32),
                tiles=np.array([[0, 1]], np.int32),
                texels=np.array([[0, 0, 1]], np.uint8),
            )
            for samples in (2, 4):
                aa = StaticRenderer(replace(cfg, rgb_samples=samples), "cuda:0")
                aa.render(poses, bodies, None, rgb, depth)
                np.testing.assert_array_equal(rgb.numpy()[0, 1, 1], [86, 102, 118])
                self.assertEqual(depth.numpy()[0, 1, 1], 2.0)
            self.assertGreater(image[1, 0, 0], image[1, 2, 0])
            self.assertGreater(image[0, 1, 1], image[2, 1, 1])

    @unittest.skipUnless(torch.cuda.is_available() and find_spec("warp_optix"), "requires CUDA and OptiX")
    def test_office(self):
        task = SpotLocoOffice(cameras=("rgb", "depth"), camera_backend="optix")
        task.num_envs = 2
        task.sensors["head"] = replace(task.sensors["head"], update_every=3)
        env = StatelessEnvironment(task)
        initial = assert_sensor_refresh_cycle(
            self, env, ("physical_state", "head", "depth"), zero_action(env)
        )
        self.assertTrue(initial["physical_state", "head", "rgb"].any())
        self.assertTrue((initial["physical_state", "head", "frame_index"] == 1).all())
