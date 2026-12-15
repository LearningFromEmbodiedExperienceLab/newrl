"""SpatialRT integration with the Office navigation scene."""

import unittest
from dataclasses import replace
from importlib.util import find_spec

import torch

from newrl.core.env import StatelessEnvironment
from newrl.sensors import CameraConfig, SpatialRTCameraConfig
from newrl.tasks.locomotion.configs import SpotLocoOffice
from newrl.utils.config import cs, dump, load
from tests.helpers import assert_sensor_refresh_cycle, zero_action


class SpatialRTTests(unittest.TestCase):
    def test_office_selection_and_serialization(self):
        self.assertNotIn("head", SpotLocoOffice(camera_backend="spatialrt").sensors)
        self.assertIs(type(SpotLocoOffice(cameras=("rgb",)).sensors["head"]), CameraConfig)
        task = cs.get("task", "SpotLocoOffice(cameras=(rgb,depth),camera_backend=spatialrt)")
        camera = task.sensors["head"]
        self.assertIsInstance(camera, SpatialRTCameraConfig)
        self.assertEqual(load(dump(task)).sensors["head"], camera)

    @unittest.skipUnless(torch.cuda.is_available() and find_spec("spatialrt"), "requires CUDA and SpatialRT")
    def test_office_depth_refresh_and_replay(self):
        task = SpotLocoOffice(cameras=("rgb", "depth"), camera_backend="spatialrt")
        task.num_envs = 2
        task.sensors["head"] = replace(task.sensors["head"], update_every=3, max_scratch_cams=1)
        task.sensors["reference"] = SpotLocoOffice(cameras=("depth",)).sensors["head"]
        task.output_physical_fields += (("reference", "depth"), ("head", "valid"))
        env = StatelessEnvironment(task)
        initial = assert_sensor_refresh_cycle(
            self, env, ("physical_state", "head", "depth"), zero_action(env),
        )
        head = initial["physical_state", "head"]
        self.assertEqual(head["rgb"].dtype, torch.uint8)
        self.assertEqual(head["depth"].dtype, torch.float16)
        self.assertEqual(initial["observation", "extero_rgb"].shape, (2, 3, 96, 128))
        self.assertTrue(head["rgb"].any())
        self.assertTrue((head["frame_index"] == 1).all())
        self.assertTrue(torch.equal(head["valid"], head["depth"] > 0))
        reference = initial["physical_state", "reference", "depth"]
        valid = (reference > 0) & head["valid"]
        self.assertGreater(valid.float().mean().item(), 0.5)
        error = (reference[valid] - head["depth"][valid]).abs()
        self.assertGreater((error < 0.1).float().mean().item(), 0.8)
