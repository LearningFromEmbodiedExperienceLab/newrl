import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from newrl.tasks.locomotion.configs import SpotLocoIndoor
from newrl.utils.config import dump, load
from newrl.visualizations.indoor import indoor_mesh, navigation_lines


class IndoorViewerTests(unittest.TestCase):
    def test_config(self):
        cfg = SpotLocoIndoor(directory="studio", cameras=("rgb", "depth"))
        restored = load(dump(cfg))
        self.assertEqual(restored.terrain, cfg.terrain)
        self.assertEqual(restored.sensors["head"].surface, str(cfg.terrain.surface))

    def test_atlas(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "surface.npz"
            vertices = np.eye(3, dtype="f")
            texels = np.arange(15, dtype=np.uint8).reshape(-1, 3)
            np.savez(
                path, vertices=vertices, faces=[[2, 0, 1], [0, 1, 2]], tiles=[[4, 1], [0, 2]], texels=texels
            )
            points, uv, atlas = indoor_mesh(path)
            np.testing.assert_array_equal(points[0], vertices[[2, 0, 1]])
            xy = uv * atlas.shape[1::-1] - 0.5
            np.testing.assert_allclose(xy, xy.round(), atol=1e-6)
            x, y = xy.round().astype(int).transpose(2, 0, 1)
            np.testing.assert_array_equal(atlas[y, x, :3], texels[[[4, 4, 4], [0, 1, 2]]])

    def test_navigation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "navigation.npz"
            xyz = np.eye(3)
            np.savez(path, xyz=xyz, indptr=[0, 1, 3, 4], indices=[1, 0, 2, 1])
            np.testing.assert_array_equal(navigation_lines(path), xyz[[[0, 1], [1, 2]]])
