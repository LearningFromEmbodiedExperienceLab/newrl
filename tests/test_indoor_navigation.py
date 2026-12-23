import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.sparse import diags

from newrl.tasks.locomotion.configs import SpotLocoParkourPerceptive, SpotNavigateIndoor
from newrl.tasks.locomotion.indoor import routes
from newrl.utils.config import dump, load


class IndoorNavigationTests(unittest.TestCase):
    def test_parkour_perception(self):
        task = load(dump(SpotNavigateIndoor()))
        parkour = SpotLocoParkourPerceptive()
        for sensor in ("terrain_scan", "forward"):
            self.assertEqual(task.sensors[sensor], parkour.sensors[sensor])
        self.assertEqual(set(task.mdp.rewards), {"regularization", "gait", "navigation"})

    def test_route_bands(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "navigation.npz"
            g = diags([0.2, 0.2], [-1, 1], shape=(201, 201), format="csr")
            xyz = np.zeros((201, 3))
            xyz[:, 0] = np.arange(201) * 0.2
            np.savez(path, xyz=xyz, costs=g.data, indptr=g.indptr, indices=g.indices, clearance=np.ones(201))
            bank = routes(path, 5)
            np.testing.assert_array_equal(bank, routes(path, 5))
            for band, (lo, hi) in zip(bank, [(2.5, 4.5), (5, 9), (10, 17)]):
                distance = abs(band[:, 0, 0] - band[:, -1, 0])
                self.assertTrue(((distance >= lo - 1e-5) & (distance <= hi + 1e-5)).all())

    def test_selected_guide_and_arrival(self):
        mdp = SpotNavigateIndoor().mdp
        mdp._paths = torch.zeros(1, 1, 88, 2)
        mdp._paths[0, 0, :, 0] = (torch.arange(88) * 0.2).clamp_max(3.0)
        state = mdp.initial_state(2, 12, torch.device("cpu"))
        state["goal"][:, 0] = 3.0
        state["speed"].fill_(1)
        pose = torch.tensor([[2.6, 0.0, 0.52, 0.0, 0.0, 0.0, 1.0]])
        ids = torch.tensor([1])
        mdp._guide(pose, state, ids)
        self.assertEqual(state["index"].tolist(), [[0], [6]])
        self.assertEqual(state["arrived"].tolist(), [[False], [True]])
        mdp._guide(pose, state, ids)
        torch.testing.assert_close(
            state["velocity_command"], torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        )
