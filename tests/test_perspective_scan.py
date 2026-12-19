"""Geometry and observation checks for the mount-origin terrain scan."""

import unittest
import json
import shutil
import subprocess
from pathlib import Path
from math import sqrt
from types import SimpleNamespace

import torch
import warp as wp
from tensordict import TensorDict

from newrl.core.mdp import ObservationGroup
from newrl.mdp.observations import PerspectiveHeightMapObservation
from newrl.sensors import HeightMapConfig, PerspectiveHeightMapConfig


class PerspectiveScanTests(unittest.TestCase):
    def setUp(self):
        # Floor at z=0 and a wall across the forward path at world y=0.75.
        points = wp.array(
            [
                (-5, -5, 0),
                (5, -5, 0),
                (5, 5, 0),
                (-5, 5, 0),
                (-5, 0.75, 0),
                (5, 0.75, 0),
                (5, 0.75, 2),
                (-5, 0.75, 2),
            ],
            dtype=wp.vec3,
            device="cpu",
        )
        indices = wp.array(
            [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7], dtype=wp.int32, device="cpu"
        )
        robot = SimpleNamespace(
            body_indices=torch.tensor([[0], [1]]),
            find_bodies=lambda name: ([0], [name]),
            body_symmetry_transform=lambda *args: None,
        )
        self.scene = SimpleNamespace(
            terrain_mesh=wp.Mesh(points=points, indices=indices),
            model=SimpleNamespace(device="cpu", world_count=2),
            entities={"robot": robot},
            sensors={},
            resolve_physical_fields=lambda fields: None,
        )
        # The first world looks along +Y. The second looks along +X from
        # twice the nominal height, so its rays must pass through the grid.
        self.poses = torch.tensor(
            [[0, 0, 0.5, 0, 0, sqrt(0.5), sqrt(0.5)], [0, -2, 1, 0, 0, 0, 1]]
        )
        self.state = SimpleNamespace(
            body_q=wp.from_torch(self.poses, dtype=wp.transform)
        )

    def scan(self, cfg):
        sensor = cfg.build(self.scene)
        self.scene.sensors["scan"] = sensor
        sensor.initialize(self.scene)
        sensor.reset(self.state, torch.ones(2, dtype=torch.bool))
        return sensor, sensor.read(self.state, sensor.fields)

    def test_first_hit_yaw_coordinates_and_visualization(self):
        sensor, data = self.scan(
            PerspectiveHeightMapConfig(update_every=2, ray_length=5.5)
        )
        self.assertTrue(data["valid"].all())
        torch.testing.assert_close(
            data["hit_pos_yaw"][0, 3, 0], torch.tensor([0.75, 0.375, -0.1875])
        )
        torch.testing.assert_close(
            data["hit_pos_w"][0, 3, 0], torch.tensor([-0.375, 0.75, 0.3125])
        )
        torch.testing.assert_close(
            data["hit_pos_yaw"][1, 0, 10], torch.tensor([4.6, 0.0, -1.0])
        )
        self.poses[:, 0] += 1
        sensor.sample(self.state)
        torch.testing.assert_close(sensor.read(self.state, sensor.fields), data)
        sensor.reset(self.state, torch.tensor([True, False]))
        current = sensor.read(self.state, sensor.fields)
        torch.testing.assert_close(current[1], data[1])
        markers = sensor.visualizations("scan")[0].sample({"scan": current}, None)
        lines, valid = markers["scan/rays"]
        hits, hit_valid = markers["scan/hits"]
        self.assertEqual(lines.shape, (2, 651, 2, 3))
        torch.testing.assert_close(valid, hit_valid)
        torch.testing.assert_close(lines[:, :, 1], hits)
        torch.testing.assert_close(
            lines[:, 0, 0], torch.tensor([[1.0, 0.0, 0.5], [0.0, -2.0, 1.0]])
        )
        _, vertical = self.scan(
            HeightMapConfig(rows=31, cols=21, spacing=0.1, forward_offset=0.8)
        )
        self.assertAlmostEqual(vertical["height"][0, 0, 0].item(), -0.5)

    @unittest.skipUnless(shutil.which("node") and (Path(__file__).parents[1] / "viewer/node_modules/three").exists(),
                         "Browser viewer dependencies required")
    def test_browser_scan_round_trip(self):
        from newrl.visualizations.browser import BrowserViewer, _Frame

        viewer = SimpleNamespace(_scans={}, _scan_chunks={})
        config = PerspectiveHeightMapConfig(rows=25, cols=21, ray_length=2.5, update_every=2)
        sensor, data = self.scan(config)
        self.poses[0, 5:7] = torch.tensor([0., 1.])
        sensor.sample(self.state)
        current = sensor.read(self.state, sensor.fields)
        torch.testing.assert_close(current, data)
        BrowserViewer.add_scan(viewer, "scan", config)
        BrowserViewer.set_scan(viewer, "scan", current)
        chunks = {**viewer._scan_chunks, "targets": bytes(24)}
        frame = _Frame(1, {"id": 1}, chunks, {}).keyframe()
        script = """
            import {readFileSync} from "node:fs";
            import {decodeMessage, buildFrame} from "./stream.js";
            import {scanDirections, reconstructScan} from "./scan.js";
            const directions = scanDirections(JSON.parse(process.argv[1]));
            const {header, chunks} = decodeMessage(Uint8Array.from(readFileSync(0)).buffer, new Map(), 2);
            const frame = buildFrame(header, chunks);
            console.log(JSON.stringify([0, 1].map(world => {
              const scan = reconstructScan(frame.scans[world + "/scan"], directions);
              return [[...scan.points], [...scan.lines]];
            })));
        """
        result = subprocess.check_output(
            ["node", "--input-type=module", "-e", script, json.dumps(viewer._scans["scan"])],
            input=frame, cwd=Path(__file__).parents[1] / "viewer",
        )
        for i, (points, lines) in enumerate(json.loads(result)):
            expected = data["hit_pos_w"][i][data["valid"][i]]
            points = torch.tensor(points).reshape(-1, 3)
            lines = torch.tensor(lines).reshape(-1, 2, 3)
            torch.testing.assert_close(points, expected, atol=0.001, rtol=0)
            torch.testing.assert_close(lines[:, 1], points)
            torch.testing.assert_close(lines[:, 0], data["mount_pos_w"][i].expand_as(points))

    def test_misses_channels_and_mirroring(self):
        _, data = self.scan(PerspectiveHeightMapConfig(ray_length=0.6))
        self.assertFalse(data["valid"][1].any())
        self.assertFalse(data["hit_pos_yaw"][1].any())
        self.assertTrue(data["valid"][0, 23, 10])
        physical = TensorDict({"scan": data}, [2])
        xyz = PerspectiveHeightMapObservation("scan")
        masked = PerspectiveHeightMapObservation("scan", include_valid=True)
        for terms in ({"xyz": xyz}, {"xyz": xyz, "masked": masked}):
            group = ObservationGroup(terms)._initialize(self.scene)
            values = group(physical, physical)
            self.assertEqual(values.dtype, torch.float16)
            self.assertEqual(values.shape, (2, 3 if len(terms) == 1 else 7, 31, 21))
            mirror = group.symmetry_transform(self.scene)
            expected = values.flip(-1)
            expected[:, 1].neg_()
            if len(terms) > 1:
                expected[:, 4].neg_()
                torch.testing.assert_close(values[:, -1], data["valid"].half())
            torch.testing.assert_close(mirror(values), expected)
            torch.testing.assert_close(mirror(mirror(values)), values)
        with self.assertRaises(ValueError):
            PerspectiveHeightMapConfig(nominal_height=0.0)
