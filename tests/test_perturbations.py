import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import newton
import torch
import warp as wp

from newrl.mdp.perturbations import RandomForcePulse
from newrl.utils.math import quat_from_yaw
from newrl.visualizations.task import TaskVisualizationPlayback


class ForcePulseTests(unittest.TestCase):
    def test_timing_force_composition_and_checkpoint(self):
        builder = newton.ModelBuilder()
        for _ in range(2):
            body = builder.add_body(mass=2.0, inertia=wp.mat33(1, 0, 0, 0, 1, 0, 0, 0, 1))
            builder.add_shape_box(body, hx=0.5, hy=0.3, hz=0.2, cfg=newton.ModelBuilder.ShapeConfig(density=0))
        model = builder.finalize(device="cpu")
        entity = SimpleNamespace(
            body_indices=torch.tensor([[0], [1]]),
            find_bodies=lambda name: ([0], [name]),
        )
        scene = SimpleNamespace(model=model, entities={"robot": entity}, control_dt=0.02)
        config = RandomForcePulse(
            wait_s=(0.04, 0.04), duration_s=(0.06, 0.06), acceleration=(3.0, 3.0),
        )
        pulse = config.bind(scene, "push")
        pulse.reset(torch.ones(len(entity.body_indices), dtype=torch.bool), restart=True)
        views = pulse.checkpoint_views()
        state = model.state()
        wrench = wp.to_torch(state.body_f)
        for step in range(8):
            pulse.begin_step(state)
            for _ in range(2):
                state.clear_forces()
                pulse.apply_substep(state)
                pulse.apply_substep(state)
                magnitude = 12.0 if step in (2, 3, 4, 7) else 0.0
                torch.testing.assert_close(wrench[:, :2].norm(dim=-1), torch.full((2,), magnitude))
                torch.testing.assert_close(wrench[:, 2], torch.zeros(2))
                lever = views["point"] - wp.to_torch(model.body_com)
                torch.testing.assert_close(wrench[:, 3:], torch.linalg.cross(lever, 2 * views["force"]))
            if step == 2:
                active = views["force"].clone()
                self.assertTrue((views["point"][:, 2] > 0).all())
                self.assertTrue((wrench[:, 3:].norm(dim=-1) > 0).all())
                self.assertFalse(torch.equal(active[0], active[1]))
                checkpoint = {name: value.clone() for name, value in views.items()}
            if step in (3, 4):
                torch.testing.assert_close(views["force"], active)
                torch.testing.assert_close(views["point"], checkpoint["point"])

        expected = {name: value.clone() for name, value in views.items()}
        for name, value in views.items():
            value.copy_(checkpoint[name])
        for _ in range(5):
            pulse.begin_step(state)
        for name, value in views.items():
            torch.testing.assert_close(value, expected[name])

        for name, value in views.items():
            value.copy_(checkpoint[name])
        pulse.reset(torch.tensor([True, False]), restart=False)
        for name, value in views.items():
            torch.testing.assert_close(value[1], checkpoint[name][1])
        pulse.begin_step(state)
        torch.testing.assert_close(views["force"][0], torch.zeros(3))
        torch.testing.assert_close(views["force"][1], active[1])

    def test_link_rotation_and_com_offset_change_the_wrench(self):
        builder = newton.ModelBuilder()
        builder.add_body(mass=2.0, inertia=wp.mat33(1, 0, 0, 0, 1, 0, 0, 0, 1))
        model = builder.finalize(device="cpu")
        wp.to_torch(model.body_com)[0] = torch.tensor([0.25, 0.0, 0.5])
        entity = SimpleNamespace(body_indices=torch.tensor([[0]]), find_bodies=lambda name: ([0], [name]))
        scene = SimpleNamespace(model=model, entities={"robot": entity}, control_dt=0.02)
        pulse = RandomForcePulse(
            wait_s=(0.02, 0.02), duration_s=(0.04, 0.04), acceleration=(3.0, 3.0),
            contact_points=((1.0, 0.0, 1.0),), direction_spread_deg=0.0,
        ).bind(scene, "push")
        state = model.state()
        pulse.reset(torch.ones(len(entity.body_indices), dtype=torch.bool), restart=True)
        pulse.begin_step(state)
        pulse.begin_step(state)
        pulse.apply_substep(state)
        wrench = wp.to_torch(state.body_f)
        torch.testing.assert_close(wrench[0], torch.tensor([-6., 0., 0., 0., -3., 0.]))

        wp.to_torch(state.body_q)[0, 3:] = quat_from_yaw(torch.tensor(torch.pi / 2))
        state.clear_forces()
        pulse.apply_substep(state)
        torch.testing.assert_close(wrench[0], torch.tensor([-6., 0., 0., 0., -3., 4.5]))

        # Playback can publish the force without a task visualization or MDP read.
        scene.mechanisms = {}
        scene.sensors = {}
        scene.cameras = {}
        scene.physical_read_plan = {}
        scene.resolve_physical_fields = Mock(return_value={})
        viewer = Mock()
        env = SimpleNamespace(
            perturbations={"push": pulse}, mdp=SimpleNamespace(visualizations=tuple),
            scene=scene, state=state, _stream=nullcontext,
        )
        playback = TaskVisualizationPlayback(env, viewer)
        marker = viewer.add_marker.call_args.args[0]
        self.assertEqual(marker.group, "Applied force (push)")
        self.assertEqual(viewer.add_marker.call_args.kwargs["section"], "Scene")
        playback.update()
        name, rows = viewer.set_marker_vectors.call_args.args
        self.assertEqual(name, marker.name)
        torch.testing.assert_close(rows[0, 3:], torch.tensor([-0.66, 0., 0.]))
        torch.testing.assert_close(rows[0, :3] + rows[0, 3:], torch.tensor([0., 1., 1.]))

        pulse.reset(torch.ones(len(entity.body_indices), dtype=torch.bool), restart=False)
        playback.update()
        rows = viewer.set_marker_vectors.call_args.args[1]
        torch.testing.assert_close(rows[:, 3:], torch.zeros(1, 3))

    def test_com_force_needs_no_collision_shapes(self):
        builder = newton.ModelBuilder()
        builder.add_body(mass=2.0, inertia=wp.mat33(1, 0, 0, 0, 1, 0, 0, 0, 1))
        model = builder.finalize(device="cpu")
        wp.to_torch(model.body_com)[0] = torch.tensor([0.1, -0.2, 0.3])
        entity = SimpleNamespace(body_indices=torch.tensor([[0]]), find_bodies=lambda name: ([0], [name]))
        scene = SimpleNamespace(model=model, entities={"robot": entity}, control_dt=0.02)
        with self.assertRaisesRegex(ValueError, "no collision shapes"):
            RandomForcePulse(wait_s=(0.02, 0.02), duration_s=(0.04, 0.04)).bind(scene, "push")
        pulse = RandomForcePulse(
            wait_s=(0.02, 0.02), duration_s=(0.04, 0.04), acceleration=(3.0, 3.0),
            collision_contacts=False,
        ).bind(scene, "push")
        state = model.state()
        pulse.reset(torch.ones(len(entity.body_indices), dtype=torch.bool), restart=True)
        pulse.begin_step(state)
        pulse.begin_step(state)
        pulse.apply_substep(state)
        wrench = wp.to_torch(state.body_f)
        torch.testing.assert_close(wrench[0, :3].norm(), torch.tensor(6.0))
        torch.testing.assert_close(wrench[0, 3:], torch.zeros(3), atol=1e-5, rtol=0)
        with self.assertRaisesRegex(ValueError, "collision_contacts"):
            RandomForcePulse(collision_contacts=False, contact_points=((1.0, 0.0, 0.0),))
