import unittest
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import torch
from tensordict import TensorDict

from newrl.visualizations.browser import BrowserViewer
from newrl.core.markers import Marker
from newrl.core.visualization import VISUALIZATION_INPUTS
from newrl.visualizations.task import TaskVisualizationPlayback, TrajectoryHistory


class _PublishedArrow:
    """A learner marker drawing one published vector from the origin."""

    physical_fields = frozenset()
    mdp_fields = ()
    input_fields = ("vector",)
    markers = (Marker(name="published", kind="arrow"),)

    def _initialize(self, scene):
        return self

    def sample(self, physical_state, mdp_state, inputs):
        vector = inputs["vector"]
        return {"published": torch.cat((torch.zeros_like(vector), vector), dim=-1)}


class _PublishedTrail:
    """A learner trajectory through published positions, restarting on request."""

    physical_fields = frozenset()
    mdp_fields = ()
    input_fields = ("position", "restart")
    markers = (Marker(name="trail", kind="trajectory", size=0.02, length=3),)

    def _initialize(self, scene):
        return self

    def sample(self, physical_state, mdp_state, inputs):
        return {"trail": (inputs["position"], inputs["restart"])}


class _PublishedCurves:
    """A learner Bézier marker drawing published control points."""

    physical_fields = frozenset()
    mdp_fields = ()
    input_fields = ("control",)
    markers = (Marker(name="curves", kind="bezier", size=0.01, segments=4),)

    def _initialize(self, scene):
        return self

    def sample(self, physical_state, mdp_state, inputs):
        control = inputs["control"]
        return {"curves": (control, torch.ones(control.shape[:2], dtype=torch.bool))}


class _Viewer:
    def __init__(self):
        self.vectors, self.trajectories, self.curves = {}, {}, {}

    def add_marker(self, marker, *, section=None):
        pass

    def set_marker_vectors(self, name, vectors):
        self.vectors[name] = vectors.clone()

    def set_marker_curves(self, name, control_points, valid):
        self.curves[name] = (control_points.clone(), valid.clone())

    def set_marker_trajectory(self, name, positions, counts):
        self.trajectories[name] = [rows[:count].clone() for rows, count in zip(positions, counts.tolist())]


def _stub_env(worlds):
    scene = SimpleNamespace(
        physical_read_plan={}, cameras={}, sensors={}, mechanisms={},
        resolve_physical_fields=lambda fields: {}, read=lambda *args, **kwargs: None,
    )
    return SimpleNamespace(
        perturbations={}, mdp=SimpleNamespace(visualizations=tuple), scene=scene,
        state=None, observables=None, mdp_state=TensorDict({}, [worlds]), _stream=nullcontext,
    )


class LearnerMarkerInputTests(unittest.TestCase):
    def test_published_inputs_survive_an_in_place_reset_of_the_carry(self):
        viewer = _Viewer()
        policy = SimpleNamespace(visualizations=lambda: (_PublishedArrow(),))
        playback = TaskVisualizationPlayback(_stub_env(2), viewer, policy)
        vector = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        carried = vector.clone()
        # A learner may publish a tensor it also carries to the next decision.
        decision = TensorDict({VISUALIZATION_INPUTS: {"vector": carried}, "next": {"state": carried}}, [2])
        playback.set_inputs(decision)
        # The play loop resets a world in place before the frame is drawn.
        decision["next", "state"][1] = 0.0
        playback.update()
        torch.testing.assert_close(viewer.vectors["published"][:, 3:], vector)



def _point(*values):
    return torch.tensor([values], dtype=torch.float32)


class TrajectoryTests(unittest.TestCase):
    def test_trajectory_markers_validate_their_capacity_and_frame(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            Marker(name="trail", kind="trajectory", length=1)
        with self.assertRaisesRegex(ValueError, "world coordinates"):
            Marker(name="trail", kind="trajectory", body=0)

    def test_history_appends_in_order_and_drops_the_oldest_when_full(self):
        history = TrajectoryHistory(length=3)
        keep = torch.tensor([False])
        for x in range(5):
            history.append(_point(float(x), 0.0, 0.0), keep)
        self.assertEqual(history.counts.tolist(), [3])
        torch.testing.assert_close(history.positions[0, :, 0], torch.tensor([2.0, 3.0, 4.0]))

    def test_history_skips_repeats_and_non_finite_positions(self):
        history = TrajectoryHistory(length=4)
        keep = torch.tensor([False])
        history.append(_point(0.0, 0.0, 0.0), keep)
        # A paused redraw, a second publish of one decision, or a robot at rest.
        history.append(_point(0.0, 0.0, 0.0), keep)
        history.append(_point(0.0, 0.0, 0.0005), keep)
        history.append(_point(float("nan"), 0.0, 0.0), keep)
        self.assertEqual(history.counts.tolist(), [1])

    def test_restart_empties_only_the_selected_worlds(self):
        history = TrajectoryHistory(length=4)
        none = torch.tensor([False, False])
        history.append(torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), none)
        history.append(torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), none)
        # World 1 restarts at a point it already holds, which must still count.
        history.append(torch.tensor([[2.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), torch.tensor([False, True]))
        self.assertEqual(history.counts.tolist(), [3, 1])
        torch.testing.assert_close(history.positions[1, 0], torch.tensor([1.0, 0.0, 0.0]))

    def test_playback_keeps_trails_and_clears_them_on_a_jump(self):
        viewer = _Viewer()
        policy = SimpleNamespace(visualizations=lambda: (_PublishedTrail(),))
        playback = TaskVisualizationPlayback(_stub_env(1), viewer, policy)

        def publish(x, restart=False, jump=False):
            playback.set_inputs(TensorDict({VISUALIZATION_INPUTS: {
                "position": _point(x, 0.0, 0.0), "restart": torch.tensor([[restart]]),
            }}, [1]))
            playback.update(jump=jump)
            return viewer.trajectories["trail"][0][:, 0].tolist()

        self.assertEqual(publish(0.0), [0.0])
        self.assertEqual(publish(1.0), [0.0, 1.0])
        # Redrawing the same decision, as a paused viewer does, adds nothing.
        playback.update()
        self.assertEqual(viewer.trajectories["trail"][0][:, 0].tolist(), [0.0, 1.0])
        self.assertEqual(publish(2.0, restart=True), [2.0])
        self.assertEqual(publish(3.0), [2.0, 3.0])
        self.assertEqual(publish(4.0, jump=True), [4.0])

    def test_browser_packs_each_worlds_kept_points(self):
        viewer = BrowserViewer.__new__(BrowserViewer)
        viewer.num_worlds = 2
        viewer._markers = {"trail": Marker(name="trail", kind="trajectory", length=3)}
        viewer._marker_trajectories = {}
        positions = torch.arange(18, dtype=torch.float32).reshape(2, 3, 3)
        viewer.set_marker_trajectory("trail", positions, torch.tensor([2, 0]))
        packed = viewer._marker_trajectories["trail"]
        np.testing.assert_array_equal(np.frombuffer(packed[:8], dtype="<u4"), [2, 0])
        np.testing.assert_array_equal(
            np.frombuffer(packed[8:], dtype="<f4"), positions[0, :2].reshape(-1).numpy()
        )
        with self.assertRaisesRegex(ValueError, "positions"):
            viewer.set_marker_trajectory("trail", positions[:, :2], torch.tensor([2, 0]))



class BezierMarkerTests(unittest.TestCase):
    def test_bezier_markers_validate_segments_and_frame(self):
        with self.assertRaisesRegex(ValueError, "at least one segment"):
            Marker(name="curve", kind="bezier", segments=0)
        with self.assertRaisesRegex(ValueError, "world coordinates"):
            Marker(name="curve", kind="bezier", body=0)

    def test_playback_hands_control_points_to_the_viewer(self):
        viewer = _Viewer()
        policy = SimpleNamespace(visualizations=lambda: (_PublishedCurves(),))
        playback = TaskVisualizationPlayback(_stub_env(1), viewer, policy)
        control = torch.arange(24, dtype=torch.float32).reshape(1, 2, 4, 3)
        playback.set_inputs(TensorDict({VISUALIZATION_INPUTS: {"control": control}}, [1]))
        playback.update()
        torch.testing.assert_close(viewer.curves["curves"][0], control)

    def test_browser_packs_only_valid_finite_curves(self):
        viewer = BrowserViewer.__new__(BrowserViewer)
        viewer.num_worlds = 2
        viewer._markers = {"curve": Marker(name="curve", kind="bezier")}
        viewer._marker_curves = {}
        control = torch.arange(48, dtype=torch.float32).reshape(2, 2, 4, 3)
        control[1, 0, 2, 1] = float("nan")
        valid = torch.tensor([[True, False], [True, True]])
        viewer.set_marker_curves("curve", control, valid)
        packed = viewer._marker_curves["curve"]
        # Degree, then the kept curve count of each world, then their control points.
        np.testing.assert_array_equal(np.frombuffer(packed[:12], dtype="<u4"), [3, 1, 1])
        np.testing.assert_array_equal(
            np.frombuffer(packed[12:], dtype="<f4"),
            torch.cat((control[0, 0], control[1, 1])).reshape(-1).numpy(),
        )
        with self.assertRaisesRegex(ValueError, "control points"):
            viewer.set_marker_curves("curve", control[..., :2], valid)


if __name__ == "__main__":
    unittest.main()
