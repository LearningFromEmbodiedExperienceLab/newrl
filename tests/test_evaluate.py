import unittest

import torch
from tensordict import TensorDict

from newrl.commands.evaluate import EvalConfig, _binned, select_worlds, video_requests
from newrl.utils.config import main as config_main
from newrl.tasks.maneuver.mdp import ManeuverGoal, goal_points


class EvaluateSelectionTests(unittest.TestCase):
    def test_video_requests(self):
        self.assertEqual(video_requests("fail:2,success,world:7"), [("fail", 2), ("success", 1), ("world", 7)])
        self.assertEqual(video_requests(None), [])
        with self.assertRaises(ValueError):
            video_requests("failed:2")

    def test_successes_and_failures_spread_over_the_command(self):
        success = torch.tensor([True, False, True, False, True, True])
        order = torch.tensor([5., 0, 1, 1, 4, 3])
        returns = torch.arange(6.)
        chosen = select_worlds(
            [("success", 2), ("fail", 5), ("best", 1), ("worst", 1)], success, returns, order)
        # Successes by command are worlds 2, 5, 4, 0: one from each half.
        self.assertEqual(chosen, [("success", 5), ("success", 0), ("fail", 1), ("fail", 3),
                                  ("best", 5), ("worst", 0)])

    def test_success_clips_need_a_success_group(self):
        with self.assertRaises(ValueError):
            select_worlds([("fail", 1)], None, torch.zeros(3))

    def test_bins_report_success_by_value(self):
        rows = _binned(torch.tensor([[0.], [.1], [.9], [1.]]), 2, torch.tensor([True, False, True, True]), torch.zeros(4))
        self.assertEqual([(row["worlds"], row["success_rate"]) for row in rows], [(2, .5), (2, 1.)])

    def test_two_commands_form_a_grid(self):
        values = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.], [.9, .9]])
        rows = _binned(values, 2, torch.tensor([True, False, True, True, False]), torch.zeros(5))
        self.assertEqual([(row["low"], row["worlds"], row["success_rate"]) for row in rows],
                         [([0., 0.], 1, 1.), ([0., .5], 1, 0.), ([.5, 0.], 1, 1.), ([.5, .5], 2, .5)])


class EvalConfigTests(unittest.TestCase):
    def test_one_or_several_iterations(self):
        run = config_main(EvalConfig)(lambda cfg: cfg.iterations)
        self.assertEqual(str(run(["checkpoint=run:abc", "iterations=250"])), "250")
        self.assertEqual(run(["checkpoint=run:abc", "iterations=250,500"]), "250,500")


class GoalPointTests(unittest.TestCase):
    def test_ring_at_the_goal_and_dots_towards_the_commanded_heading(self):
        state = TensorDict({
            "maneuver_origin": torch.tensor([[1., 2, .8]]),
            # A quarter turn done out of a commanded half turn, so the start heading is +X.
            "maneuver_previous_quat": torch.tensor([[0., 0, .5 ** .5, .5 ** .5]]),
            "maneuver_rotation": torch.tensor([[torch.pi / 2]]),
            "maneuver_target_rotation": torch.tensor([[torch.pi]]),
        }, batch_size=[1])
        goal = ManeuverGoal(displacement=(1., 0.), rotation_axis=(0., 0., 1.))
        points = goal_points(goal, state)[0]
        ring, dots = points[:32], points[32:]
        torch.testing.assert_close(ring[:, :2].mean(0), torch.tensor([2., 2.]))
        self.assertLess(float(dots[-1, 0]), 2.)
        torch.testing.assert_close(dots[:, 1], torch.full((8,), 2.))


if __name__ == "__main__":
    unittest.main()
