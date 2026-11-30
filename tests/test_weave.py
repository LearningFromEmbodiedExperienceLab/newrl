"""Weave field conventions and clip boundaries without external assets."""
import tempfile
import os
from types import SimpleNamespace
from pathlib import Path
import unittest
import numpy as np
import torch
import yaml
from newrl.datasets.weave import WeaveDataset
from newrl.configs import G1MotionTracking, G1WeaveRobotTracking


class WeaveTests(unittest.TestCase):
    def test_robot_only_loading_and_clip_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "motion.npz"
            path.with_name("meta.yaml").write_text(yaml.safe_dump(dict(joint_names=["joint"], body_names=["pelvis"])))
            pos = np.zeros((5, 1, 3), dtype=np.float32)
            pos[:, 0, 0] = np.arange(5)
            quat = np.zeros((5, 1, 4), dtype=np.float32)
            quat[..., 0] = 1
            np.savez(path, fps=[50], motion_lengths=[2, 3], motion_names=["a", "b"],
                     joint_pos=np.zeros((5, 1)), joint_vel=np.zeros((5, 1)),
                     body_pos_w=pos, body_quat_w=quat, body_lin_vel_w=pos * 0,
                     body_ang_vel_w=pos * 0, object_pos_w=np.array([object()], dtype=object))
            motion = WeaveDataset(path)
            out = motion.get_slice(torch.tensor([0, 1]), torch.tensor([1, 1]), torch.tensor([0, 10]))
            torch.testing.assert_close(out["root_pose"][..., 0], torch.tensor([[1., 1.], [3., 4.]]))
            self.assertTrue((out["root_pose"][..., 6] == 1).all())
            self.assertNotIn("object_pos_w", motion.data)
            # Asset-only fixed links follow reference poses and origin velocities.
            import newton
            import warp as wp
            motion.data["body_twist_w"][..., 5] = 2
            scene = SimpleNamespace(
                entities={"robot": SimpleNamespace(body_names=("pelvis", "head"), body_indices=torch.tensor([[0, 1]]))},
                model=SimpleNamespace(
                    joint_child=wp.array([0, 1], dtype=int, device="cpu"),
                    joint_parent=wp.array([-1, 0], dtype=int, device="cpu"),
                    joint_type=wp.array([int(newton.JointType.FREE), int(newton.JointType.FIXED)], dtype=int, device="cpu"),
                    joint_X_p=wp.array([[0, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 1]], dtype=wp.transform, device="cpu"),
                    joint_X_c=wp.array([[0, 0, 0, 0, 0, 0, 1]] * 2, dtype=wp.transform, device="cpu"),
                ),
            )
            motion.complete_bodies(scene, "robot")
            torch.testing.assert_close(motion.data["body_pose_w"][:, 1, 0], torch.arange(1., 6.))
            torch.testing.assert_close(motion.data["body_twist_w"][:, 1, 1], torch.full((5,), 2.))
            with self.assertRaises(ValueError):
                WeaveDataset(path, fps=30)

    def test_task_preserves_tracking_objective(self):
        original, weave = G1MotionTracking(), G1WeaveRobotTracking()
        self.assertEqual(original.mdp.observations, weave.mdp.observations)
        self.assertEqual(original.mdp.rewards, weave.mdp.rewards)
        self.assertEqual(original.mdp.terminations, weave.mdp.terminations)
        self.assertEqual(original.mdp.truncations, weave.mdp.truncations)
        self.assertEqual(set(weave.robots), {"robot"})

    @unittest.skipUnless(os.environ.get("NEWRL_TEST_WEAVE") == "1", "requires Weave assets and CUDA")
    def test_real_asset_rollout_replay_and_learning(self):
        from newrl.env import StatefulEnvironment
        from newrl.algos.supermimic import SuperMimicConfig
        cfg = SuperMimicConfig(
            compile_world_model=False, capture_wm_update=False, capture_policy_critic_update=False,
            wm_hidden=(32,), actor_hidden=(32,), critic_hidden=(32,),
            wm_updates=1, wm_batch=2, wm_window=2, imagination_batch=2,
            horizon=2, critic_epochs=1, critic_minibatches=1,
        )
        env = StatefulEnvironment(cfg.prepare_task(G1WeaveRobotTracking(num_envs=2, graph_capture=False)))
        self.assertEqual(set(env.scene.entities), {"robot"})
        self.assertEqual(env.action_dim, 53)
        carry = env.reset()
        learner = cfg.build(env)
        batch, carry = learner.collect(env, 4, carry)
        metrics = learner.train_op(batch)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        memory = env.mdp.restore_replay_state(carry["mdp_state"].select(*env.mdp.replay_fields))
        torch.testing.assert_close(memory["future_reference"], carry["mdp_state", "future_reference"])
        state = learner.representation.encode(carry["physical_state"])
        learner.actor.zero_grad(set_to_none=True)
        imagined = learner.imagine(state, memory, horizon=2)
        imagined["reward"].sum().backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in learner.actor.parameters()))
