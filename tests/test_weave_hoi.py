"""Real hand/table contact and imagined object dynamics in the Weave HOI scene."""
import os
import unittest

import newton
import torch
import warp as wp

from newrl.algos.supermimic.supermimic import SuperMimicConfig
from newrl.algos.supermimic.hoi import HOICoordinates
from newrl.configs import G1WeaveHOITracking
from newrl.env import StatefulEnvironment


@unittest.skipUnless(os.environ.get("NEWRL_TEST_WEAVE") == "1", "requires Weave data and CUDA")
class WeaveHOITest(unittest.TestCase):
    def test_real_contact_and_object_prediction(self):
        cfg = SuperMimicConfig()
        env = StatefulEnvironment(cfg.prepare_task(G1WeaveHOITracking(num_envs=2, graph_capture=False)))
        carry = env.reset()
        self.assertTrue((env.mdp_state["motion_t"] == 0).all())
        carry["action"] = torch.zeros((2, env.action_dim), device=env.device)
        env.step(carry)
        env.reset(torch.tensor([0], device=env.device))
        self.assertEqual(env.mdp_state["motion_t"].flatten().tolist(), [0, 1])
        fingers = env.scene.sensors["hands"].body_ids
        table = env.scene.entities["smalltable"]
        shape_body = wp.to_torch(env.model.shape_body)
        collides = (wp.to_torch(env.model.shape_flags).int() & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0
        self.assertEqual(fingers.shape[-1],12)
        self.assertTrue(all(((shape_body == body) & collides).any() for body in fingers[0]))

        # Put the tabletop through a finger, independently of policy quality.
        pose = wp.to_torch(env.state.body_q)[fingers[:,0]].clone()
        pose[:,3:] = pose.new_tensor([0.,0.,0.,1.])
        pose[:,2] += 0.012
        table.write_root_state(env.state,slice(None),root_pose=pose,root_twist=pose.new_zeros((2,6)))
        newton.eval_fk(env.model,env.state.joint_q,env.state.joint_qd,env.state)
        carry["action"] = pose.new_zeros((2,env.action_dim))
        seen = False
        for _ in range(3):
            t = env.step(carry)
            seen |= t["physical_state","hands","contact_seen"].any().item()
        self.assertTrue(seen)
        rep = HOICoordinates(cfg.representation.build(env.scene),env.scene)
        s = rep.encode(t["physical_state"])
        delta = torch.zeros((2,rep.prediction_dim),device=pose.device,requires_grad=True)
        pred = rep.decode(rep.apply_prediction(s,delta))
        pos = pred["smalltable","body_pose_w"][...,0,:3]
        torch.testing.assert_close(pos,s["object_pose"][...,:3])
        pos.sum().backward()
        self.assertGreater(delta.grad[:,rep.robot.prediction_dim:][:,:3].abs().sum().item(),0)
        memory = env.mdp.restore_replay_state(env.mdp_state.select(*env.mdp.replay_fields))
        torch.testing.assert_close(memory["future_object"],env.mdp_state["future_object"])
