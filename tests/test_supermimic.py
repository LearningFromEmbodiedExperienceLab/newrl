"""Construction, Newton FK equivalence and gradients for SuperMimic state plumbing."""

from types import SimpleNamespace
import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import newton
import torch
from tensordict import TensorDict
import warp as wp

from newrl.core.scene import RobotEntity
from newrl.algos.supermimic import GeneralizedCoordinatesConfig, SuperMimicConfig
from newrl.tasks.motion_tracking.configs import G1LAFAN1Tracking
from newrl.core.mdp import MDP


class RepresentationTests(unittest.TestCase):
    def setUp(self):
        builder = newton.ModelBuilder()
        root = builder.add_link(label='pelvis', com=wp.vec3(.1, .03, -.04))
        builder.add_joint_free(child=root, label='root')
        arm = builder.add_link(label='arm', com=wp.vec3(.2, -.04, .02))
        fixed = builder.add_link(label='fixed', com=wp.vec3(.02, .1, .03))
        slider = builder.add_link(label='slider', com=wp.vec3(.03, .02, .1))
        hinge = builder.add_joint_revolute(
            parent=root, child=arm, axis=wp.vec3(0, 1, 0), label='hinge',
            parent_xform=wp.transform(wp.vec3(.1, .2, .3), wp.quat_from_axis_angle(wp.vec3(1, 0, 0), .3)),
            child_xform=wp.transform(wp.vec3(-.1, .1, -.1), wp.quat_from_axis_angle(wp.vec3(0, 0, 1), -.4)),
        )
        builder.add_joint_fixed(parent=arm, child=fixed, parent_xform=wp.transform(wp.vec3(.2, 0, .1), wp.quat_identity()))
        slide = builder.add_joint_prismatic(parent=fixed, child=slider, axis=wp.vec3(1, 0, 0), label='slide', child_xform=wp.transform(wp.vec3(0, .1, .2), wp.quat_identity()))
        builder.add_articulation(list(range(builder.joint_count)))
        model = builder.finalize(device='cpu')
        q_indices = torch.tensor([builder.joint_q_start[j] for j in (hinge, slide)])
        robot = RobotEntity(
            joint_target_indices=None, default_position=None,
            root_q_indices=torch.arange(7).unsqueeze(0), body_indices=torch.arange(4).unsqueeze(0),
            joint_q_indices=q_indices.unsqueeze(0), joint_qd_indices=q_indices.unsqueeze(0), joint_names=('hinge', 'slide'),
            body_names=('pelvis', 'arm', 'fixed', 'slider'),
        )
        self.scene = SimpleNamespace(model=model, entities={'robot':robot})
        self.representation = GeneralizedCoordinatesConfig().build(self.scene)
        rows = []
        for i in range(3):
            state = model.state()
            q = wp.to_torch(state.joint_q)
            qd = wp.to_torch(state.joint_qd)
            q[:3] = torch.tensor([i * .3, -.2, 1.])
            q[3:7] = torch.tensor([.1, -.2, .3, .9]); q[3:7] /= q[3:7].norm()
            q[q_indices] = torch.tensor([.3 + i * .1, .2 - i * .03])
            qd[:] = torch.linspace(-.4, .5, model.joint_dof_count)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            rows.append(TensorDict({'robot':{
                'joint_pos':q[q_indices].clone(),
                'joint_vel':qd[[builder.joint_qd_start[j] for j in (hinge, slide)]].clone(),
                'body_pose_w':wp.to_torch(state.body_q).clone(),
                'body_twist_w':wp.to_torch(state.body_qd).clone(),
            }}, batch_size=[]))
        self.physical = torch.stack(rows)

    def test_zero_prediction_and_gradients_through_fk(self):
        rep = self.representation.double()
        state = rep.encode(self.physical.to(dtype=torch.float64))
        delta = torch.zeros(3, rep.prediction_dim, dtype=torch.float64, requires_grad=True)
        predicted = rep.apply_prediction(state, delta)
        torch.testing.assert_close(predicted, state)
        loss = rep.decode(predicted)['robot', 'body_pose_w'].square().sum() + rep.decode(predicted)['robot', 'body_twist_w'].square().sum()
        gradient, = torch.autograd.grad(loss, delta)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient[..., 12:].abs().sum(), 0)
        def forward(prediction):
            value = rep.decode(rep.apply_prediction(state, prediction))
            return value['robot', 'body_pose_w'], value['robot', 'body_twist_w']
        self.assertTrue(torch.autograd.gradcheck(forward, (delta,), fast_mode=True))

    def test_coordinate_and_integration_combinations(self):
        from newrl.algos.supermimic import MaximalCoordinatesConfig

        self.scene.control_dt = 0.02
        self.scene.config = SimpleNamespace(substeps=4)
        for config in (GeneralizedCoordinatesConfig, MaximalCoordinatesConfig):
            for integration in ("direct", "velocity"):
                with self.subTest(config=config.__name__, integration=integration):
                    rep = config(integration=integration).build(self.scene)
                    state = rep.encode(self.physical)
                    decoded = rep.decode(state)
                    for key in self.physical.keys(True, True):
                        torch.testing.assert_close(decoded[key], self.physical[key], atol=2e-6, rtol=2e-6)
                    self.assertEqual(rep.features(state).shape, (3, rep.feature_dim))
                    self.assertEqual(state['root_pose'].shape, (3, 7))
                    batched = rep.decode(state.unsqueeze(1).expand(3, 2))
                    self.assertEqual(batched['robot', 'body_pose_w'].shape, (3, 2, 4, 7))
                    prediction = torch.zeros(3, rep.prediction_dim)
                    prediction[..., 12 + len(rep.joint_names)] = 1
                    prediction.requires_grad_()
                    successor = rep.apply_prediction(state, prediction)
                    drift = 0 if integration == "direct" else 0.02 * (
                        state["joint_vel"] + 0.625 * torch.tensor([1., 0.])
                    )
                    torch.testing.assert_close(successor["joint_pos"], state["joint_pos"] + drift)
                    if integration == "velocity":
                        torch.testing.assert_close(
                            successor["root_pose"][..., :3],
                            state["root_pose"][..., :3] + 0.02 * state["root_twist"][..., :3],
                        )
                    if "link_pose" in state and integration == "velocity":
                        torch.testing.assert_close(
                            successor["link_pose"][..., :3],
                            state["link_pose"][..., :3] + 0.02 * state["link_twist"][..., :3],
                        )
                    loss = rep.compute_loss(successor, state, torch.ones(3, 1, dtype=torch.bool))
                    gradient, = torch.autograd.grad(loss, prediction)
                    self.assertTrue(torch.isfinite(gradient).all())

    def _scene_with_object_and_sensor(self):
        """The fixture robot plus a free box and a two-body contact sensor."""
        builder = newton.ModelBuilder()
        root = builder.add_link(label='pelvis', com=wp.vec3(.1, .03, -.04))
        builder.add_joint_free(child=root, label='root')
        arm = builder.add_link(label='arm', com=wp.vec3(.2, -.04, .02))
        hinge = builder.add_joint_revolute(parent=root, child=arm, axis=wp.vec3(0, 1, 0), label='hinge')
        builder.add_articulation([0, 1])
        box = builder.add_link(label='box', com=wp.vec3(.05, -.02, .01))
        builder.add_joint_free(child=box, label='box_root')
        builder.add_articulation([2])
        model = builder.finalize(device='cpu')
        q = torch.tensor([builder.joint_q_start[hinge]])
        robot = RobotEntity(
            joint_target_indices=None, default_position=None, root_q_indices=torch.arange(7).unsqueeze(0),
            body_indices=torch.arange(2).unsqueeze(0), joint_q_indices=q.unsqueeze(0), joint_qd_indices=q.unsqueeze(0),
            joint_names=('hinge',), body_names=('pelvis', 'arm'),
        )
        box_entity = SimpleNamespace(root_q_indices=torch.arange(8, 15).unsqueeze(0), body_names=('box',),
                                     body_indices=torch.tensor([[2]]))
        scene = SimpleNamespace(model=model, entities={'robot': robot, 'box': box_entity},
                                sensors={'hands': SimpleNamespace(body_ids=torch.tensor([[0, 1]]))})
        rows = []
        for i in range(3):
            state = model.state()
            joint_q, joint_qd = wp.to_torch(state.joint_q), wp.to_torch(state.joint_qd)
            joint_q[:3] = torch.tensor([i * .3, -.2, 1.])
            joint_q[3:7] = torch.tensor([.1, -.2, .3, .9]) / torch.tensor([.1, -.2, .3, .9]).norm()
            joint_q[8:11] = torch.tensor([.5, .1 * i, .4])
            joint_q[11:15] = torch.tensor([0., .2, 0., .98]) / torch.tensor([0., .2, 0., .98]).norm()
            joint_qd[:] = torch.linspace(-.4, .5, model.joint_dof_count)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            body_q, body_qd = wp.to_torch(state.body_q).clone(), wp.to_torch(state.body_qd).clone()
            rows.append(TensorDict({
                'robot': {'joint_pos': joint_q[q].clone(), 'joint_vel': joint_qd[[builder.joint_qd_start[hinge]]].clone(),
                          'body_pose_w': body_q[:2], 'body_twist_w': body_qd[:2],
                          'joint_torque': torch.tensor([4. - 3 * i])},
                'box': {'body_pose_w': body_q[2:], 'body_twist_w': body_qd[2:]},
                'hands': {'force_w': torch.tensor([[0., 3. * i, 20.], [1., 0., 0.]]),
                          'loaded': torch.tensor([True, i == 1]),
                          'last_air_time': torch.tensor([.1 * i, .4])},
            }, batch_size=[]))
        return scene, torch.stack(rows)

    def test_objects_sensor_fields_and_torque_in_the_state(self):
        from newrl.algos.supermimic import MaximalCoordinatesConfig

        scene, physical = self._scene_with_object_and_sensor()
        for config in (GeneralizedCoordinatesConfig, MaximalCoordinatesConfig):
            with self.subTest(config=config.__name__):
                fields = (('hands', 'force_w'), ('hands', 'loaded'), ('hands', 'last_air_time'))
                rep = config(objects=('box',), sensor_fields=fields, joint_torque=True).build(scene)
                self.assertLessEqual({('box', 'body_pose_w'), *fields, ('robot', 'joint_torque')}, rep.physical_fields)
                state = rep.encode(physical)
                decoded = rep.decode(state)
                for key in physical.keys(True, True):
                    torch.testing.assert_close(decoded[key], physical[key], atol=2e-6, rtol=2e-6)
                self.assertEqual(rep.features(state).shape, (3, rep.feature_dim))
                # Zero increments keep robot and object state; sensor readings are predicted outright.
                prediction = torch.zeros(3, rep.prediction_dim, requires_grad=True)
                successor = rep.apply_prediction(state, prediction)
                for key in ('root_pose', 'joint_pos', 'object_pose', 'object_twist'):
                    torch.testing.assert_close(successor[key], state[key])
                self.assertEqual(successor['sensor_force'].abs().max().item(), 0.0)
                self.assertEqual(successor['joint_torque'].abs().max().item(), 0.0)
                loss = rep.compute_loss(successor, state, torch.ones(3, 1, dtype=torch.bool))
                gradient, = torch.autograd.grad(loss, prediction)
                self.assertTrue(torch.isfinite(gradient).all())
                self.assertGreater(gradient[..., rep._robot_prediction_dim:].abs().sum(), 0)
        with self.assertRaisesRegex(ValueError, "Objects must be distinct"):
            GeneralizedCoordinatesConfig(objects=('robot',))
        with self.assertRaisesRegex(ValueError, "Unsupported sensor fields"):
            GeneralizedCoordinatesConfig(sensor_fields=(('hands', 'last_contact_pose_w'),))

    def test_task_preparation_independent_of_policy_observations(self):
        task = G1LAFAN1Tracking()
        task.output_physical_fields = (('robot', 'projected_gravity'),)
        task.output_mdp_fields = ('clip_end',)
        config = SuperMimicConfig(policy_obs_keys=('command',), critic_obs_keys=('proprio',))
        prepared = config.prepare_task(task)
        self.assertEqual(task.output_physical_fields, (('robot', 'projected_gravity'),))
        self.assertEqual(task.output_mdp_fields, ('clip_end',))
        self.assertEqual(set(prepared.output_physical_fields), set(config.representation.physical_fields) | {('robot', 'projected_gravity')})
        self.assertNotIn('reference', prepared.output_mdp_fields)
        self.assertIn('motion_t', prepared.output_mdp_fields)
        prepared.mdp.observations.clear()
        self.assertTrue(task.mdp.observations)
        other = SuperMimicConfig(policy_obs_keys=(), critic_obs_keys=()).prepare_task(task)
        self.assertEqual(other.output_physical_fields, prepared.output_physical_fields)

    def test_build_rejects_missing_outputs_and_unsupported_fields(self):
        from newrl.core.mdp import ObservationGroup
        from newrl.mdp.observations import JointPosition

        cfg = SuperMimicConfig(residual_action=False, policy_obs_keys=('state',), critic_obs_keys=('state',),
                              actor_hidden=(16,), critic_hidden=(16,), wm_hidden=(16,), wm_observations={})
        mdp = MDP(observations={'state':ObservationGroup({'q':JointPosition('robot')})})._initialize(self.scene)
        env = SimpleNamespace(scene=self.scene, mdp=mdp, device=torch.device('cpu'), action_dim=2,
                              config=SimpleNamespace(output_physical_fields=(), terrain='plane', randomization=None), output_mdp_fields=())
        with self.assertRaisesRegex(ValueError, 'prepare_task'):
            cfg.build(env)
        env.config.output_physical_fields = cfg.representation.physical_fields
        env.output_mdp_fields = env.mdp.replay_fields
        learner = cfg.build(env)
        self.assertIsNot(learner.mdp, env.mdp)
        self.assertEqual(learner.mdp.observations.keys(), env.mdp.observations.keys())
        env.mdp = MDP(observations={'state':SimpleNamespace(terms=(('bad', SimpleNamespace(physical_fields={('robot', 'joint_torque')})),))})
        with self.assertRaisesRegex(ValueError, 'joint_torque'):
            cfg.build(env)

    def test_trainer_uses_prepared_task_for_env_logger_and_checkpoint(self):
        from newrl.commands import train as module
        from newrl.core.configs import EnvironmentConfig

        policy = Mock()
        policy.train_op.return_value = {}
        # The NaN guard inspects learner state after each update.
        policy.named_parameters.return_value = policy.named_buffers.return_value = []
        original = EnvironmentConfig(name='test-task')
        prepare = Mock(side_effect=SuperMimicConfig().prepare_task)
        algorithm = SimpleNamespace(name='test-algo', update_every=2, prepare_task=prepare, build=lambda _: policy)
        cfg = module.TrainConfig(task=original, algo=algorithm, iterations=1,
                                 checkpoint_interval=1, compile_policy=False,
                                 memory_profile_iters=0, discard_unused_obs=False)
        carry, batch = TensorDict({}, [2]), TensorDict({}, [2, 2])
        env = SimpleNamespace(device=torch.device('cpu'), mdp=SimpleNamespace(rewards={}),
                              reset=lambda: carry, describe=lambda: 'test environment')
        from newrl.core.learners import CollectionStats
        warmup = CollectionStats(10, [(4, {"train/episodes": 1}), (8, {"train/episodes": 2})])
        stats = CollectionStats(4, [(2, {"train/episodes": 3})])
        cfg.episode_log_interval = 2
        with ExitStack() as stack:
            construct = stack.enter_context(patch.object(module, 'StatefulEnvironment', return_value=env))
            logger = stack.enter_context(patch.object(module, '_make_logger'))
            save = stack.enter_context(patch.object(module, '_save_checkpoint', return_value=Path('/tmp/test-checkpoint.pt')))
            policy.collect.return_value = (carry, stats)
            policy.warmup.return_value = (carry, warmup)
            stack.enter_context(patch.object(module, 'setproctitle'))
            stack.enter_context(redirect_stdout(StringIO()))
            module.train.__wrapped__(cfg)
        prepare.assert_called_once_with(original)
        prepared = construct.call_args.args[0]
        self.assertEqual(prepared.output_physical_fields, SuperMimicConfig().representation.physical_fields)
        self.assertIs(logger.call_args.args[0].task, prepared)
        self.assertEqual(policy.episode_stats.interval, 2)
        rows = [call.args[0] for call in logger.return_value.log.call_args_list]
        self.assertEqual([row["env_frames"] for row in rows], [4, 8, 12, 14])
        self.assertEqual([row.get("train/episodes") for row in rows], [1, 2, 3, None])
        self.assertEqual(save.call_args.args[-1], 14)
        self.assertIs(save.call_args.args[2].task, prepared)
        self.assertEqual(original.output_physical_fields, ())


if __name__ == '__main__': unittest.main()
