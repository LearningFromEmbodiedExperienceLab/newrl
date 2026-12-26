"""CPU regression tests for MDP terms."""

import math
import unittest
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from newrl.core.scene import RobotEntity
from newrl.core.mdp import MDP, ObservationGroup, RewardBounds, RewardGroup
from newrl.mdp.metrics import BodyContactCount
from newrl.mdp.episode_ends import HeightTermination, TiltTermination, Timeout
from newrl.mdp.observations import BodyHeight, BodyLinearVelocity, ProjectedGravity
from newrl.mdp.rewards import (
    ActionRate,
    UndesiredContact,
    BodyAngularVelocity2,
    BodyLinearVelocity2,
    BodyUpright,
    RaibertHeuristic,
    SoftLandingForce,
    SoftLandingSpeed,
    StanceFootTilt,
    FeetAirTimeInRange,
    FeetAirTimeOnContact,
    FootSlip,
    JointAcc2,
    JointDeviation2,
    JointEnergy1,
    JointVel2,
    _JointTerm,
)
from newrl.tasks.locomotion.terms import TrackVelocity, VelocityCommandError


class MDPTests(unittest.TestCase):
    def test_contact_penalty_and_termination(self):
        from newrl.mdp.episode_ends import IllegalContact
        from newrl.mdp.rewards import UndesiredContact

        physical = TensorDict({"calves": {"loaded": torch.tensor([
            [False, False, False, False], [True, False, True, False],
        ])}}, [2])
        state = TensorDict({}, [2])
        penalty = UndesiredContact("calves", weight=0.5)
        ending = IllegalContact("calves")
        torch.testing.assert_close(penalty(physical, state), torch.tensor([[0.0], [-1.0]]))
        torch.testing.assert_close(ending(physical, state), torch.tensor([[False], [True]]))
        self.assertEqual(penalty.physical_fields, frozenset({("calves", "loaded")}))
        self.assertEqual(ending.physical_fields, penalty.physical_fields)

    def test_stance_foot_tilt_uses_sensor_order_and_ignores_swing(self):
        sensor = SimpleNamespace(
            config=SimpleNamespace(entity="robot"), local_indices=(2, 0),
            body_ids=torch.zeros(1, 2, dtype=torch.long),
        )
        scene = SimpleNamespace(sensors={"feet": sensor}, resolve_physical_fields=lambda _: None)
        term = StanceFootTilt("feet", weight=2.0, tolerance_deg=10.0)._initialize(scene)
        # Gravity in each foot frame. Body 1 is outside the sensor.
        angles = torch.deg2rad(torch.tensor([
            [80., 90., 0.], [0., 90., 8.], [0., 90., 30.], [30., 90., -30.], [60., 90., 60.],
        ]))
        gravity = torch.stack((angles.sin(), torch.zeros_like(angles), -angles.cos()), -1)
        loaded = torch.tensor([[True, False], [True, True], [True, False], [True, True], [False, False]])
        physical = TensorDict({"robot": {"projected_gravity": gravity}, "feet": {"loaded": loaded}}, [5])
        penalty = -2.0 * (math.cos(math.radians(10)) - math.cos(math.radians(30)))
        expected = torch.tensor([0., 0., penalty, 2 * penalty, 0.])
        torch.testing.assert_close(term(physical, TensorDict({}, [5])), expected[:, None])
        self.assertEqual(term.bounds.step, (-4.0 * (1.0 + math.cos(math.radians(10))), 0.0))
        self.assertEqual(term.physical_fields, frozenset({("robot", "projected_gravity"), ("feet", "loaded")}))
        with self.assertRaises(ValueError):
            StanceFootTilt("feet", weight=1.0, tolerance_deg=-1.0)

    def test_soft_landing_penalizes_excess_over_threshold(self):
        sensor = SimpleNamespace(
            config=SimpleNamespace(entity="robot"),
            body_names=("left_foot", "right_foot", "base"),
            body_ids=torch.zeros(2, 3),
            find_bodies=lambda names, preserve_order=False: (
                [i for i, name in enumerate(("left_foot", "right_foot", "base"))
                 if name != "base"] if names == ".*_foot" else [0, 1, 2],
                None,
            ),
        )
        scene = SimpleNamespace(
            resolve_physical_fields=lambda _: None,
            sensors={"feet": sensor},
        )
        physical = TensorDict({
            "feet": {"impact_force_w": torch.tensor([
                [[3.0, 4.0, 0.0], [0.0, 0.0, 12.0], [100.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [8.0, 0.0, 0.0]],
            ])},
        }, [2])
        state = TensorDict({}, [2])
        all_bodies = SoftLandingForce("feet", weight=0.5, threshold=0.0)._initialize(scene)
        torch.testing.assert_close(all_bodies(physical, state), torch.tensor([[-58.5], [-4.0]]))
        feet = SoftLandingForce("feet", weight=1.0, threshold=0.0, body_names=".*_foot")._initialize(scene)
        torch.testing.assert_close(feet(physical, state), torch.tensor([[-17.0], [0.0]]))
        excess = SoftLandingForce("feet", weight=1.0, threshold=10.0)._initialize(scene)
        torch.testing.assert_close(excess(physical, state), torch.tensor([[-92.0], [0.0]]))
        self.assertEqual(feet.physical_fields, frozenset({("feet", "impact_force_w")}))
        with self.assertRaisesRegex(ValueError, "does not match"):
            SoftLandingForce("feet", entity="parcel", weight=1.0, threshold=0.0)._initialize(scene)

    def test_soft_landing_velocity_penalizes_downward_touchdown_speed(self):
        config = SimpleNamespace(entity="robot", body_names=("left_foot", "right_foot"), track_first_contact=True)
        sensor = SimpleNamespace(
            config=config,
            track_history=True,
            body_ids=torch.zeros(2, 2),
            find_bodies=lambda names, preserve_order=False: (
                [0, 1] if names == ".*_foot" else [0, 1, 2],
                None,
            ),
        )
        robot = RobotEntity(
            joint_names=(), joint_q_indices=None, joint_qd_indices=None, joint_target_indices=None,
            root_q_indices=None, default_position=None,
            body_names=("base", "left_foot", "right_foot"),
            body_indices=torch.tensor([[0, 1, 2]]),
        )
        scene = SimpleNamespace(
            resolve_physical_fields=lambda _: None,
            sensors={"feet": sensor},
            entities={"robot": robot},
        )
        term = SoftLandingSpeed("feet", weight=2.0, body_names=".*_foot")._initialize(scene)
        physical = TensorDict({
            "robot": {"body_twist_w": torch.tensor([
                [[0.0] * 6, [0.0, 0.0, 2.0, 0.0, 0.0, 0.0], [-1.0, 0.0, -3.0, 0.0, 0.0, 0.0]],
                [[0.0] * 6, [-2.0, 0.0, -1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.5, 0.0, 0.0, 0.0]],
            ])},
            "feet": {"first_contact": torch.tensor([[False, True], [True, False]])},
        }, [2])
        state = TensorDict({}, [2])
        # World z down is negative; upward speed at touchdown is clipped to zero.
        torch.testing.assert_close(term(physical, state), torch.tensor([[-18.0], [-2.0]]))
        physical.set(("feet", "first_contact"), physical["feet", "first_contact"].unsqueeze(-1))
        torch.testing.assert_close(term(physical, state), torch.tensor([[-18.0], [-2.0]]))
        deadband = SoftLandingSpeed("feet", weight=2.0, threshold=2.0, body_names=".*_foot")._initialize(scene)
        # Batch 0: vz=-3 -> excess 1 -> 1; batch 1: vz=-1 -> zero excess below deadband.
        torch.testing.assert_close(deadband(physical, state), torch.tensor([[-2.0], [0.0]]))
        self.assertEqual(
            term.physical_fields,
            frozenset({("feet", "first_contact"), ("robot", "body_twist_w")}),
        )

    def test_body_upright_is_clamped_cosine(self):
        scene = SimpleNamespace(
            resolve_physical_fields=lambda _: None,
            entities={
                "robot": RobotEntity(
                    joint_names=(), joint_q_indices=None, joint_qd_indices=None, joint_target_indices=None, root_q_indices=None,
                    default_position=None,
                    body_names=("robot/torso_link",),
                    body_indices=torch.zeros(1, 1, dtype=torch.long),
                )
            }
        )
        reward = BodyUpright("robot", "torso_link", weight=2.0)._initialize(scene)
        state = TensorDict({}, [3])
        gravity = torch.tensor([[[0.0, 0.0, -1.0]], [[0.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]]])
        physical = TensorDict({"robot": {"projected_gravity": gravity}}, [3])
        torch.testing.assert_close(reward(physical, state), torch.tensor([[2.0], [0.0], [0.0]]))
        self.assertEqual(reward.bounds.step, (0.0, 2.0))
        self.assertEqual(reward.physical_fields, frozenset({("robot", "projected_gravity")}))

    def test_velocity_independent_resampling_and_replay(self):
        from newrl.tasks.locomotion.mdp import VelocityMDP

        mdp = VelocityMDP(heading_probability=0)
        state = mdp.initial_state(512, 1, torch.device('cpu'))
        selected = torch.ones(512, 1, dtype=torch.bool)
        mdp._sample_command(state, selected, reset=True)
        original = state.clone()
        self.assertTrue(((state['heading_gain'] >= 0.5) & (state['heading_gain'] <= 1.0)).all())
        first = state.clone()
        second = state.clone()
        selected[::2] = False
        mdp._sample_command(first, selected)
        mdp._sample_command(second, selected)
        torch.testing.assert_close(first, second)
        torch.testing.assert_close(first[::2], original[::2])
        xy = (first['velocity_command'][:, :2] != original['velocity_command'][:, :2]).any(-1)
        yaw = first['velocity_command'][:, 2] != original['velocity_command'][:, 2]
        torch.testing.assert_close(first['heading_gain'][~yaw], original['heading_gain'][~yaw])
        self.assertTrue((first['heading_gain'][yaw] != original['heading_gain'][yaw]).all())
        self.assertTrue((xy & ~yaw).any())
        self.assertTrue((yaw & ~xy).any())
        self.assertTrue((xy & yaw).any())
        self.assertTrue((~xy & ~yaw & selected[:, 0]).any())

    def test_velocity_heading_reset_step_and_wrap(self):
        from newrl.tasks.locomotion.mdp import VelocityMDP
        from newrl.utils.math import quat_from_yaw

        mdp = VelocityMDP(heading_probability=1, heading_gain=(2., 2.), yaw_rate=(-1., 1.))
        mdp._root_body_index = 0
        state = mdp.initial_state(2, 1, torch.device('cpu'))
        state['heading_mode'][:] = True
        state['heading_gain'][:] = 2.
        state['heading_target'][:] = torch.tensor([[-3.0], [1.0]])
        state['command_steps_left'][:] = 4
        pose = torch.zeros(2, 1, 7)
        pose[:, 0, 3:] = quat_from_yaw(torch.tensor([3.0, 0.0]))
        physical = TensorDict({'robot': {'body_pose_w': pose}}, [2])
        reset = mdp.finalize_reset(physical, state, torch.tensor([0]))
        self.assertAlmostEqual(reset['velocity_command'][0, 2].item(), 2 * (2 * torch.pi - 6), places=5)
        torch.testing.assert_close(reset[1], state[1])
        successor, transition = mdp.step(physical, reset, torch.zeros(2, 1))
        self.assertEqual(successor['velocity_command'][1, 2].item(), 1.)
        torch.testing.assert_close(transition['velocity_command'], reset['velocity_command'])
        self.assertIn(('robot', 'body_pose_w'), mdp.physical_fields)

    def test_history_updates_only_on_step_and_retains_imagination_gradients(self):
        robot = RobotEntity(
            joint_target_indices=None, body_indices=None, root_q_indices=None, default_position=None,
            joint_q_indices=torch.zeros(1, 2, dtype=torch.long), joint_qd_indices=torch.zeros(1, 2, dtype=torch.long),
            joint_names=('robot/a', 'robot/b'), body_names=(),
        )
        mdp = MDP(
            rewards={'regularization': RewardGroup({'acceleration': JointAcc2(1.)})},
            truncations={'timeout': Timeout(3)},
        )
        self.assertIn('previous_joint_vel', mdp.replay_fields)
        mdp = mdp._initialize(SimpleNamespace(entities={'robot': robot}, control_dt=.5))
        initial = mdp.initial_state(2, 2, torch.device('cpu'))
        first_velocity = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
        physical = TensorDict({'robot': {'joint_vel': first_velocity}}, [2])
        state, transition = mdp.step(physical, initial, torch.zeros(2, 2))
        torch.testing.assert_close(transition['reward', 'regularization'], torch.zeros(2, 1))
        torch.testing.assert_close(state['previous_joint_vel'], first_velocity)
        self.assertIn('previous_joint_vel', mdp.replay_fields)
        torch.testing.assert_close(initial['previous_joint_vel'], torch.zeros(2, 2))
        physical = TensorDict({'robot': {'joint_vel': first_velocity.detach() + torch.tensor([1., 2.])}}, [2])
        decision = state.clone()
        decision['action'] = torch.zeros(2, 2)
        original = decision.clone()
        for compute in (mdp.compute_reward, mdp.compute_observation, mdp.compute_termination, mdp.compute_truncation):
            first, second = compute(physical, decision), compute(physical, decision)
            torch.testing.assert_close(first, second)
            torch.testing.assert_close(decision, original)
        reward = mdp.compute_reward(physical, decision)['regularization']
        torch.testing.assert_close(reward, torch.full((2, 1), -20.))
        reward.sum().backward()
        torch.testing.assert_close(first_velocity.grad, torch.tensor([[8., 16.], [8., 16.]]))
        reset, _ = mdp.prepare_reset(state, torch.tensor([0]))
        torch.testing.assert_close(reset['previous_joint_vel'][0], torch.zeros(2))
        torch.testing.assert_close(reset[1], state[1])

    def test_finalize_reset_seeds_history_and_preserves_other_worlds(self):
        from newrl.mdp.observations import JointVelocity
        mdp = MDP()
        robot = SimpleNamespace(joint_q_indices=torch.zeros(3, 2, dtype=torch.long),
                                joint_qd_indices=torch.zeros(3, 2, dtype=torch.long),
                                model_parameters={}, body_names=())
        reader = JointVelocity("robot")._initialize(SimpleNamespace(entities={"robot": robot}))
        mdp._history = {"previous_joint_vel": reader}
        initial = mdp.initial_state(3, 2, torch.device("cpu"))
        initial["previous_joint_vel"].fill_(9)
        initial["episode_step"].fill_(7)
        original = initial.clone()
        ids = torch.tensor([0, 2])
        prepared, _ = mdp.prepare_reset(initial, ids)
        velocity = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], requires_grad=True)
        physical = TensorDict({"robot": {"joint_vel": velocity}}, [3])
        prepared_copy = prepared.clone()
        final = mdp.finalize_reset(physical, prepared, ids)
        torch.testing.assert_close(initial, original)
        torch.testing.assert_close(prepared, prepared_copy)
        torch.testing.assert_close(final[1], original[1])
        torch.testing.assert_close(final["previous_joint_vel"][ids], velocity[ids])
        self.assertEqual(final["episode_step"].flatten().tolist(), [0, 7, 0])
        final["previous_joint_vel"].sum().backward()
        torch.testing.assert_close(velocity.grad, torch.tensor([[1., 1.], [0., 0.], [1., 1.]]))

    def test_velocity_rewards_use_old_command_and_endings_use_new_command(self):
        from newrl.tasks.locomotion.mdp import VelocityMDP

        def command(physical, state):
            return state['velocity_command']
        command.shape = torch.Size((3,))
        command.physical_fields = frozenset()
        def reward(physical, state):
            return -(physical['velocity'] - state['velocity_command']).square().sum(-1, keepdim=True)
        def ending(physical, state):
            return state['velocity_command'][..., :1] < 2
        mdp = VelocityMDP(
            hold_steps=1, heading_probability=0, xy_resample_probability=1, yaw_resample_probability=1,
            observations={'command': ObservationGroup({'command': command})},
            rewards={'tracking': RewardGroup({'tracking': reward})}, terminations={'new_command': ending},
        )
        state = mdp.initial_state(2, 2, torch.device('cpu'))
        state['velocity_command'] = torch.tensor([[7., 8., 9.], [7., 8., 9.]])
        state['command_steps_left'][:] = 1
        original = state.clone()
        successor, transition = mdp.step(TensorDict({'velocity': state['velocity_command'].clone()}, [2]), state, torch.ones(2, 2))
        torch.testing.assert_close(state, original)
        torch.testing.assert_close(transition['reward', 'tracking'], torch.zeros(2, 1))
        torch.testing.assert_close(transition['velocity_command'], state['velocity_command'])
        torch.testing.assert_close(transition['observation', 'command'], successor['velocity_command'])
        self.assertTrue(transition['terminated'].all())
        self.assertTrue((successor['episode_step'] == 1).all())

    def test_scalar_shapes_for_multidimensional_batches(self):
        mdp = MDP(truncations={"timeout": Timeout(3)})
        state = TensorDict(
            {
                "episode_step": torch.tensor([[[2], [3], [4]], [[1], [2], [3]]]),
                "action_history": torch.zeros(2, 3, 1, 2),
            },
            batch_size=[2, 3],
        )
        physical = TensorDict({}, batch_size=[2, 3])
        original = state.clone()
        successor, result = mdp.step(physical, state, torch.zeros(2, 3, 2))
        self.assertEqual(list(result["reward"].keys()), [])
        for key in ("terminated", "truncated", "done"):
            self.assertEqual(result[key].shape, (2, 3, 1))
        torch.testing.assert_close(result["truncated"], successor["episode_step"] >= 3)
        torch.testing.assert_close(successor["episode_step"], state["episode_step"] + 1)
        torch.testing.assert_close(state, original)

    def test_fall_and_observations_share_only_current_physical_features(self):
        scene = SimpleNamespace(
            resolve_physical_fields=lambda _: None,
            entities={
                "robot": RobotEntity(
                    joint_names=(), joint_q_indices=None, joint_qd_indices=None, joint_target_indices=None, root_q_indices=None,
                    default_position=None,
                    body_names=("robot/base",),
                    body_indices=torch.zeros(1, 1, dtype=torch.long),
                )
            }
        )
        mdp = MDP(
            observations={
                "state": ObservationGroup(
                    {
                        "height": BodyHeight("robot", "base"),
                        "gravity": ProjectedGravity("robot", "base"),
                    }
                )
            },
            terminations={
                "height": HeightTermination(BodyHeight("robot", "robot/base")),
                "tilt": TiltTermination("robot", "robot/base"),
            },
        )._initialize(scene)
        mdp_state = mdp.initial_state(1, 1, torch.device("cpu"))
        pose = torch.tensor([[[0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 1.0]]])
        gravity = torch.tensor([[[0.0, 0.0, -1.0]]])
        physical_state = TensorDict(
            {"robot": {"body_pose_w": pose, "projected_gravity": gravity}},
            batch_size=[1],
        )
        action = torch.zeros(1, 1)
        next_mdp_state, first = mdp.step(physical_state, mdp_state, action)
        self.assertFalse(first["terminated"].item())
        pose[..., 2] = 0.2
        _, second = mdp.step(physical_state, next_mdp_state, action)
        self.assertTrue(second["terminated"].item())
        torch.testing.assert_close(
            second["observation", "state"][:, :1], torch.tensor([[0.2]])
        )
        pose[..., 2] = 0.7
        gravity[..., 2] = 1.0
        self.assertFalse(mdp.terminations["height"](physical_state, mdp_state).item())
        self.assertTrue(mdp.terminations["tilt"](physical_state, mdp_state).item())
        mdp_state["spawn_height"] = torch.tensor([[0.5]])
        self.assertTrue(mdp.terminations["height"](physical_state, mdp_state).item())

    def test_reward_groups_concatenate_terms_in_definition_order(self):
        def reward(value):
            def term(physical_state, mdp_state):
                return torch.full((*mdp_state.batch_size, 1), value)

            term.bounds = RewardBounds(value, value)
            return term

        mdp = MDP(
            rewards={
                "task": RewardGroup({"forward": reward(1.0), "yaw": reward(0.5)}),
                "regularization": RewardGroup({"action_rate": reward(-0.25)}),
            }
        )._initialize(SimpleNamespace())
        mdp_state = mdp.initial_state(2, 1, torch.device("cpu"))
        physical_state = TensorDict({}, batch_size=[2])
        _, transition = mdp.step(physical_state, mdp_state, torch.zeros(2, 1))
        torch.testing.assert_close(
            transition["reward", "task"], torch.tensor([[1.0, 0.5], [1.0, 0.5]])
        )
        torch.testing.assert_close(
            transition["reward", "regularization"], torch.full((2, 1), -0.25)
        )
        with self.assertRaises(ValueError):
            ObservationGroup({})


class MetricTests(unittest.TestCase):
    def mdp(self, **overrides):
        return MDP(
            rewards={"tracking": RewardGroup({"contact": UndesiredContact("feet", weight=0.5)})},
            metrics={
                "feet_contact": BodyContactCount("feet"),
                # A reward term is a metric term, so the same term can do both.
                "contact_penalty": UndesiredContact("feet", weight=0.5),
            },
            truncations={"timeout": Timeout(4)},
            **overrides,
        )

    def bind(self, mdp):
        scene = SimpleNamespace(
            resolve_physical_fields=lambda _: None,
            sensors={"feet": SimpleNamespace(body_ids=torch.zeros(2, 4))},
        )
        return mdp._initialize(scene)

    def physical(self):
        loaded = torch.tensor([
            [True, True, False, False], [True, False, True, True],
        ])
        # Touchdowns are the new contacts, not every foot that is still loaded.
        first_contact = torch.tensor([
            [True, False, False, True], [False, False, True, False],
        ])
        return TensorDict({"feet": {"loaded": loaded, "first_contact": first_contact}}, [2])

    def test_metrics_are_scored_like_rewards_and_reported_per_name(self):
        mdp = self.bind(self.mdp())
        state = mdp.initial_state(2, 1, torch.device("cpu"))
        _, transition = mdp.step(self.physical(), state, torch.zeros(2, 1))
        metrics = transition["metrics"]
        self.assertEqual(set(metrics.keys()), {"feet_contact", "contact_penalty"})
        torch.testing.assert_close(metrics["feet_contact"], torch.tensor([[2.0], [1.0]]))
        # The shared term reports exactly what it scored as a reward.
        torch.testing.assert_close(metrics["contact_penalty"], transition["reward", "tracking"])

    def test_metric_requirements_join_the_read_plan(self):
        mdp = self.bind(MDP(metrics={"feet_contact": BodyContactCount("feet")}))
        self.assertIn(("feet", "first_contact"), mdp.physical_fields)

    def test_scoring_without_observations_omits_metrics(self):
        mdp = self.bind(self.mdp())
        state = mdp.initial_state(2, 1, torch.device("cpu"))
        # The planner path (rollout_rewards) scores rewards and endings only.
        _, transition = mdp.step(self.physical(), state, torch.zeros(2, 1), observe=False)
        self.assertNotIn("metrics", transition.keys())
        self.assertIn("reward", transition.keys())

    def test_an_unbound_metric_and_a_mis_shaped_one_raise(self):
        with self.assertRaisesRegex(RuntimeError, "Bind the contact count metric"):
            BodyContactCount("feet")(self.physical(), TensorDict({}, [2]))
        mdp = self.bind(MDP(metrics={"wide": lambda physical, state: torch.zeros(2, 3)}))
        with self.assertRaisesRegex(ValueError, "wide"):
            mdp.compute_metrics(self.physical(), TensorDict({}, [2]))


class RewardRangeTests(unittest.TestCase):
    def test_body_velocity_penalties_select_bodies_and_frame_components(self):
        batch_size = (2, 3)
        robot = RobotEntity(
            joint_names=(), joint_q_indices=None, joint_qd_indices=None, joint_target_indices=None, root_q_indices=None,
            default_position=None,
            body_names=("robot/base", "robot/ignored", "robot/foot"),
            body_indices=torch.zeros(2, 3, dtype=torch.long),
        )
        robot.root_body_index = lambda model: 0
        scene = SimpleNamespace(model=None, entities={"robot": robot})
        linear = BodyLinearVelocity2(
            "robot", ("base", "foot"), weight=2.0, axis=(0.0, 0.0, 1.0), frame="body"
        )._initialize(scene)
        angular = BodyAngularVelocity2(
            "robot", "base", weight=0.5, axis=(1.0, 1.0, 0.0), frame="body"
        )._initialize(scene)
        world = BodyLinearVelocity2(
            "robot", "base", weight=2.0, axis=(0.0, 0.0, 1.0)
        )._initialize(scene)
        twist = torch.tensor(
            [[1, 2, 3, 4, 5, 6], [100] * 6, [3, 4, 5, 0, 0, 0]],
            dtype=torch.float32,
        ).expand(*batch_size, -1, -1)
        pose = torch.zeros(*batch_size, 3, 7)
        pose[..., 3] = 2 ** -0.5
        pose[..., 6] = 2 ** -0.5
        physical = TensorDict(
            {"robot": {"body_twist_w": twist, "body_pose_w": pose}},
            batch_size=batch_size,
        )
        torch.testing.assert_close(
            linear(physical, None), torch.full((*batch_size, 1), -40.0)
        )
        torch.testing.assert_close(
            angular(physical, None), torch.full((*batch_size, 1), -26.0)
        )
        torch.testing.assert_close(
            world(physical, None), torch.full((*batch_size, 1), -18.0)
        )
        self.assertEqual(world.physical_fields, {("robot", "body_twist_w")})
        self.assertEqual(
            linear.physical_fields, {("robot", "body_twist_w"), ("robot", "body_pose_w")}
        )
        self.assertEqual(angular.bounds.step, (-float("inf"), 0.0))
        self.assertEqual(
            BodyLinearVelocity2("robot", "base", -1.0).bounds.step, (0.0, float("inf"))
        )
        self.assertEqual(
            BodyAngularVelocity2("robot", "base", 1.0, axis=(0.0, 0.0, 0.0)).bounds.step,
            (0.0, 0.0),
        )

    def test_yaw_velocity_uses_the_entity_root(self):
        robot = RobotEntity(
            joint_names=(), joint_q_indices=None, joint_qd_indices=None, joint_target_indices=None, root_q_indices=None,
            default_position=None,
            body_names=("robot/base", "robot/foot"),
            body_indices=torch.zeros(1, 2, dtype=torch.long),
        )
        robot.root_body_index = lambda model: 0
        scene = SimpleNamespace(model=None, entities={"robot": robot})
        term = BodyLinearVelocity("robot", "foot", frame="yaw")._initialize(scene)
        twist = torch.zeros(1, 2, 6)
        twist[:, 1, :3] = torch.tensor([1.0, 0.0, 0.5])
        pose = torch.zeros(1, 2, 7)
        pose[..., 6] = 1.0
        half = 2 ** -0.5
        pose[:, 0, 5] = half
        pose[:, 0, 6] = half
        pose[:, 1, 3] = 1.0
        pose[:, 1, 6] = 0.0
        physical = TensorDict({"robot": {"body_twist_w": twist, "body_pose_w": pose}}, [1])
        torch.testing.assert_close(term(physical, None), torch.tensor([[[0.0, -1.0, 0.5]]]))

    def test_raibert_target_leads_the_neutral_point_by_half_a_stance(self):
        neutral = torch.tensor([[0.4, 0.2], [-0.4, -0.2]])
        term = RaibertHeuristic(
            "feet", weight=2.0, stance_time=0.5, _root=0, _indices=torch.tensor([1, 2]),
            _nominal=neutral,
        )
        self.assertEqual(term.bounds.step, (-float("inf"), 0.0))
        # Root yaw is +90°, so a yaw-frame offset (x, y) is world (-y, x).
        half = 2 ** -0.5
        pose = torch.zeros(1, 3, 7)
        pose[:, 0, 5] = half
        pose[:, 0, 6] = half
        # Commanded vx = 1 shifts both feet forward by stance_time/2 * vx = 0.25.
        target = neutral + torch.tensor([0.25, 0.0])
        world = torch.stack((-target[:, 1], target[:, 0], torch.zeros(2)), dim=-1)
        pose[:, 1:, :3] = world
        physical = TensorDict({"robot": {"body_pose_w": pose}}, [1])
        command = TensorDict({"velocity_command": torch.tensor([[1.0, 0.0, 0.0]])}, [1])
        torch.testing.assert_close(term(physical, command), torch.zeros(1, 1), atol=1e-5, rtol=1e-5)
        # Feet left at the neutral point pay the squared lead, twice, times the weight.
        neutral_world = torch.stack((-neutral[:, 1], neutral[:, 0], torch.zeros(2)), dim=-1)
        pose[:, 1:, :3] = neutral_world
        torch.testing.assert_close(term(physical, command), torch.tensor([[-0.25]]))
        # A positive yaw rate swings the target by ω × p_nom over half a stance.
        yaw_rate = torch.tensor([[0.0, 0.0, 2.0]])
        lead = 0.25 * torch.stack((-2.0 * neutral[:, 1], 2.0 * neutral[:, 0]), dim=-1)
        turned = neutral + lead
        turned_world = torch.stack((-turned[:, 1], turned[:, 0], torch.zeros(2)), dim=-1)
        pose[:, 1:, :3] = turned_world
        command = TensorDict({"velocity_command": yaw_rate}, [1])
        torch.testing.assert_close(term(physical, command), torch.zeros(1, 1), atol=1e-5, rtol=1e-5)
        with self.assertRaisesRegex(ValueError, "stance_time"):
            RaibertHeuristic("feet", weight=1.0, stance_time=0.0)

    def test_anchor_velocity_uses_the_anchor_heading(self):
        robot = RobotEntity(
            joint_names=(), joint_q_indices=None, joint_qd_indices=None, joint_target_indices=None, root_q_indices=None,
            default_position=None,
            body_names=("robot/base", "robot/foot"),
            body_indices=torch.zeros(1, 2, dtype=torch.long),
        )
        robot.root_body_index = lambda model: 0
        scene = SimpleNamespace(model=None, entities={"robot": robot})
        term = BodyLinearVelocity("robot", "foot", frame="anchor")._initialize(scene)
        # The anchor frame needs no body pose: the heading comes from mdp_state.
        self.assertEqual(term.physical_fields, frozenset({("robot", "body_twist_w")}))
        twist = torch.zeros(1, 2, 6)
        twist[:, 1, :3] = torch.tensor([1.0, 0.0, 0.5])
        physical = TensorDict({"robot": {"body_twist_w": twist}}, [1])
        anchor = TensorDict({"anchor_pose": torch.tensor([[3.0, -2.0, 0.4, torch.pi / 2]])}, [1])
        torch.testing.assert_close(
            term(physical, anchor), torch.tensor([[[0.0, -1.0, 0.5]]]), atol=1e-6, rtol=1e-6,
        )
        with self.assertRaisesRegex(KeyError, "anchor_pose"):
            term(physical, TensorDict({}, [1]))

    def test_anchor_points_round_trip(self):
        from newrl.mdp.anchor import points_to_anchor
        from newrl.utils.math import yaw_rotate

        pose = torch.tensor([[1.0, 2.0, 0.3, 0.7], [-1.0, 0.5, 0.0, -2.5]])
        state = TensorDict({"anchor_pose": pose}, [2])
        local = torch.randn(2, 3, 3)
        world = pose[:, None, :3] + yaw_rotate(pose[:, None, 3].expand(2, 3), local)
        torch.testing.assert_close(points_to_anchor(world, state), local, atol=1e-5, rtol=1e-5)

    def test_track_velocity_auto_scale_peaks_at_standstill(self):
        robot = RobotEntity(
            joint_names=(), joint_q_indices=None, joint_qd_indices=None, joint_target_indices=None,
            root_q_indices=None, default_position=None,
            body_names=("robot/base",),
            body_indices=torch.zeros(1, 1, dtype=torch.long),
        )
        scene = SimpleNamespace(model=None, entities={"robot": robot})
        term = TrackVelocity(
            BodyLinearVelocity("robot", "base"), slice(0, 2), weight=2.0, sigma=0.5, auto_scale=True,
        )._initialize(scene)
        physical = TensorDict({"robot": {"body_twist_w": torch.zeros(2, 1, 6)}}, [2])
        command = TensorDict(
            {"velocity_command": torch.tensor([[1.0, 0.0, 0.0], [0.1, 0.0, 0.0]])}, [2],
        )
        # cmd=1: √2 > 0.5, σ²=2, e²=1 → 2 exp(-1/2). cmd=0.1: floor σ=0.5, e²=0.01 → 2 exp(-0.04).
        torch.testing.assert_close(
            term(physical, command),
            torch.tensor([[2.0 * math.exp(-0.5)], [2.0 * math.exp(-0.04)]]),
        )

    def test_velocity_command_error_slope_is_constant(self):
        robot = RobotEntity(
            joint_names=(), joint_q_indices=None, joint_qd_indices=None, joint_target_indices=None,
            root_q_indices=None, default_position=None,
            body_names=("robot/base",),
            body_indices=torch.zeros(1, 1, dtype=torch.long),
        )
        scene = SimpleNamespace(model=None, entities={"robot": robot})
        term = VelocityCommandError(
            BodyLinearVelocity("robot", "base"), slice(0, 2), weight=0.5,
        )._initialize(scene)
        physical = TensorDict({"robot": {"body_twist_w": torch.zeros(5, 1, 6)}}, [5])
        command = TensorDict({"velocity_command": torch.tensor([
            [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [5.0, 0.0, 0.0],
        ])}, [5])
        scores = term(physical, command)
        torch.testing.assert_close(
            scores,
            torch.tensor([[0.0], [-0.25], [-0.5], [-1.5], [-2.5]]),
            atol=1e-6, rtol=1e-6,
        )
        slopes = scores.diff(dim=0).squeeze(-1)
        torch.testing.assert_close(slopes / torch.tensor([0.5, 0.5, 2.0, 2.0]), torch.full((4,), -0.5))
        velocity = torch.zeros(1, 1, 6, requires_grad=True)
        term(TensorDict({"robot": {"body_twist_w": velocity}}, [1]), command[:1]).sum().backward()
        self.assertTrue(torch.isfinite(velocity.grad).all())

    def test_penalty_ranges_follow_weight_sign(self):
        for penalty in (ActionRate, JointAcc2, JointEnergy1, JointVel2, JointDeviation2):
            self.assertEqual(penalty(weight=2.0).bounds.step, (-float("inf"), 0.0))
            self.assertEqual(penalty(weight=-2.0).bounds.step, (0.0, float("inf")))
            self.assertEqual(penalty(weight=0.0).bounds.step, (0.0, 0.0))
        self.assertEqual(FootSlip("feet", weight=2.0).bounds.step, (-float("inf"), 0.0))
        self.assertEqual(SoftLandingForce("feet", weight=2.0, threshold=50.0).bounds.step, (-float("inf"), 0.0))

    def test_tracking_and_bound_air_time_ranges(self):
        velocity = BodyLinearVelocity("robot", "base")
        self.assertEqual(TrackVelocity(velocity, slice(2), 0.5, 1.0).bounds.step, (0.0, 0.5))
        self.assertEqual(TrackVelocity(velocity, slice(2), -0.5, 1.0).bounds.step, (-0.5, 0.0))
        self.assertEqual(TrackVelocity(velocity, slice(2), 0.5, 1.0, auto_scale=True).bounds.step, (0.0, 0.5))
        self.assertEqual(VelocityCommandError(velocity, slice(2), 0.5).bounds.step, (-float("inf"), 0.0))
        scene = SimpleNamespace(
            resolve_physical_fields=lambda _: None,
            sensors={"feet": SimpleNamespace(body_ids=torch.zeros(2, 4))},
        )
        air_time = FeetAirTimeInRange("feet", weight=0.5)
        self.assertEqual(air_time.bounds.step, (0.0, float("inf")))
        self.assertEqual(air_time._initialize(scene).bounds.step, (0.0, 2.0))
        self.assertEqual(FeetAirTimeInRange("feet", weight=-0.5)._initialize(scene).bounds.step, (-2.0, 0.0))
        on_contact = FeetAirTimeOnContact("feet", weight=0.5, threshold=0.5, threshold_max=1.0)
        self.assertEqual(on_contact.bounds.step, (-float("inf"), float("inf")))
        self.assertEqual(on_contact._initialize(scene).bounds.step, (-1.0, 1.0))
        self.assertEqual(
            FeetAirTimeOnContact("feet", weight=-0.5, threshold=0.5, threshold_max=1.0)._initialize(scene).bounds.step,
            (-1.0, 1.0),
        )


def _bind_joints(term, names=("LF_HAA", "LF_KFE")):
    entity = RobotEntity(
        joint_q_indices=None, joint_target_indices=None, body_indices=None, root_q_indices=None, default_position=None,
        body_names=(),
        joint_names=tuple(f"robot/{name}" for name in names),
        joint_qd_indices=torch.zeros(1, len(names), dtype=torch.long),
    )
    scene = SimpleNamespace(entities={"robot": entity}, control_dt=0.02)
    # Resolve indices without the actuator-gain tensors owned by JointEnergy1.
    return (
        term._initialize(scene)
        if isinstance(term, JointAcc2)
        else _JointTerm._initialize(term, scene)
    )


class JointPenaltyTests(unittest.TestCase):
    def test_velocity_acceleration_and_actuator_power(self):
        physical = TensorDict(
            {
                "robot": {
                    "joint_pos": torch.zeros(1, 2),
                    "joint_vel": torch.tensor([[1.0, -2.0]]),
                    "joint_torque": torch.tensor([[-1.0, 12.0]]),
                }
            },
            batch_size=[1],
        )
        mdp_state = TensorDict(
            {
                "action": torch.tensor([[0.0, 2.0]]),
                "episode_step": torch.tensor([[2]]),
                "previous_joint_vel": torch.tensor([[1.0, 0.0]]),
            },
            batch_size=[1],
        )
        velocity_penalty = _bind_joints(JointVel2(weight=0.5))(physical, mdp_state)
        torch.testing.assert_close(velocity_penalty, torch.tensor([[-2.5]]))
        hip_only = _bind_joints(JointVel2(weight=0.5, joint_names=".*HAA"))(
            physical, mdp_state
        )
        torch.testing.assert_close(hip_only, torch.tensor([[-0.5]]))

        entity = RobotEntity(
            joint_q_indices=torch.zeros(1, 2, dtype=torch.long),
            joint_target_indices=None, body_indices=None, root_q_indices=None,
            default_position=torch.tensor([[0.5, -1.0]]),
            body_names=(),
            joint_names=("robot/LF_HAA", "robot/LF_KFE"),
            joint_qd_indices=torch.zeros(1, 2, dtype=torch.long),
        )
        deviation = JointDeviation2(weight=0.5)._initialize(
            SimpleNamespace(entities={"robot": entity}, control_dt=0.02)
        )
        torch.testing.assert_close(
            deviation(
                TensorDict({"robot": {"joint_pos": torch.tensor([[1.5, -1.0]])}}, [1]),
                mdp_state,
            ),
            torch.tensor([[-0.5]]),
        )
        self.assertEqual(deviation.physical_fields, frozenset({("robot", "joint_pos")}))

        acceleration_penalty = _bind_joints(JointAcc2(weight=1.0))(physical, mdp_state)
        # Squared change is 0 and 4. Evaluation must leave history unchanged.
        torch.testing.assert_close(acceleration_penalty, torch.tensor([[-10000.0]]))
        torch.testing.assert_close(
            mdp_state["previous_joint_vel"], torch.tensor([[1.0, 0.0]])
        )
        mdp_state["episode_step"] = torch.tensor([[0]])
        opening = _bind_joints(JointAcc2(weight=1.0))(physical, mdp_state)
        torch.testing.assert_close(opening, torch.zeros(1, 1))

        energy = _bind_joints(JointEnergy1(weight=1.0))
        power = energy(physical, mdp_state)
        torch.testing.assert_close(power, torch.tensor([[-25.0]]))
