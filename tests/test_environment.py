"""CUDA regression tests for checkpoint replay and explicit resets."""

from newrl.collision import NewtonCollisionConfig

import unittest
from pathlib import Path
from typing import override
from unittest.mock import patch
from dataclasses import replace

import newton
import torch
import warp as wp
from tensordict import TensorDict

from newrl.tasks.locomotion.configs import A2LocoFlat, AS2LocoFlat
from newrl.tasks.locomotion.configs import AS2WLocoFlat
from newrl.tasks.locomotion.configs import AnymalLocoFlat
from newrl.core.configs import EnvironmentConfig
from newrl.tasks.locomotion.configs import G1LocoFlat
from newrl.tasks.locomotion.configs import M20SLocoFlat
from newrl.tasks.locomotion.configs import SpotLocoFlat
from newrl.tasks.drive import SpotArmDoor
from newrl.tasks.locomotion.configs import SpotLocoRough
from newrl.sensors import ContactSensorConfig
from newrl.sensors.camera import CameraConfig
from newrl.core.mdp import RewardGroup
from newrl.mdp.rewards.gait import FeetAirTimeInRange
from newrl.core.env import StatefulEnvironment, StatelessEnvironment
from newrl.core.robots import ActuatorGroup, RobotConfig
from newrl.core.mdp import Action, ActionChannel, ActionConfig
from newrl.mdp.actions import (
    JointPosition, JointPositionDelta, JointReferenceModel, JointVelocity,
)
from newrl.core.mdp import MDP, ObservationGroup
from newrl.mdp.episode_ends import Timeout
from newrl.mdp.observations import previous_action
from newrl.mdp.perturbations import RandomForcePulse
from newrl.solver_adapters import MujocoSimConfig, SteelSimConfig
from newrl.steel import reconstruct_augmented_drive_torque
from newrl.terrains import FlatMeshTerrainConfig, PlaneTerrainConfig
from newrl.utils.config import cs


def _reward_term(env, transition, group, term):
    column = env.mdp.rewards[group].keys.index(term)
    return transition["reward", group][..., column : column + 1]


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class EnvironmentTests(unittest.TestCase):
    def test_a2_flat_hip_and_thigh_contact_are_independent(self):
        task = A2LocoFlat()
        state = TensorDict({}, batch_size=[3])
        physical = TensorDict({}, batch_size=[3])
        for i, name in enumerate(("hips_ground", "thighs_ground")):
            loaded = torch.zeros(3, 4, dtype=torch.bool)
            loaded[i, 3] = True
            physical[name, "loaded"] = loaded
        for i, name in enumerate(("hips_ground", "thighs_ground")):
            flags = task.mdp.terminations[name](physical, state)
            torch.testing.assert_close(flags, (torch.arange(3) == i).unsqueeze(-1))

    def test_a2_flat_base_contact_terminates_only_loaded_world(self):
        env = StatelessEnvironment(replace(A2LocoFlat(), num_envs=2))
        sim, mdp, _ = env.reset()
        # Extend the legs horizontally so the feet cannot support the lowered base.
        robot = env.scene.entities["robot"]
        q = sim["joint_q"].flatten()
        q[robot.joint_q_indices[0]] = 0.0
        thighs, _ = robot.find_joints(".*_thigh_joint")
        q[robot.joint_q_indices[0, thighs]] = torch.pi / 2
        q[robot.root_q_indices[0, 2]] = 0.06
        inputs = TensorDict({"action": torch.zeros(2, env.action_dim, device=env.device)}, batch_size=[2])
        _, _, step = env.step(sim, mdp, inputs)
        self.assertFalse(step["termination_terms", "tilt"].any())
        self.assertEqual(step["termination_terms", "base_ground"].tolist(), [[True], [False]])
        self.assertEqual(step["terminated"].tolist(), [[True], [False]])

    def test_velocity_reset_joint_offsets_and_world_velocity(self):
        cfg = replace(G1LocoFlat(), num_envs=4090)
        cfg.mdp.uniform_joint_position = {".*_knee_joint": (0.02, 0.1), "left_hip_roll_joint": (10., 10.)}
        cfg.mdp.uniform_root_linear_velocity = {"x": (-0.4, 0.2), "z": (0.1, 0.1)}
        env = StatelessEnvironment(cfg)
        sim, state, _ = env.reset()
        robot = env.scene.entities["robot"]
        knees, _ = robot.find_joints(".*_knee_joint")
        hips, _ = robot.find_joints("left_hip_roll_joint")
        joints = wp.to_torch(env.state.joint_q)[robot.joint_q_indices]
        delta = joints - robot.default_position
        self.assertTrue(((delta[:, knees] >= 0.02 - 1e-6) & (delta[:, knees] <= 0.1 + 1e-6)).all())
        self.assertGreater(float(delta[:, knees].std()), 0.01)
        torch.testing.assert_close(joints[:, hips], env.mdp._joint_limits[1][:, hips])
        delta[:, knees + hips] = 0
        self.assertFalse(delta.any())
        qd = wp.to_torch(env.state.joint_qd)
        twist = qd[robot.root_qd_indices]
        self.assertTrue(((twist[:, 0] >= -0.4) & (twist[:, 0] <= 0.2)).all())
        self.assertGreater(float(twist[:, 0].std()), 0.1)
        torch.testing.assert_close(twist[:, 2], torch.full_like(twist[:, 2], 0.1))
        self.assertFalse(twist[:, [1, 3, 4, 5]].any())
        self.assertFalse(qd[robot.joint_qd_indices].any())

        ids = torch.tensor([3, 1], device=env.device)
        first = env.reset(sim, state, env_ids=ids)
        second = env.reset(sim, state, env_ids=ids.flip(0))
        torch.testing.assert_close(first, second, atol=0, rtol=0)
        updated = wp.to_torch(env.state.joint_qd)[robot.root_qd_indices]
        torch.testing.assert_close(updated[::2], twist[::2], atol=0, rtol=0)
        self.assertTrue((updated[ids, 0] != twist[ids, 0]).all())

    def test_masked_reset_reuses_each_physics_buffer_and_matches_indexed_reset(self):
        config = replace(
            AS2LocoFlat(history=3), num_envs=4090, substeps=3, graph_capture=True,
            output_physical_fields=(("robot", "joint_pos"), ("robot", "body_pose_w")),
            output_mdp_fields=("velocity_command", "noise_key"),
        )
        config.mdp.actions["position"] = replace(config.mdp.actions["position"], alpha=0.9)
        config.mdp.perturbations = {
            "push": RandomForcePulse(body=config.mdp.root_body, wait_s=(0.01, 0.01), duration_s=(0.2, 0.2)),
        }
        self._check_reset_graph(config, (0, 1, 8, config.num_envs, 17, 0))

    def test_masked_reset_with_height_map(self):
        self._check_reset_graph(replace(SpotLocoRough(), num_envs=4090), (100, 585))

    def test_masked_reset_with_latch_and_cameras(self):
        config = replace(SpotArmDoor(cameras=("depth",)), num_envs=4090)
        for name, sensor in config.sensors.items():
            if isinstance(sensor, CameraConfig):
                config.sensors[name] = replace(sensor, width=8, height=6, update_every=3)
        self._check_reset_graph(config, (100, 585))

    def _check_reset_graph(self, config, counts):
        env = StatefulEnvironment(config)
        self.assertTrue(env.use_reset_graph)
        env.reset()
        action = torch.zeros(env.num_envs, env.action_dim, device=env.device)
        held = None
        for count in counts:
            env.step_(TensorDict({"action": action}, [env.num_envs]))
            before = env.snapshot()
            ids = torch.randperm(env.num_envs, device=env.device)[:count]
            mask = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
            mask[ids] = True
            env.restore(*before)
            with patch.object(env.config, "reset_graph", False):
                expected = env.reset(ids)
            reference = env.snapshot()
            env.restore(*before)
            actual = env.reset_masked(mask) if count != 8 else env.reset(ids)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            torch.testing.assert_close(env.snapshot(), reference, atol=0, rtol=0)
            if held is None:
                held = actual, actual.clone()
            torch.testing.assert_close(*held, atol=0, rtol=0)
        self.assertEqual(len(env._reset_graphs), 1 + config.substeps % 2)

    def test_force_pulses_replay_with_capture_and_selective_reset(self):
        for solver in (MujocoSimConfig(), SteelSimConfig()):
            with self.subTest(solver=type(solver).__name__):
                config = replace(
                    AnymalLocoFlat(), num_envs=2, substeps=3, deterministic=True,
                    graph_capture=False, collision=NewtonCollisionConfig(), solver=solver,
                )
                config.mdp.perturbations = {
                    "push": RandomForcePulse(wait_s=(0.01, 0.01), duration_s=(0.2, 0.2)),
                }
                eager = StatelessEnvironment(config)
                captured = StatelessEnvironment(replace(config, graph_capture=True))
                sim, mdp, _ = eager.reset()
                inputs = TensorDict({"action": torch.zeros(2, eager.action_dim, device=eager.device)}, [2])
                for _ in range(5):
                    expected = eager.step(sim, mdp, inputs)
                    actual = captured.step(sim, mdp, inputs)
                    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
                    sim, mdp, _ = expected
                force_key = "perturbation:push:force"
                self.assertTrue((sim[force_key].norm(dim=-1) > 0).all())
                ids = torch.tensor([0], device=eager.device)
                reset, _, _ = captured.reset(sim, mdp, env_ids=ids)
                torch.testing.assert_close(reset[force_key][0], torch.zeros_like(reset[force_key][0]))
                for key in sim.keys():
                    if key.startswith("perturbation:"):
                        torch.testing.assert_close(reset[key][1], sim[key][1])
                torch.testing.assert_close(
                    captured.step(sim, mdp, inputs), eager.step(sim, mdp, inputs),
                    atol=2e-4, rtol=2e-4,
                )

    def test_reset_finalization_reads_spawned_physics(self):
        from unittest.mock import patch
        cfg = replace(AnymalLocoFlat(), num_envs=2, graph_capture=False)
        for env_type in (StatefulEnvironment, StatelessEnvironment):
            env = env_type(cfg)
            finalize = env.mdp.finalize_reset
            seen = []

            def finalize_and_check(physical, state, ids):
                result = finalize(physical, state, ids)
                # Publish an actual post-FK physical value as task memory, then
                # observe it to verify finalization precedes observation assembly.
                result["spawn_joint_pos"] = physical["robot", "joint_pos"].clone()
                seen.append(physical["robot", "joint_pos"].clone())
                return result

            def observation(physical, state):
                torch.testing.assert_close(state["spawn_joint_pos"], physical["robot", "joint_pos"])
                return TensorDict({"spawn": state["spawn_joint_pos"].clone()}, state.batch_size)

            with patch.object(env.mdp, "finalize_reset", side_effect=finalize_and_check), \
                 patch.object(env.mdp, "compute_observation", side_effect=observation):
                output = env.reset()
                if env_type is StatelessEnvironment:
                    sim, memory, output = output
                    sim, memory, partial = env.reset(sim, memory, env_ids=torch.tensor([0], device=env.device))
                else:
                    partial = env.reset(torch.tensor([0], device=env.device))
                torch.testing.assert_close(output["observation", "spawn"], seen[0])
                torch.testing.assert_close(partial["observation", "spawn"], seen[1])
                torch.testing.assert_close(partial["observation", "spawn"][1], output["observation", "spawn"][1])

    def test_randomized_g1_checkpoint_restores_dynamics(self):
        for solver in (MujocoSimConfig(), SteelSimConfig()):
            with self.subTest(solver=type(solver).__name__):
                self._check_randomized_g1_checkpoint(solver)

    def _check_randomized_g1_checkpoint(self, solver: MujocoSimConfig | SteelSimConfig) -> None:
        randomization = cs.get("randomization", "g1")
        fields = ("body_mass_scale", "shape_friction", "joint_gain_scale")
        cfg = replace(G1LocoFlat(), num_envs=3,
                  collision=NewtonCollisionConfig(), solver=solver,
                  deterministic=True,
                  randomization=randomization,
                  output_physical_fields=tuple(("robot", name) for name in fields))
        env = StatelessEnvironment(cfg)
        sim, mdp, reset = env.reset()
        inputs = TensorDict(
            {"action": torch.full((3, env.action_dim), 0.1, device=env.device)},
            batch_size=[3],
        )
        expected, _, _ = env.step(sim, mdp, inputs)
        _, _, partial = env.reset(sim, mdp, env_ids=torch.tensor([1], device=env.device))
        for name in fields:
            samples = reset["physical_state", "robot", name]
            self.assertFalse(torch.equal(samples[0], samples[1]))
            torch.testing.assert_close(samples, sim[f"randomization:{name}"])
            torch.testing.assert_close(samples, partial["physical_state", "robot", name])

        other = StatelessEnvironment(replace(cfg, randomization=replace(randomization, seed=7)))
        other_sim, other_mdp, _ = other.reset()
        different, _, _ = other.step(other_sim, other_mdp, inputs)
        self.assertFalse(torch.allclose(different["joint_qd"], expected["joint_qd"]))
        # The second environment has already stepped with different model parameters.
        replay, _, _ = other.step(sim, mdp, inputs)
        torch.testing.assert_close(replay["joint_q"], expected["joint_q"])
        torch.testing.assert_close(replay["joint_qd"], expected["joint_qd"])

    def test_selective_checkpoint_restore_matches_full_restore(self):
        randomized = G1LocoFlat()
        randomized.randomization = cs.get("randomization", "g1")
        patches = replace(AnymalLocoFlat(), solver=SteelSimConfig(friction="patches"), collision=NewtonCollisionConfig())
        # Out of order, so rows must follow env_ids rather than world order.
        ids, others = torch.tensor([3, 1], device="cuda:0"), torch.tensor([0, 2], device="cuda:0")
        for name, config in (("randomized", randomized), ("patches", patches)):
            with self.subTest(config=name):
                env = StatefulEnvironment(replace(config, num_envs=4))
                env.reset()
                torch.manual_seed(0)

                def advance(steps):
                    for _ in range(steps):
                        env.step_(TensorDict({"action": 0.3 * torch.randn(4, env.action_dim, device=env.device)}, [4]))

                advance(20)
                # Move rows between worlds, whose randomized models differ.
                saved_sim, saved_mdp = (rows[[1, 2, 3, 0]] for rows in env.snapshot())
                advance(10)
                live_sim, live_mdp = env.snapshot()
                merged_sim, merged_mdp = live_sim.clone(), live_mdp.clone()
                merged_sim[ids], merged_mdp[ids] = saved_sim[ids], saved_mdp[ids]
                expected = env.reset_to(merged_sim, merged_mdp)
                expected_state = env.snapshot()
                for rows in ((saved_sim[ids], saved_mdp[ids]), (saved_sim, saved_mdp)):
                    env.reset_to(live_sim, live_mdp)
                    bodies = wp.to_torch(env.state.body_q).view(4, -1).clone()
                    result = env.reset_to(*rows, env_ids=ids)
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
                    for actual, reference in zip(env.snapshot(), expected_state, strict=True):
                        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                    torch.testing.assert_close(
                        wp.to_torch(env.state.body_q).view(4, -1)[others], bodies[others], rtol=0, atol=0)

    def test_wheel_velocity_control_and_partial_reset(self):
        for factory in (AS2WLocoFlat, M20SLocoFlat):
            for solver in (MujocoSimConfig(), SteelSimConfig()):
                with self.subTest(robot=factory.__name__, solver=type(solver).__name__):
                    env = StatefulEnvironment(
                        replace(factory(), num_envs=2, collision=NewtonCollisionConfig(), solver=solver, graph_capture=False)
                    )
                    env.reset()
                    entity = env.scene.entities["robot"]
                    mask = [i for i, channel in enumerate(env.scene.actions.channels) if channel.target == "velocity"]
                    self.assertEqual(mask, [3, 7, 11, 15])
                    action = torch.zeros(2, env.action_dim, device=env.device)
                    action[:, mask] = 0.5
                    env.step_(TensorDict({"action": action}, action.shape[:-1]))["next"]
                    target = wp.to_torch(env.control.joint_target_qd)[entity.joint_qd_indices]
                    torch.testing.assert_close(target[:, mask], torch.full_like(target[:, mask], 5.0))
                    self.assertGreater(
                        float(wp.to_torch(env.state.joint_qd)[entity.joint_qd_indices][:, mask].abs().mean()),
                        0.01,
                    )
                    env.reset(torch.tensor([0], device=env.device))
                    target = wp.to_torch(env.control.joint_target_qd)[entity.joint_qd_indices]
                    self.assertTrue(torch.all(target[0] == 0))
                    self.assertTrue(torch.all(target[1, mask] == 5.0))

    def test_combined_joint_targets(self):
        def import_joint(builder, *args, **kwargs):
            body = builder.add_link(mass=2.0, inertia=wp.mat33(1.0))
            joint = builder.add_joint_prismatic(parent=-1, child=body, axis=(1, 0, 0), label="slide")
            builder.add_articulation([joint])

        def robot():
            return RobotConfig(
                asset=Path(__file__), position=(0, 0, 0), joint_position=(0,),
                actuators=(ActuatorGroup(
                    joint_names=("slide",), stiffness=20.0, damping=4.0, armature=0.05,
                    effort_limit=5.0,
                ),),
                joint_mirror={"slide": ("slide", -1)},
            )

        mdp = MDP(
            actions={
                "position": JointPosition(joint_names="slide", scale=0.5),
                "velocity": JointVelocity(joint_names="slide", scale=2.0),
            },
            observations={"action": ObservationGroup({"previous": previous_action})},
        )
        for solver in (MujocoSimConfig(), SteelSimConfig()):
            with self.subTest(solver=type(solver).__name__), patch.object(
                newton.ModelBuilder, "add_usd", import_joint
            ):
                cfg = EnvironmentConfig(
                    num_envs=2, robots={"robot": robot}, collision=NewtonCollisionConfig(), solver=solver, substeps=1, sim_dt=1.0e-4,
                    graph_capture=False, output_physical_fields=(("robot", "joint_torque"),),
                )
                env = StatefulEnvironment(cfg, mdp=mdp)
                reset = env.reset()
                self.assertEqual(env.action_dim, 2)
                self.assertEqual(reset["observation", "action"].shape, (2, 2))
                self.assertEqual(env.scene.actions.slices, {"position": slice(0, 1), "velocity": slice(1, 2)})
                self.assertEqual(env.scene.action_symmetry_transform().signs.tolist(), [-1, -1])
                action = torch.tensor([[0.2, 0.25], [0.4, 0.5]], device=env.device)
                transition = env.step_(TensorDict({"action": action}, [2]))["next"]
                entity = env.scene.robots["robot"]
                q = wp.to_torch(env.control.joint_target_q)[entity.joint_target_indices]
                qd = wp.to_torch(env.control.joint_target_qd)[entity.joint_qd_indices]
                torch.testing.assert_close(q, action[:, :1] * 0.5)
                torch.testing.assert_close(qd, action[:, 1:] * 2)
                torch.testing.assert_close(transition["observation", "action"], action)
                # The two terms sum to four and eight, with the latter capped at five.
                expected = torch.tensor([[4.0], [5.0]], device=env.device)
                torch.testing.assert_close(
                    transition["physical_state", "robot", "joint_torque"], expected,
                    atol=0.01, rtol=0,
                )
                env.reset(torch.tensor([0], device=env.device))
                for buffer, indices, kept in (
                    (env.control.joint_target_q, entity.joint_target_indices, 0.2),
                    (env.control.joint_target_qd, entity.joint_qd_indices, 1.0),
                ):
                    torch.testing.assert_close(
                        wp.to_torch(buffer)[indices],
                        torch.tensor([[0.0], [kept]], device=env.device),
                    )

    def test_joint_reference_model_capture_replay_and_partial_reset(self):
        cfg = replace(AS2WLocoFlat(), num_envs=2, substeps=3, graph_capture=True)
        cfg.mdp.actions["FL_position"] = JointReferenceModel(
            joint_names="FL_(hip|thigh|calf)", scale=0.4, omega=20.0, zeta=0.8,
        )
        env = StatefulEnvironment(cfg)
        stateless = StatelessEnvironment(replace(cfg, graph_capture=False))
        env.reset()
        sim, mdp, _ = stateless.reset()
        initial, initial_mdp = sim, mdp
        robot = env.scene.robots["robot"]
        position = "action/FL_position/reference_position"
        velocity = "action/FL_position/reference_velocity"
        joints = robot.joint_q_indices[:, :3]
        torch.testing.assert_close(sim[position], wp.to_torch(env.state.joint_q)[joints])
        self.assertFalse(torch.equal(sim[position], robot.default_position[:, :3]))
        self.assertEqual(env.action_dim, 16)
        self.assertFalse(torch.any(sim[velocity]))
        q, v = sim[position].clone(), sim[velocity].clone()
        for magnitude in (0.3, -0.2, 0.5, -0.4):
            action = torch.full((2, 16), magnitude, device=env.device)
            inputs = TensorDict({"action": action}, [2])
            target = robot.default_position[:, :3] + 0.4 * action[:, :3]
            for _ in range(cfg.substeps):
                v = v + cfg.sim_dt * (400.0 * (target - q) - 32.0 * v)
                q = q + cfg.sim_dt * v
            expected = env.step_(inputs)["next"]
            sim, mdp, actual = stateless.step(sim, mdp, inputs)
            torch.testing.assert_close(actual, expected)
            state, _ = env.snapshot()
            for key, value in ((position, q), (velocity, v)):
                torch.testing.assert_close(sim[key], value)
                torch.testing.assert_close(state[key], sim[key])
            for field, indices, value in (
                (env.control.joint_target_q, robot.joint_target_indices, q),
                (env.control.joint_target_qd, robot.joint_qd_indices, v),
            ):
                torch.testing.assert_close(wp.to_torch(field)[indices[:, :3]], value)

        self.assertEqual(len(env._physics_graphs), 2)
        ids = torch.tensor([0], device=env.device)
        env.reset(ids)
        partial, _ = env.snapshot()
        stateless_partial, _, _ = stateless.reset(sim, mdp, env_ids=ids)
        torch.testing.assert_close(partial[position][0], wp.to_torch(env.state.joint_q)[joints][0])
        self.assertFalse(torch.any(partial[velocity][0]))
        for key in (position, velocity):
            torch.testing.assert_close(partial[key][1], sim[key][1], rtol=0, atol=0)
            torch.testing.assert_close(partial[key], stateless_partial[key])

        env.restore(initial, initial_mdp)
        expected = env.step_(inputs)["next"]
        replay, _, actual = stateless.step(initial, initial_mdp, inputs)
        torch.testing.assert_close(actual, expected)
        state, _ = env.snapshot()
        torch.testing.assert_close(state[position], replay[position])
        torch.testing.assert_close(state[velocity], replay[velocity])

    def test_joint_position_delta_integrates_and_replays(self):
        cfg = replace(AS2WLocoFlat(), num_envs=2, substeps=3, graph_capture=True)
        for leg, alpha in (("FL", 1.0), ("FR", 0.25)):
            cfg.mdp.actions[f"{leg}_position"] = JointPositionDelta(
                joint_names=f"{leg}_(hip|thigh|calf)", scale=2.0, alpha=alpha,
            )
        env = StatefulEnvironment(cfg)
        stateless = StatelessEnvironment(replace(cfg, graph_capture=False))
        env.reset()
        sim, mdp, _ = stateless.reset()
        robot = env.scene.robots["robot"]
        cases = []
        for leg, alpha in (("FL", 1.0), ("FR", 0.25)):
            name = f"{leg}_position"
            columns = env.scene.actions.slices[name]
            joints, _ = robot.find_joints(f"{leg}_(hip|thigh|calf)")
            position = f"action/{name}/position_target"
            rate = f"action/{name}/filtered_rate"
            q_indices = robot.joint_q_indices[:, joints]
            target_indices = robot.joint_target_indices[:, joints]
            torch.testing.assert_close(sim[position], sim["joint_q"].flatten()[q_indices])
            cases.append((columns, alpha, position, rate, q_indices, target_indices))

        for magnitude in (0.3, -0.2, 0.4, 0.0):
            action = torch.full((2, env.action_dim), magnitude, device=env.device)
            inputs = TensorDict({"action": action}, [2])
            next_sim, next_mdp, transition = stateless.step(sim, mdp, inputs)
            torch.testing.assert_close(env.step_(inputs)["next"], transition)
            for columns, alpha, position, rate, _, target_indices in cases:
                q, v = sim[position], sim[rate]
                for _ in range(cfg.substeps):
                    v = v + alpha * (2.0 * action[:, columns] - v)
                    q = q + cfg.sim_dt * v
                torch.testing.assert_close(next_sim[position], q)
                torch.testing.assert_close(next_sim[rate], v)
                target = wp.to_torch(env.control.joint_target_q)[target_indices]
                torch.testing.assert_close(target, q)
            sim, mdp = next_sim, next_mdp

        env.reset(torch.tensor([0], device=env.device))
        partial, _ = env.snapshot()
        for _, _, position, rate, q_indices, _ in cases:
            torch.testing.assert_close(partial[position][0], partial["joint_q"].flatten()[q_indices[0]])
            self.assertFalse(partial[rate][0].any())
            torch.testing.assert_close(partial[position][1], sim[position][1])
            torch.testing.assert_close(partial[rate][1], sim[rate][1])

        env.restore(sim, mdp)
        for _, _, position, _, _, target_indices in cases:
            target = wp.to_torch(env.control.joint_target_q)[target_indices]
            torch.testing.assert_close(target, sim[position])

    def test_low_pass_joint_targets_and_non_joint_action_state(self):
        class Accumulator(Action):
            channels = (ActionChannel("accumulate"),)

            @override
            def _initialize(self, scene, outputs):
                self.total = torch.zeros((scene.config.num_envs, 1), device=scene.model.device.alias)

            @override
            def process_action(self, action):
                self.total.add_(action)

            @override
            def reset(self, state, mask):
                self.total.masked_fill_(mask[:, None], 0)

            @override
            def checkpoint_views(self):
                return {"total": self.total}

        class AccumulatorConfig(ActionConfig):
            @override
            def build(self, robots, sim_dt):
                return Accumulator()

        base = replace(AS2WLocoFlat(), num_envs=2, substeps=3, graph_capture=True)
        for name in ("FL_position", "FL_velocity", "FR_position"):
            base.mdp.actions[name] = replace(base.mdp.actions[name], alpha=0.25)
        base.mdp.actions["non_joint"] = AccumulatorConfig()
        env = StatefulEnvironment(base)
        env.reset()
        initial, initial_mdp = env.snapshot()
        robot = env.scene.robots["robot"]
        q_key = "action/FL_position/filtered_target"
        v_key = "action/FL_velocity/filtered_target"
        right_key = "action/FR_position/filtered_target"
        total_key = "action/non_joint/total"
        self.assertEqual(env.action_dim, 17)
        q, v, right = initial[q_key], initial[v_key], initial[right_key]
        for value in (0.5, -0.2, 0.1):
            action = torch.full((2, 17), value, device=env.device)
            desired_q = robot.default_position[:, :3] + 0.4 * value
            desired_v = action[:, 3:4] * 10.0
            desired_right = robot.default_position[:, 4:7] + 0.4 * value
            for _ in range(base.substeps):
                q = q + 0.25 * (desired_q - q)
                v = v + 0.25 * (desired_v - v)
                right = right + 0.25 * (desired_right - right)
            env.step_(TensorDict({"action": action}, [2]))["next"]
        sim, _ = env.snapshot()
        torch.testing.assert_close(sim[q_key], q)
        torch.testing.assert_close(sim[v_key], v)
        torch.testing.assert_close(sim[right_key], right)
        torch.testing.assert_close(sim[total_key], torch.full_like(sim[total_key], 0.4))
        torch.testing.assert_close(wp.to_torch(env.control.joint_target_q)[robot.joint_target_indices[:, :3]], q)
        torch.testing.assert_close(wp.to_torch(env.control.joint_target_qd)[robot.joint_qd_indices[:, 3:4]], v)

        env.reset(torch.tensor([0], device=env.device))
        reset, _ = env.snapshot()
        for key in (q_key, v_key, right_key, total_key):
            torch.testing.assert_close(reset[key][1], sim[key][1], rtol=0, atol=0)
        self.assertFalse(reset[v_key][0].any())
        self.assertFalse(reset[total_key][0].any())
        env.restore(initial, initial_mdp)
        restored, _ = env.snapshot()
        for key in (q_key, v_key, right_key, total_key):
            torch.testing.assert_close(restored[key], initial[key], rtol=0, atol=0)

    def test_quadruped_flat_step_reflects_observations_and_rewards(self):
        for factory in (
            AnymalLocoFlat, SpotLocoFlat, AS2LocoFlat,
            AS2WLocoFlat, M20SLocoFlat,
        ):
            with self.subTest(robot=factory.__name__):
                cfg = replace(factory(contact_observation=True),
                    num_envs=2,
                    graph_capture=False,
                    deterministic=True,
                )
                cfg.mdp.uniform_joint_position = {}
                cfg.mdp.uniform_root_linear_velocity = {}
                cfg.mdp.root_xy_noise = 0.0
                cfg.mdp.root_yaw_noise = 0.0
                cfg.mdp.heading_probability = 0.0
                # Each world hashes its own observation noise, which no
                # reflection can match, so compare the clean observations.
                cfg.mdp.observations["proprio"] = ObservationGroup({
                    name: replace(term, noise_std=0.0) if name in ("joint_pos", "joint_vel") else term
                    for name, term in cfg.mdp.observations["proprio"].terms
                })
                env = StatefulEnvironment(cfg)
                env.reset()
                env.mdp_state["velocity_command"][:] = torch.tensor(
                    [[0.35, 0.2, -0.4], [0.35, -0.2, 0.4]], device=env.device
                )
                env.mdp_state["command_steps_left"][:] = 2
                action = torch.linspace(-0.2, 0.15, env.action_dim, device=env.device)
                mirror_action = env.scene.action_symmetry_transform().to(env.device)
                transition = env.step_(TensorDict({"action": torch.stack((action, mirror_action(action)))}, [2]))["next"]

                for name, values in transition["observation"].items():
                    with self.subTest(observation=name):
                        mirror = env.observation_symmetry_transform((name,)).to(
                            env.device
                        )
                        tolerance = 5e-3 if factory is M20SLocoFlat else 2e-3
                        torch.testing.assert_close(
                            mirror(values[0]), values[1], atol=tolerance, rtol=2e-3
                        )
                for name, values in transition["reward"].items():
                    with self.subTest(reward=name):
                        torch.testing.assert_close(
                            values[0], values[1], atol=2e-3, rtol=2e-3
                        )
                for name in ("terminated", "truncated", "done"):
                    self.assertTrue(torch.equal(transition[name][0], transition[name][1]))

    def test_contact_history_checkpoint_and_partial_reset(self):
        for solver in (MujocoSimConfig(), SteelSimConfig()):
            with self.subTest(solver=type(solver).__name__):
                cfg = replace(AnymalLocoFlat(), num_envs=2,
                          collision=NewtonCollisionConfig(), solver=solver,
                          graph_capture=True,
                          substeps=3,
                          deterministic=True,
                          output_physical_fields=tuple(
                        ("feet_ground", field)
                        for field in (
                            "first_contact",
                            "current_air_time",
                            "last_air_time",
                            "current_contact_pose_w",
                            "current_contact_pose_valid",
                            "last_contact_pose_w",
                            "last_contact_pose_valid",
                        )
                    ))
                cfg.sensors["feet_ground"] = ContactSensorConfig(
                    "robot",
                    r"(LF|LH|RF|RH)_FOOT",
                    track_air_time=True,
                    track_first_contact=True,
                    track_contact_pose=True,
                )
                # The flat preset's gait group no longer scores air time, and
                # this test is about the sensor that feeds it.
                cfg.mdp.rewards["gait"] = RewardGroup({
                    **dict(cfg.mdp.rewards["gait"].terms),
                    "feet_air_time": FeetAirTimeInRange(sensor="feet_ground", weight=0.5),
                })
                env = StatelessEnvironment(cfg)
                stateful = StatefulEnvironment(cfg)
                sim, mdp, initial = env.reset()
                torch.testing.assert_close(
                    stateful.reset(), initial, atol=2e-3, rtol=2e-3
                )
                self.assertFalse(
                    initial[
                        "physical_state", "feet_ground", "last_contact_pose_valid"
                    ].any()
                )
                inputs = TensorDict(
                    {"action": torch.zeros((2, env.action_dim), device=env.device)},
                    batch_size=[2],
                )
                seen = torch.zeros((2, 4), dtype=torch.bool, device=env.device)
                term = dict(env.mdp.rewards["gait"].terms)["feet_air_time"]
                for _ in range(30):
                    sim, mdp, transition = env.step(sim, mdp, inputs)
                    actual = stateful.step_(inputs)["next"]
                    torch.testing.assert_close(actual, transition, atol=2e-3, rtol=2e-3)
                    seen |= transition["physical_state", "feet_ground", "first_contact"]
                    air = transition["physical_state", "feet_ground", "current_air_time"]
                    in_range = (air > term.threshold_min) & (air < term.threshold_max)
                    expected_reward = term.weight * in_range.sum(-1, keepdim=True)
                    torch.testing.assert_close(
                        _reward_term(
                            env, transition, "gait", "feet_air_time"
                        ),
                        expected_reward.float(),
                    )
                self.assertTrue(seen.any(dim=-1).all())
                sensor = transition["physical_state", "feet_ground"]
                self.assertTrue(sensor["current_contact_pose_valid"].any(dim=-1).all())
                self.assertTrue(torch.isfinite(sensor["current_contact_pose_w"]).all())
                self.assertEqual(sensor["current_contact_pose_w"].shape[-1], 7)
                self.assertEqual(sensor["last_contact_pose_w"].shape[-1], 7)
                next_sim, next_mdp, expected = env.step(sim, mdp, inputs)
                env.step(next_sim, next_mdp, inputs)
                _, _, replay = env.step(sim, mdp, inputs)
                torch.testing.assert_close(replay, expected, atol=2e-3, rtol=2e-3)
                reset_sim, _, reset = env.reset(sim, mdp, env_ids=torch.tensor([0]))
                self.assertFalse(
                    reset["physical_state", "feet_ground", "last_contact_pose_valid"][
                        0
                    ].any()
                )
                torch.testing.assert_close(reset_sim[1], sim[1], atol=0, rtol=0)
                torch.testing.assert_close(
                    reset["physical_state", "feet_ground"][1], sensor[1], atol=0, rtol=0
                )

    def test_steel_torque_matches_single_joint_dynamics(self):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        link = builder.add_link(mass=2.0, inertia=wp.mat33(1.0))
        joint = builder.add_joint_prismatic(
            parent=-1,
            child=link,
            target_q=1.0,
            target_ke=100.0,
            target_kd=2.0,
            damping=0.0,
            armature=0.5,
            effort_limit=5.0,
        )
        builder.add_articulation([joint])
        model = builder.finalize(device="cuda:0")
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.0)
        state, next_state = model.state(), model.state()
        wp.to_torch(state.joint_q)[0] = 0.2
        wp.to_torch(state.joint_qd)[0] = 0.5
        control = model.control()
        solver.step(state, next_state, control, None, 0.01)
        indices = wp.array([0], dtype=wp.int32, device=model.device)
        torque = wp.zeros(1, dtype=wp.float32, device=model.device)
        wp.launch(
            reconstruct_augmented_drive_torque,
            dim=1,
            inputs=[
                indices,
                indices,
                indices,
                state.joint_q,
                state.joint_qd,
                next_state.joint_qd,
                control.joint_target_q,
                control.joint_target_qd,
                model.joint_target_ke,
                model.joint_target_kd,
                model.joint_effort_limit,
                0.01,
                torque,
            ],
            device=model.device,
        )
        acceleration = (
            wp.to_torch(next_state.joint_qd) - wp.to_torch(state.joint_qd)
        ) / 0.01
        torch.testing.assert_close(
            wp.to_torch(torque), 2.5 * acceleration, atol=2e-4, rtol=2e-4
        )

    def test_steel_augmented_torque(self):
        # The drive's explicit component is clamped before its implicit
        # correction; the resulting force can therefore exceed the limit.
        device = "cuda:0"
        arrays = [
            wp.array(values, dtype=wp.float32, device=device)
            for values in (
                [0.2, -0.4],
                [0.5, -0.2],
                [0.1, 0.8],
                [1.0, -1.0],
                [0.0, 0.3],
                [100.0, 10.0],
                [2.0, 1.0],
                [5.0, 0.0],
            )
        ]
        indices = wp.array([0, 1], dtype=wp.int32, device=device)
        output = wp.zeros(2, dtype=wp.float32, device=device)
        wp.launch(
            reconstruct_augmented_drive_torque,
            dim=2,
            inputs=[indices, indices, indices, *arrays, 0.01, output],
            device=device,
        )
        expected = torch.tensor(
            [
                5.0 - 3.0 * (0.1 - 0.5),
                -(10.0 * (-0.4 + 1.0 + 0.01 * -0.2) + (-0.2 - 0.3)) - 1.1 * (0.8 + 0.2),
            ],
            device=device,
        )
        torch.testing.assert_close(wp.to_torch(output), expected)

    def test_terrain_contact_sensor_and_slip(self):
        for backend, terrain in (
            ("mujoco", PlaneTerrainConfig()),
            ("steel", FlatMeshTerrainConfig(resolution=4)),
        ):
            with self.subTest(backend=backend, terrain=type(terrain).__name__):
                cfg = replace(AnymalLocoFlat(contact_observation=True, foot_slip_weight=0.5), num_envs=2,
                          graph_capture=True,
                          substeps=3,
                          deterministic=True,
                          collision=NewtonCollisionConfig(), solver=SteelSimConfig()
                    if backend == "steel"
                    else MujocoSimConfig(),
                          terrain=terrain,
                          output_physical_fields=(
                        ("feet_ground", "force_w"),
                        ("feet_ground", "loaded"),
                        ("robot", "body_twist_w"),
                    ))
                env = StatelessEnvironment(cfg)
                sim, mdp, first = env.reset()
                self.assertFalse(first["physical_state", "feet_ground", "loaded"].any())
                action = torch.zeros(2, env.action_dim, device=env.device)
                inputs = TensorDict({"action": action}, batch_size=[2])
                for _ in range(30):
                    sim, mdp, transition = env.step(sim, mdp, inputs)
                force = transition["physical_state", "feet_ground", "force_w"]
                loaded = transition["physical_state", "feet_ground", "loaded"]
                self.assertEqual(force.shape, (2, 4, 3))
                self.assertTrue(loaded.any(dim=-1).all())
                self.assertTrue((force[..., 2][loaded] > 0).all())
                privileged = transition["observation", "privileged"]
                torch.testing.assert_close(privileged[:, -4:], loaded.float())
                slip = dict(env.mdp.rewards["gait"].terms)["foot_slip"]
                twist = transition["physical_state", "robot", "body_twist_w"].index_select(
                    -2, slip._velocity._indices
                )
                feet_xy = twist[..., :2]
                torch.testing.assert_close(
                    _reward_term(env, transition, "gait", "foot_slip"),
                    -0.5 * (feet_xy.square().sum(-1) * loaded).sum(-1, keepdim=True),
                )
                next_sim, next_mdp, expected = env.step(sim, mdp, inputs)
                env.step(next_sim, next_mdp, inputs)
                _, _, replay = env.step(sim, mdp, inputs)
                torch.testing.assert_close(
                    replay["physical_state", "feet_ground", "force_w"],
                    expected["physical_state", "feet_ground", "force_w"],
                    atol=2e-3,
                    rtol=2e-3,
                )
                _, _, reset = env.reset(sim, mdp, env_ids=torch.tensor([0]))
                reset_force = reset["physical_state", "feet_ground", "force_w"]
                torch.testing.assert_close(reset_force[0], torch.zeros_like(force[0]))
                torch.testing.assert_close(reset_force[1], force[1], atol=0, rtol=0)

    def test_scene_projected_gravity(self):
        env = StatefulEnvironment(replace(AnymalLocoFlat(), num_envs=2))
        env.reset()
        pose = wp.to_torch(env.state.body_q)
        indices = env.scene.entities["robot"].body_indices[:, 0]
        pose[indices, 3:7] = torch.tensor(
            [[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]], device=env.device
        )
        snapshot = env.scene.read(env.state, env.observables)
        gravity = snapshot["robot", "projected_gravity"][:, 0]
        torch.testing.assert_close(gravity, gravity.new_tensor([[0, 0, -1], [0, 0, 1]]))
        pose[indices, 3:7] = torch.tensor([0.0, 0.0, 0.0, 1.0], device=env.device)
        torch.testing.assert_close(gravity[1], gravity.new_tensor([0, 0, 1]))

    def test_actuator_torque_observable_reset_and_replay(self):
        env = StatelessEnvironment(
            replace(AnymalLocoFlat(), num_envs=2,
                graph_capture=True,
                output_physical_fields=(
                    ("robot", "joint_torque"),
                    ("robot", "joint_vel"),
                ))
        )
        sim, mdp, initial = env.reset()
        torque = initial["physical_state", "robot", "joint_torque"]
        torch.testing.assert_close(torque, torch.zeros_like(torque))
        inputs = TensorDict(
            {"action": torch.full((2, env.action_dim), 0.3, device=env.device)},
            batch_size=[2],
        )
        sim, mdp, transition = env.step(sim, mdp, inputs)
        entity = env.scene.entities["robot"]
        torque = transition["physical_state", "robot", "joint_torque"]
        torch.testing.assert_close(
            torque, wp.to_torch(env.observables.qfrc_actuator)[entity.joint_qd_indices]
        )
        velocity = transition["physical_state", "robot", "joint_vel"]
        energy = _reward_term(env, transition, "regularization", "joint_energy1")
        weight = dict(env.mdp.rewards["regularization"].terms)["joint_energy1"].weight
        torch.testing.assert_close(
            energy, -weight * (torque * velocity).abs().sum(-1, keepdim=True)
        )
        self.assertGreater(torque.abs().max().item(), 0)
        first_sim, first_mdp, first = env.step(sim, mdp, inputs)
        env.step(first_sim, first_mdp, inputs)
        replay_sim, _, replay = env.step(sim, mdp, inputs)
        torch.testing.assert_close(
            replay["physical_state", "robot", "joint_torque"],
            first["physical_state", "robot", "joint_torque"],
            atol=2e-4,
            rtol=2e-4,
        )
        reset_sim, _, reset = env.reset(
            replay_sim, first_mdp, env_ids=torch.tensor([0])
        )
        torch.testing.assert_close(
            reset["physical_state", "robot", "joint_torque"][0],
            torch.zeros_like(torque[0]),
        )
        torch.testing.assert_close(reset_sim[1], replay_sim[1], atol=0, rtol=0)

    def test_mesh_terrain_spawn_replay_and_partial_reset(self):
        anchors = ((-2.0, 0.0, 0.0), (2.0, 0.0, 0.0))
        cfg = replace(AnymalLocoFlat(), num_envs=4,
                  terrain=FlatMeshTerrainConfig(resolution=4, spawn_locations=anchors), collision=NewtonCollisionConfig(),
                  output_physical_fields=(("robot", "body_pose_w"),))
        cfg.mdp = replace(cfg.mdp, root_xy_noise=0.0)
        env = StatelessEnvironment(cfg)
        sim_state, mdp_state, transition = env.reset()
        root_x = transition["physical_state", "robot", "body_pose_w"][:, 0, 0]
        self.assertTrue(torch.isin(root_x, root_x.new_tensor([-2.0, 2.0])).all())
        self.assertIn("ground_mesh", env.model.shape_label)
        repeat_sim, repeat_mdp, _ = env.reset()
        torch.testing.assert_close(repeat_sim, sim_state, atol=0, rtol=0)
        torch.testing.assert_close(repeat_mdp, mdp_state, atol=0, rtol=0)

        action = torch.zeros((4, env.action_dim), device=env.device)
        sim_state, mdp_state, transition = env.step(
            sim_state, mdp_state, TensorDict({"action": action}, batch_size=[4])
        )
        self.assertTrue(torch.isfinite(transition["observation", "proprio"]).all())
        reset_sim, reset_mdp, _ = env.reset(
            sim_state, mdp_state, env_ids=torch.tensor([0, 2])
        )
        torch.testing.assert_close(reset_sim[1::2], sim_state[1::2], atol=0, rtol=0)
        torch.testing.assert_close(reset_mdp[1::2], mdp_state[1::2], atol=0, rtol=0)

    def test_stateful_stateless_rollout_parity(self):
        for graph_capture, substeps in ((False, 4), (True, 4), (True, 3)):
            with self.subTest(graph_capture=graph_capture, substeps=substeps):
                self._check_rollout_parity(graph_capture, substeps)

    def test_steel_rollout_parity(self):
        for graph_capture, substeps in ((False, 4), (True, 4), (True, 3)):
            with self.subTest(graph_capture=graph_capture, substeps=substeps):
                self._check_rollout_parity(graph_capture, substeps, "steel")

    def _check_rollout_parity(self, graph_capture, substeps, solver_backend="mujoco"):
        cfg = replace(AnymalLocoFlat(), num_envs=3,
                  graph_capture=graph_capture,
                  substeps=substeps,
                  deterministic=True,
                  collision=NewtonCollisionConfig(), solver=SteelSimConfig() if solver_backend == "steel" else MujocoSimConfig())
        cfg.mdp = replace(cfg.mdp, hold_steps=4)
        cfg.mdp.truncations["timeout"] = Timeout(18)
        stateful = StatefulEnvironment(cfg)
        stateless = StatelessEnvironment(cfg)

        def compare(sim, mdp, actual, expected):
            torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)
            live_sim, live_mdp = stateful.snapshot()
            torch.testing.assert_close(live_mdp, mdp, atol=2e-4, rtol=2e-4)
            torch.testing.assert_close(live_sim, sim, atol=2e-4, rtol=2e-4)

        sim, mdp, expected = stateless.reset()
        compare(sim, mdp, stateful.reset(), expected)
        for name, group in stateful.mdp.observations.items():
            self.assertIsInstance(group.shape, torch.Size)
            self.assertEqual(expected["observation", name].shape[1:], group.shape)
        phase = torch.arange(3 * stateful.action_dim, device=stateful.device).reshape(
            3, stateful.action_dim
        )
        for step in range(40):
            action = 0.1 * (phase + 0.17 * step).sin()
            actual = stateful.step_(TensorDict({"action": action}, action.shape[:-1]))["next"]
            sim, mdp, expected = stateless.step(
                sim, mdp, TensorDict({"action": action}, batch_size=[3])
            )
            compare(sim, mdp, actual, expected)
            for key in ("terminated", "truncated", "done"):
                self.assertEqual(actual[key].shape, torch.Size([3, 1]))
            for name, group in stateful.mdp.rewards.items():
                self.assertEqual(actual["reward", name].shape, (3, len(group.keys)))
            if step in (17, 27):
                self.assertEqual(
                    actual["truncated"].squeeze(-1).tolist(),
                    [True, False, True] if step == 17 else [False, True, False],
                )
            if step in (9, 17, 27, 35):
                ids = torch.tensor(
                    [0, 2] if step in (17, 35) else [1], device=stateful.device
                )
                sim, mdp, expected = stateless.reset(sim, mdp, env_ids=ids)
                compare(sim, mdp, stateful.reset(ids), expected)

    def test_checkpoint_replay_after_another_branch(self):
        for backend in ("mujoco", "steel"):
            with self.subTest(solver_backend=backend):
                self._check_checkpoint_replay_after_another_branch(backend)

    def _check_checkpoint_replay_after_another_branch(self, backend):
        cfg = replace(AnymalLocoFlat(), num_envs=2,
                  substeps=3,
                  graph_capture=True,
                  collision=NewtonCollisionConfig(), solver=SteelSimConfig() if backend == "steel" else MujocoSimConfig(),
                  output_physical_fields=(("robot", "joint_pos"),),
                  output_mdp_fields=("velocity_command",))
        cfg.mdp = replace(cfg.mdp, hold_steps=25, uniform_joint_position={".*": (-0.05, 0.05)})
        env = StatelessEnvironment(cfg)
        sim, mdp, initial = env.reset()
        nominal = env.scene.entities["robot"].default_position
        displacement = initial["physical_state", "robot", "joint_pos"] - nominal
        self.assertTrue((displacement.abs() > 0).any())
        self.assertTrue(
            (displacement.abs() <= 0.05 + 1e-6).all()
        )
        replay_sim, replay_mdp, _ = env.reset()
        torch.testing.assert_close(replay_sim, sim, atol=0, rtol=0)
        torch.testing.assert_close(replay_mdp, mdp, atol=0, rtol=0)
        action = torch.full((2, env.action_dim), 0.1, device=env.device)
        inputs = TensorDict({"action": action}, batch_size=[2])
        # Advance through contact so the checkpoint includes solver warm-start state.
        for _ in range(24):
            sim, mdp, _ = env.step(sim, mdp, inputs)
        saved_sim, saved_mdp = sim.clone(), mdp.clone()

        next_sim, next_mdp, expected = env.step(sim, mdp, inputs)
        self.assertFalse(expected["done"].any())
        self.assertEqual(expected["mdp_state", "episode_step"].tolist(), [[25], [25]])
        torch.testing.assert_close(
            expected["velocity_command"], mdp["velocity_command"]
        )
        self.assertFalse(
            torch.equal(next_mdp["velocity_command"], mdp["velocity_command"])
        )
        torch.testing.assert_close(
            expected["observation", "command"],
            next_mdp["velocity_command"],
        )
        torch.testing.assert_close(
            expected["mdp_state", "velocity_command"], next_mdp["velocity_command"]
        )
        other = TensorDict({"action": -action}, batch_size=[2])
        env.step(next_sim, next_mdp, other)
        actual_sim, actual_mdp, actual = env.step(sim, mdp, inputs)

        torch.testing.assert_close(sim, saved_sim, atol=0, rtol=0)
        torch.testing.assert_close(mdp, saved_mdp, atol=0, rtol=0)
        torch.testing.assert_close(actual_sim, next_sim, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(actual_mdp, next_mdp)
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)

        reset_sim, reset_mdp, reset_output = env.reset(
            next_sim, next_mdp, env_ids=torch.tensor([0])
        )
        self.assertEqual(reset_mdp["episode_step"].tolist(), [[0], [25]])
        self.assertEqual(
            reset_output["mdp_state", "episode_step"].tolist(), [[0], [25]]
        )
        self.assertEqual(expected["mdp_state", "episode_step"].tolist(), [[25], [25]])
        torch.testing.assert_close(reset_sim[1], next_sim[1], atol=0, rtol=0)
        torch.testing.assert_close(reset_mdp[1], next_mdp[1], atol=0, rtol=0)
        self.assertNotEqual(
            reset_mdp["reset_rng"][0].item(), next_mdp["reset_rng"][0].item()
        )

    def test_stateful_step_returns_terminal_successor_without_reset(self):
        cfg = replace(AnymalLocoFlat(), num_envs=2)
        cfg.output_physical_fields = (("robot", "joint_pos"),)
        cfg.output_mdp_fields = ("velocity_command",)
        cfg.mdp.truncations["timeout"] = Timeout(1)
        env = StatefulEnvironment(cfg)
        initial = env.reset()
        for name in (
            "episode_step",
            "command_rng",
            "reset_rng",
            "command_steps_left",
            "spawn_height",
        ):
            self.assertEqual(env.mdp_state[name].shape, (2, 1))
        self.assertEqual(
            set(initial["mdp_state"].keys()), {"episode_step", "velocity_command"}
        )
        self.assertEqual(initial["mdp_state", "episode_step"].shape, (2, 1))
        action = torch.zeros((2, env.action_dim), device=env.device)
        transition = env.step_(TensorDict({"action": action}, action.shape[:-1]))["next"]
        self.assertTrue(transition["done"].all())
        self.assertEqual(env.mdp_state["episode_step"].tolist(), [[1], [1]])
        self.assertEqual(transition["mdp_state", "episode_step"].tolist(), [[1], [1]])

        reset = env.reset(torch.tensor([0]))
        self.assertEqual(env.mdp_state["episode_step"].tolist(), [[0], [1]])
        self.assertEqual(reset["mdp_state", "episode_step"].tolist(), [[0], [1]])
        self.assertEqual(transition["mdp_state", "episode_step"].tolist(), [[1], [1]])
        self.assertEqual(initial["mdp_state", "episode_step"].tolist(), [[0], [0]])
        torch.testing.assert_close(
            reset["physical_state"][1], transition["physical_state"][1], atol=0, rtol=0
        )

    def test_physical_read_plan_and_requested_fields(self):
        from newrl.core.mdp import MDP, ObservationGroup
        from newrl.mdp.observations import JointPosition, ProjectedGravity

        cfg = replace(AnymalLocoFlat(), num_envs=2)
        cfg.mdp = MDP(
            observations={
                "policy": ObservationGroup({"joint": JointPosition("robot")})
            }
        )
        env = StatefulEnvironment(cfg)
        self.assertEqual(env.scene.physical_read_plan, {"robot": ("joint_pos",)})
        self.assertEqual(
            env.scene.physical_read_plan.dependencies,
            {("robot", "joint_pos"): ("observation/policy/joint",)},
        )
        gravity_cfg = replace(
            cfg,
            mdp=MDP(observations={
                "policy": ObservationGroup({"gravity": ProjectedGravity("robot", "base")})
            }),
        )
        gravity_env = StatefulEnvironment(gravity_cfg)
        self.assertEqual(gravity_env.scene.physical_read_plan, {"robot": ("projected_gravity",)})
        self.assertEqual(
            gravity_env.scene.physical_read_plan.dependencies[("robot", "projected_gravity")],
            ("observation/policy/gravity",),
        )
        self.assertNotIn("physical_state", env.reset())
        cfg.output_physical_fields = (("robot", "joint_pos"),)
        env = StatefulEnvironment(cfg)
        first = env.reset()["physical_state"]
        self.assertEqual(set(first["robot"].keys()), {"joint_pos"})
        saved = first.clone()
        action = torch.full((2, env.action_dim), 0.1, device=env.device)
        result = env.step_(TensorDict({"action": action}, action.shape[:-1]))["next"]
        self.assertEqual(set(result["physical_state", "robot"].keys()), {"joint_pos"})
        torch.testing.assert_close(first, saved, atol=0, rtol=0)
        cfg.output_physical_fields = (("robot", "body_pose_w"),)
        extra_env = StatefulEnvironment(cfg)
        self.assertEqual(
            set(extra_env.scene.physical_read_plan["robot"]), {"joint_pos", "body_pose_w"}
        )
        self.assertEqual(
            set(extra_env.reset()["physical_state", "robot"].keys()),
            {"body_pose_w"},
        )
        cfg.output_physical_fields = (("robot", "missing"),)
        with self.assertRaisesRegex(ValueError, "Unknown physical field"):
            StatefulEnvironment(cfg)

    def test_undeclared_custom_term_keeps_complete_snapshot(self):
        from newrl.core.mdp import MDP, RewardBounds, RewardGroup

        class Custom:
            bounds = RewardBounds(0.0, 0.0)

            def __call__(self, physical_state, mdp_state):
                return physical_state["robot", "body_twist_w"][:, 0, :1] * 0

        cfg = replace(AnymalLocoFlat(), num_envs=1)
        cfg.mdp = MDP(rewards={"custom": RewardGroup({"term": Custom()})})
        env = StatefulEnvironment(cfg)
        self.assertEqual(
            set(env.scene.physical_read_plan["robot"]),
            {
                "joint_pos",
                "joint_vel",
                "body_pose_w",
                "body_twist_w",
                "joint_torque",
                "projected_gravity",
            },
        )
        self.assertEqual(env.scene.physical_read_plan.undeclared, ("reward/custom/term",))
        self.assertNotIn(("robot", "projected_gravity"), env.scene.physical_read_plan.dependencies)
        self.assertIn("undeclared: reward/custom/term", repr(env.scene.physical_read_plan))
        self.assertNotIn("physical_state", env.reset())
        env.step_(TensorDict({"action": torch.zeros((1, env.action_dim), device=env.device)}, [1]))["next"]
