"""Robot bundle import and actuator coverage."""

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import newton

from newrl.tasks.locomotion import AS2LocoFlat
from newrl.tasks.locomotion import G1LocoFlat
from newrl.tasks.locomotion import SpotLocoFlat
from newrl.mdp.actions import ActionLayout
from newrl.assets.robots import (
    ActuatorGroup, RobotConfig, assetx_as2, assetx_as2w, assetx_as2w_sphere,
    assetx_g1, assetx_m20s, assetx_spot, assetx_spot_arm, newton_anymal_c, scalar_joints,
)
from newrl.utils.string import resolve_scene_names
from newrl.utils.symmetry import SymmetryTransform


class ActuatorSpecTests(unittest.TestCase):
    def test_quadruped_calf_collisions_are_enabled(self):
        from itertools import combinations

        for factory in (
            assetx_as2, assetx_as2w, assetx_as2w_sphere,
            assetx_m20s, assetx_spot, assetx_spot_arm,
        ):
            with self.subTest(robot=factory.__name__):
                config = factory()
                self.assertEqual(len(config.self_collision_groups), 1)
                builder = config.build()
                calves = resolve_scene_names(config.self_collision_groups[0], builder.body_label)
                self.assertEqual(len(calves), 4)
                filtered = set(builder.shape_collision_filter_pairs)
                shapes = [
                    [shape for shape in builder.body_shapes[body]
                     if builder.shape_flags[shape] & newton.ShapeFlags.COLLIDE_SHAPES]
                    for body in calves
                ]
                self.assertTrue(all(shapes))
                for first, second in combinations(shapes, 2):
                    for a in first:
                        for b in second:
                            self.assertNotIn(tuple(sorted((a, b))), filtered)
                for calf in calves:
                    other = next(body for body in range(builder.body_count) if body not in calves and any(
                        builder.shape_flags[shape] & newton.ShapeFlags.COLLIDE_SHAPES
                        for shape in builder.body_shapes[body]
                    ))
                    for a in builder.body_shapes[calf]:
                        for b in builder.body_shapes[other]:
                            if (builder.shape_flags[a] & newton.ShapeFlags.COLLIDE_SHAPES
                                    and builder.shape_flags[b] & newton.ShapeFlags.COLLIDE_SHAPES):
                                self.assertIn(tuple(sorted((a, b))), filtered)

    def test_anymal_factory_enables_shank_collisions(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "rl_policies" / "anymal.yaml"
            policy.parent.mkdir()
            policy.write_text("mjw_joint_pos: []\nmjw_joint_stiffness: []\nmjw_joint_damping: []\nmjw_joint_armature: []\n")
            with patch("newton.utils.download_asset", return_value=directory):
                config = newton_anymal_c()
            self.assertEqual(config.self_collision_groups, ((r"(LF|LH|RF|RH)_SHANK",),))

    def test_selected_self_collision_pairs_are_unfiltered(self):
        from dataclasses import replace
        def import_robot(builder, *args, **kwargs):
            for name in ("front_calf", "rear_calf", "trunk"):
                body = builder.add_link(label=name)
                builder.add_shape_sphere(body, radius=0.1)
            # Include a duplicate imported filter for the allowed pair.
            builder.add_shape_collision_filter_pair(0, 1)
            builder.add_shape_collision_filter_pair(0, 1)

        with tempfile.TemporaryDirectory() as directory:
            asset = Path(directory) / "robot.usda"
            asset.touch()
            config = RobotConfig(
                asset=asset, position=(0, 0, 0), joint_position=(),
                stiffness=(), damping=(), armature=(),
                self_collision_groups=((".*_calf",),),
            )
            with patch.object(newton.ModelBuilder, "add_usd", import_robot):
                builder = config.build()
                filtered = set(builder.shape_collision_filter_pairs)
                self.assertNotIn((0, 1), filtered)
                self.assertIn((0, 2), filtered)
                self.assertIn((1, 2), filtered)
                model = builder.finalize(device="cpu")
                pipeline = newton.CollisionPipeline(model)
                contacts = pipeline.contacts()
                pipeline.collide(model.state(), contacts)
                count = int(contacts.rigid_contact_count.numpy()[0])
                self.assertGreater(count, 0)
                shapes_a = contacts.rigid_contact_shape0.numpy()[:count]
                shapes_b = contacts.rigid_contact_shape1.numpy()[:count]
                self.assertEqual({tuple(sorted(pair)) for pair in zip(shapes_a, shapes_b)}, {(0, 1)})
                with self.assertRaisesRegex(ValueError, "at least two"):
                    replace(config, self_collision_groups=(("trunk",),)).build()

    def test_passive_damping_override_preserves_pd_gain(self):
        def import_joints(builder, *args, **kwargs):
            for name in ("hip", "knee"):
                body = builder.add_link()
                builder.add_joint_revolute(
                    parent=-1, child=body, label=name,
                    axis=newton.ModelBuilder.JointDofConfig(damping=0.7),
                )

        with tempfile.TemporaryDirectory() as directory:
            asset = Path(directory) / "robot.usda"
            asset.touch()
            for override in (None, 0.0, 1.2):
                with self.subTest(override=override), patch.object(
                    newton.ModelBuilder, "add_usd", import_joints
                ):
                    config = RobotConfig(
                        asset=asset, position=(0, 0, 0),
                        joint_position={".*": 0.0},
                        actuators=(
                            ActuatorGroup(
                                joint_names=("hip",),
                                stiffness=10.0,
                                damping=2.0,
                                armature=0.1,
                                viscous_damping=override,
                            ),
                            ActuatorGroup(
                                joint_names=("knee",),
                                stiffness=10.0,
                                damping=3.0,
                                armature=0.1,
                            ),
                        ),
                    )
                    builder = config.build()
                    self.assertEqual(builder.joint_target_kd, [2.0, 3.0])
                    self.assertEqual(builder.joint_damping, [0.7 if override is None else override, 0.7])
            with patch.object(newton.ModelBuilder, "add_usd", import_joints):
                config = RobotConfig(
                    asset=asset, position=(0, 0, 0), joint_position=(0, 0),
                    stiffness=(10, 10), damping=(2, 3), armature=(0.1, 0.1),
                )
                self.assertEqual(config.build().joint_damping, [0.7, 0.7])

    def test_passive_damping_rejects_invalid_values(self):
        for value in (-1.0, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ActuatorGroup(
                    joint_names=(".*",),
                    stiffness=10.0,
                    damping=2.0,
                    armature=0.1,
                    viscous_damping=value,
                )

    def test_g1_covers_all_29_joints(self):
        config = assetx_g1()
        builder = config.build()
        joints = scalar_joints(builder)
        labels = [builder.joint_label[joint] for joint in joints]
        self.assertEqual(len(joints), 29)
        self.assertEqual(config.self_collision_groups, ((r"(left|right)_knee_link",),))
        shanks = resolve_scene_names(config.self_collision_groups[0], builder.body_label)
        self.assertEqual(len(shanks), 2)
        filtered = set(builder.shape_collision_filter_pairs)
        shank_shapes = [
            [shape for shape in builder.body_shapes[body]
             if builder.shape_flags[shape] & newton.ShapeFlags.COLLIDE_SHAPES]
            for body in shanks
        ]
        self.assertTrue(all(shank_shapes))
        for a in shank_shapes[0]:
            for b in shank_shapes[1]:
                self.assertNotIn(tuple(sorted((a, b))), filtered)
        for side in ("left", "right"):
            foot_shapes = {
                label.rsplit("/", 1)[-1]
                for label, flags in zip(builder.shape_label, builder.shape_flags, strict=True)
                if f"{side}_foot" in label and flags & newton.ShapeFlags.COLLIDE_SHAPES
            }
            self.assertEqual(foot_shapes, {f"{side}_foot{index}_collision" for index in (1, 2, 6, 7)})
        stiffness, damping, armature, effort, speed, _, _ = config._gains(labels)
        layout = ActionLayout(G1LocoFlat().mdp.actions, {"robot": (builder, joints)}, 0.005)
        scales = [channel.scale for channel in layout.channels[layout.slices["position"]]]
        for index, joint in enumerate(joints):
            dof = builder.joint_qd_start[joint]
            self.assertAlmostEqual(builder.joint_target_ke[dof], stiffness[index])
            self.assertAlmostEqual(builder.joint_target_kd[dof], damping[index])
            self.assertAlmostEqual(builder.joint_armature[dof], armature[index])
            self.assertAlmostEqual(scales[index], 0.25 * effort[index] / stiffness[index])
            self.assertGreater(speed[index], 0)
            label = labels[index].rsplit("/", 1)[-1]
            if label.endswith("knee_joint"):
                self.assertAlmostEqual(builder.joint_q[builder.joint_q_start[joint]], 0.669)
        # Root placement must come from RobotConfig, without adding the XML height.
        self.assertAlmostEqual(builder.joint_q[2], 0.76, places=5)
        short = [label.rsplit("/", 1)[-1] for label in labels]
        self.assertEqual(set(short), set(config.joint_mirror))
        transform = SymmetryTransform.from_names(short, config.joint_mirror)
        self.assertEqual(len(transform.indices), 29)
        bodies = [label.rsplit("/", 1)[-1] for label in builder.body_label]
        self.assertTrue(set(bodies) <= set(config.body_mirror))
        SymmetryTransform.from_names(bodies, config.body_mirror)

    def test_spot_and_as2_cover_their_joints(self):
        for factory, task, hip_stiffness, calf_armature, scale in (
            (assetx_spot, SpotLocoFlat, 60.0, 0.01, 0.5),
            (assetx_as2, AS2LocoFlat, 60.0, 0.038, 0.4),
        ):
            with self.subTest(factory=factory.__name__):
                config = factory()
                builder = config.build()
                joints = scalar_joints(builder)
                labels = [builder.joint_label[joint] for joint in joints]
                self.assertEqual(len(labels), 12)
                stiffness, _, armature, effort, _, _, _ = config._gains(labels)
                layout = ActionLayout(task().mdp.actions, {"robot": (builder, joints)}, 0.005)
                scales = [channel.scale for channel in layout.channels[layout.slices["position"]]]
                self.assertEqual(set(scales), {scale})
                self.assertIn(hip_stiffness, stiffness)
                self.assertIn(calf_armature, armature)
                self.assertTrue(all(value is not None for value in effort))

    def test_spot_arm_covers_legs_and_arm(self):
        config = assetx_spot_arm()
        builder = config.build()
        joints = scalar_joints(builder)
        labels = [builder.joint_label[joint].rsplit("/", 1)[-1] for joint in joints]
        self.assertEqual(len(labels), 19)
        self.assertTrue({"arm_sh0", "arm_f1x", "fl_hx"} <= set(labels))
        self.assertEqual(set(labels), set(config.joint_mirror))
        SymmetryTransform.from_names(labels, config.joint_mirror)
        bodies = [label.rsplit("/", 1)[-1] for label in builder.body_label]
        self.assertIn("grasp_point", bodies)
        self.assertTrue(set(bodies) <= set(config.body_mirror))
        SymmetryTransform.from_names(bodies, config.body_mirror)


if __name__ == "__main__":
    unittest.main()
