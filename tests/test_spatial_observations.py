"""Spatial ([C, H, W]) observation groups, per-channel normalization and CNN fusion."""

import unittest
from dataclasses import dataclass, field, replace
from typing import ClassVar

import torch
from tensordict import TensorDict

from newrl.algos.common.encoders import ConvEncoderConfig, ExteroEncoder, spatial_shapes
from newrl.algos.common.normalization import EmpiricalNormalization
from newrl.algos.ppo import PPO, PPOConfig
from newrl.algos.ppo_symaug import PPOSymAug, PPOSymAugConfig
from newrl.core.mdp import ObservationGroup
from newrl.core.mdp import History
from newrl.mdp.observations import HeightMapObservation, LastContactPosition
from newrl.utils.symmetry import SymmetryTransform


@dataclass(frozen=True)
class Grid:
    """Fake spatial term returning ``value`` broadcast to the batch."""

    shape: torch.Size
    dtype: torch.dtype = torch.float16
    flip: bool = True
    spatial: ClassVar[bool] = True
    physical_fields: frozenset = field(default=frozenset({("sensor", "grid")}))

    def __call__(self, physical_state, mdp_state):
        batch = mdp_state.batch_size
        return torch.arange(self.shape.numel(), dtype=torch.float32).reshape(self.shape).expand(*batch, *self.shape).to(self.dtype)

    def symmetry_transform(self, scene):
        width = self.shape[-1]
        order = list(reversed(range(width))) if self.flip else list(range(width))
        return SymmetryTransform(order, (1,) * width)


@dataclass(frozen=True)
class Vector:
    shape: torch.Size

    def __call__(self, physical_state, mdp_state):
        return torch.ones(*mdp_state.batch_size, *self.shape)

    def symmetry_transform(self, scene):
        width = self.shape.numel()
        return SymmetryTransform(list(range(width)), (1,) * width)


def mdp_state(n=3):
    return TensorDict({}, [n])


class HeightMapObservationTests(unittest.TestCase):
    def test_clips_body_relative_height_and_keeps_validity(self):
        term = HeightMapObservation("scan", clip=(-1.5, 1.5))
        physical = TensorDict({
            "scan": {
                "height": torch.tensor([[[-2.0, 0.2], [3.0, -0.4]]]),
                "valid": torch.tensor([[[True, True], [False, True]]]),
            },
        }, [1])
        value = term(physical, mdp_state(1))
        self.assertEqual(value.shape, (1, 2, 2, 2))
        torch.testing.assert_close(
            value[0, 0].float(), torch.tensor([[-1.5, 0.2], [1.5, -0.4]]),
            atol=1e-3, rtol=1e-3,
        )
        torch.testing.assert_close(
            value[0, 1].float(), torch.tensor([[1.0, 1.0], [0.0, 1.0]])
        )
        with self.assertRaisesRegex(ValueError, "clip"):
            HeightMapObservation("scan", clip=(1.5, -1.5))


class LastContactPositionTests(unittest.TestCase):
    def test_world_body_and_yaw_frames(self):
        pose = torch.tensor([[[1.0, 2.0, 0.5, 0.0, 0.0, 0.0, 1.0]]])
        physical = TensorDict({
            "feet": {"last_contact_pose_w": pose},
            "robot": {"body_pose_w": torch.tensor([[
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.70710678, 0.70710678],
            ]])},
        }, [1])
        slots = torch.tensor([0])
        world = LastContactPosition(
            "feet", frame="world", _root=0, _indices=slots, _shape=torch.Size((1, 3)),
        )
        torch.testing.assert_close(world(physical, mdp_state(1)), pose[..., :3])
        body = LastContactPosition(
            "feet", frame="body", _root=0, _indices=slots, _shape=torch.Size((1, 3)),
        )
        relative = body(physical, mdp_state(1))
        torch.testing.assert_close(relative, torch.tensor([[[1.0, -1.0, 0.5]]]), atol=1e-5, rtol=1e-5)
        yaw = LastContactPosition(
            "feet", frame="yaw", _root=0, _indices=slots, _shape=torch.Size((1, 3)),
        )
        torch.testing.assert_close(yaw(physical, mdp_state(1)), relative, atol=1e-5, rtol=1e-5)

    def test_selects_a_subset_of_sensor_bodies(self):
        pose = torch.tensor([[[1.0, 0.0, 0.0, 0, 0, 0, 1], [4.0, 5.0, 6.0, 0, 0, 0, 1]]])
        physical = TensorDict({"feet": {"last_contact_pose_w": pose}}, [1])
        term = LastContactPosition(
            "feet", _indices=torch.tensor([1]), _shape=torch.Size((1, 3)),
        )
        torch.testing.assert_close(term(physical, mdp_state(1)), pose[:, 1:, :3])


class SpatialGroupTests(unittest.TestCase):
    def test_vector_groups_still_flatten(self):
        group = ObservationGroup({"a": Vector(torch.Size((2, 3))), "b": Vector(torch.Size((4,)))})
        self.assertFalse(group.spatial)
        self.assertEqual(group.shape, torch.Size((10,)))
        self.assertEqual(group(None, mdp_state()).shape, (3, 10))

    def test_spatial_groups_keep_grids_and_concatenate_channels(self):
        group = ObservationGroup({"h": Grid(torch.Size((2, 4, 5))), "d": Grid(torch.Size((1, 4, 5)))})
        group = group._initialize(None)
        self.assertTrue(group.spatial)
        self.assertEqual(group.shape, torch.Size((3, 4, 5)))
        value = group(None, mdp_state())
        self.assertEqual((value.shape, value.dtype), ((3, 3, 4, 5), torch.float16))

    def test_invalid_spatial_groups_raise(self):
        with self.assertRaisesRegex(ValueError, "mixes spatial"):
            ObservationGroup({"h": Grid(torch.Size((1, 4, 5))), "v": Vector(torch.Size((3,)))})
        with self.assertRaisesRegex(ValueError, "equal H and W"):
            ObservationGroup({"a": Grid(torch.Size((1, 4, 5))), "b": Grid(torch.Size((1, 4, 6)))})._initialize(None)
        with self.assertRaisesRegex(ValueError, "one dtype"):
            ObservationGroup({"a": Grid(torch.Size((1, 4, 5))), "b": Grid(torch.Size((1, 4, 5)), torch.uint8)})(
                None, mdp_state())
        with self.assertRaisesRegex(ValueError, "spatial"):
            History(Grid(torch.Size((1, 4, 5))), steps=2)

    def test_spatial_symmetry_reflects_width(self):
        group = ObservationGroup({"h": Grid(torch.Size((2, 4, 5))), "d": Grid(torch.Size((1, 4, 5)))})._initialize(None)
        mirror = group.symmetry_transform(None)
        value = group(None, mdp_state()).float()
        torch.testing.assert_close(mirror(value), value.flip(-1))
        torch.testing.assert_close(mirror(mirror(value)), value)
        mixed = ObservationGroup({"h": Grid(torch.Size((1, 4, 5))), "d": Grid(torch.Size((1, 4, 5)), flip=False)})
        with self.assertRaisesRegex(ValueError, "share a width reflection"):
            mixed._initialize(None).symmetry_transform(None)


class PerChannelNormalizationTests(unittest.TestCase):
    def test_stats_shape_pools_spatial_dimensions(self):
        for decay in (1.0, 0.9):
            norm = EmpiricalNormalization((2, 3, 4), stats_shape=(2, 1, 1), decay=decay)
            values = torch.randn(5, 2, 3, 4) * torch.tensor([1.0, 10.0]).view(2, 1, 1) + 3
            norm.update(values)
            self.assertEqual(norm.sum.shape, (2, 1, 1))
            self.assertEqual(norm.count.item(), 5 * 3 * 4)
            mean = values.mean((0, 2, 3), keepdim=True)
            std = values.var((0, 2, 3), keepdim=True, correction=0).sqrt()
            torch.testing.assert_close(norm.normalize(values), (values - mean[0]) / std[0], atol=1e-4, rtol=1e-4)
        with self.assertRaisesRegex(ValueError, "broadcast"):
            EmpiricalNormalization((2, 3, 4), stats_shape=(3, 1, 1))
        with self.assertRaisesRegex(ValueError, "trailing shape"):
            EmpiricalNormalization((2, 3, 4), stats_shape=(2, 1, 1))(torch.zeros(5, 2, 3, 5))


class ExteroEncoderTests(unittest.TestCase):
    def test_fuse_width_mirror_and_empty(self):
        torch.manual_seed(0)
        encoder = ExteroEncoder({"extero": torch.Size((2, 5, 7))}, {"extero": ConvEncoderConfig((4, 8), 8)}, vector_dim=4)
        spatial = TensorDict({"extero": torch.randn(3, 2, 2, 5, 7).half()}, [3, 2])
        encoder.update(spatial)
        vector = torch.randn(3, 2, 4)
        fused = encoder.fuse(vector, spatial)
        self.assertEqual(fused.shape, (3, 2, 4 + 8))
        torch.testing.assert_close(fused[..., :4], vector)
        mirror = SymmetryTransform(list(reversed(range(7))), (1,) * 7)
        flipped = TensorDict({"extero": spatial["extero"].flip(-1)}, [3, 2])
        torch.testing.assert_close(encoder.fuse(vector, spatial, {"extero": mirror}), encoder.fuse(vector, flipped))
        signed = SymmetryTransform(list(reversed(range(7))), (1,) * 7, channel_signs=(1, -1))
        flipped["extero"][..., 1, :, :].neg_()
        torch.testing.assert_close(encoder.fuse(vector, spatial, {"extero": signed}), encoder.fuse(vector, flipped))
        empty = ExteroEncoder({}, {}, vector_dim=4)
        self.assertEqual(empty.width, 0)
        self.assertIs(empty.fuse(vector, None), vector)


def _ppo_batch(learner, steps=4, worlds=6, shape=(2, 5, 7)):
    torch.manual_seed(1)

    def observation():
        return TensorDict({"state": torch.randn(worlds, 2), "extero": torch.randn(worlds, *shape).half()}, [worlds])

    from newrl.algos.common.replay import ReplayBuffer
    learner.rollout = ReplayBuffer(steps, worlds, learner.device)
    current = observation()
    for _ in range(steps):
        row = learner.act(TensorDict({"observation": current}, [worlds]))
        successor = observation()
        row["next"] = TensorDict({
            "observation": successor,
            "reward": {"task": torch.randn(worlds, 1)},
            "terminated": torch.zeros(worlds, 1, dtype=torch.bool),
            "done": torch.zeros(worlds, 1, dtype=torch.bool),
        }, [worlds])
        learner.record(row)
        current = successor
    return learner.rollout.storage.transpose(0, 1)


class PPOExteroTests(unittest.TestCase):
    def config(self, cls=PPOConfig, **kwargs):
        return cls(policy_obs_keys=("state",), critic_obs_keys=("state",), actor_hidden=(8,), critic_hidden=(8,),
                   policy_encoders={"extero": ConvEncoderConfig((4, 8), 8)},
                   critic_encoders={"extero": ConvEncoderConfig((4, 8), 6)}, num_minibatches=2, capture_update=False, **kwargs)

    def test_act_and_update_features_match_and_stats_refresh_after_update(self):
        shapes = {"extero": torch.Size((2, 5, 7))}
        learner = PPO(self.config(), policy_dim=2, critic_dim=2, action_dim=2,
                      policy_extero=shapes, critic_extero=shapes)
        self.assertEqual(learner.actor.backbone.layers[0].in_features, 2 + 8)
        learner.policy_extero.update(TensorDict({"extero": torch.randn(10, 2, 5, 7) * 3}, [10]))
        count = learner.policy_extero.norms["extero"].count.clone()
        batch = _ppo_batch(learner)
        # Acting reads frozen spatial statistics.
        torch.testing.assert_close(learner.policy_extero.norms["extero"].count, count)
        self.assertEqual(batch["extero", "extero"].dtype, torch.float16)
        self.assertNotIn(("next", "extero", "extero"), batch.keys(True, True))
        self.assertIn(("next", "value"), batch.keys(True, True))
        # The update recomputes exactly the act-time log probabilities: the first ratio is one.
        with torch.no_grad():
            features = learner.policy_extero.fuse(batch["policy_observation"], batch["extero"])
            torch.testing.assert_close(learner.actor.log_prob(features, batch["action"]), batch["action_log_prob"])
        metrics = learner._train_batch(batch)
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in metrics.values()))
        self.assertGreater(learner.policy_extero.norms["extero"].count.item(), count.item())
        self.assertGreater(learner.critic_extero.norms["extero"].count.item(), 0)

    def test_symaug_mirrors_spatial_groups(self):
        shapes = {"extero": torch.Size((2, 5, 7))}
        mirror = SymmetryTransform(list(range(2)), (1, 1))
        action_mirror = SymmetryTransform([1, 0], (1, 1))
        width = SymmetryTransform(list(reversed(range(7))), (1,) * 7)
        learner = PPOSymAug(self.config(PPOSymAugConfig), policy_dim=2, critic_dim=2, action_dim=2,
                            policy_extero=shapes, critic_extero=shapes, observation_mirror=mirror, critic_observation_mirror=mirror,
                            action_mirror=action_mirror, extero_mirrors={"extero": width})
        metrics = learner._train_batch(_ppo_batch(learner))
        self.assertTrue(torch.isfinite(torch.tensor(metrics["actor/symmetry_loss"])))
        with self.assertRaisesRegex(ValueError, "width reflection"):
            PPOSymAug(self.config(PPOSymAugConfig), policy_dim=2, critic_dim=2, action_dim=2,
                      policy_extero=shapes, observation_mirror=mirror, critic_observation_mirror=mirror, action_mirror=action_mirror)


class SpatialShapeTests(unittest.TestCase):
    def test_spatial_shapes_skip_absent_and_reject_vectors(self):
        class FakeMDP:
            observations = {
                "proprio": ObservationGroup({"a": Vector(torch.Size((3,)))}),
                "extero": ObservationGroup({"h": Grid(torch.Size((2, 4, 5)))})._initialize(None),
            }

        self.assertEqual(spatial_shapes(FakeMDP, ("extero", "camera")), {"extero": torch.Size((2, 4, 5))})
        with self.assertRaisesRegex(ValueError, "vector group"):
            spatial_shapes(FakeMDP, ("proprio",))
        from newrl.algos.common.batch import group_width
        with self.assertRaisesRegex(ValueError, "spatial"):
            group_width(FakeMDP, ("proprio", "extero"))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class HikingExteroTests(unittest.TestCase):
    def test_hiking_scan_is_a_compact_spatial_group(self):
        from newrl.commands import with_used_observations
        from newrl.tasks.hiking.configs import AnymalHikingTrack
        from newrl.core.env import StatefulEnvironment

        task = replace(AnymalHikingTrack(), num_envs=2)
        kept = with_used_observations(task, PPOConfig())
        self.assertIn("extero", kept.mdp.observations)
        env = StatefulEnvironment(kept)
        observation = env.reset()["observation"]
        self.assertEqual(observation["extero"].shape, (2, 2, 15, 17))
        self.assertEqual(observation["extero"].dtype, torch.float16)
        self.assertEqual(observation["command"].shape[-1], env.mdp.observations["command"].shape.numel())
        mirror = env.observation_symmetry_transform(("extero",)).to(env.device)
        torch.testing.assert_close(mirror(observation["extero"].float()), observation["extero"].float().flip(-1))
        with self.assertRaisesRegex(ValueError, "on their own"):
            env.observation_symmetry_transform(("proprio", "extero"))
        learner = PPOConfig().build(env)
        self.assertEqual(learner.policy_extero.names, ("extero",))


if __name__ == "__main__":
    unittest.main()
