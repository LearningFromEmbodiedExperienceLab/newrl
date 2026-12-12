"""Joint observation noise: pure, bounded, per joint, fresh per episode, consistent with History."""
import unittest
from types import SimpleNamespace

import torch
from tensordict import TensorDict

from newrl.core.mdp import MDP, ObservationGroup
from newrl.core.mdp import History
from newrl.mdp.observations import JointPosition, JointVelocity
from newrl.utils.hashing import initial_keys
from newrl.utils.string import resolve_scene_names


def scene(worlds: int = 4):
    names = ("robot/left_knee", "robot/right_knee", "robot/waist")
    robot = SimpleNamespace(
        joint_names=names, joint_q_indices=torch.zeros(worlds, 3, dtype=torch.long),
        joint_qd_indices=torch.zeros(worlds, 3, dtype=torch.long), model_parameters={}, body_names=(),
        find_joints=lambda query, preserve=False: (resolve_scene_names(query, names, preserve), None),
    )
    return SimpleNamespace(entities={"robot": robot})


def state(keys: torch.Tensor, step: int) -> TensorDict:
    return TensorDict({"noise_key": keys, "episode_step": torch.full_like(keys, step)}, [len(keys)])


class ObservationNoiseTests(unittest.TestCase):
    def test_noise_is_pure_bounded_and_per_joint(self):
        worlds = 20000
        term = JointPosition("robot", noise_std={".*_knee": 0.1})._initialize(scene(worlds))
        physical = TensorDict({"robot": {"joint_pos": torch.ones(worlds, 3)}}, [worlds])
        keys = initial_keys(3, worlds, "cpu")
        noise = term(physical, state(keys, 5)) - 1
        torch.testing.assert_close(term(physical, state(keys, 5)) - 1, noise)  # same inputs, same noise
        self.assertEqual(noise[:, 2].abs().max().item(), 0.0)  # waist is not matched: exact
        self.assertLessEqual(noise.abs().max().item(), 0.3 + 1e-6)  # clamped to 3 std
        self.assertAlmostEqual(noise[:, :2].mean().item(), 0.0, delta=0.002)
        self.assertAlmostEqual(noise[:, :2].std().item(), 0.1 * 0.9865, delta=0.002)  # clamped normal
        self.assertLess((noise[:, 0] * noise[:, 1]).mean().abs().item(), 3e-4)  # joints independent
        self.assertFalse(torch.allclose(term(physical, state(keys, 6)) - 1, noise))  # next step differs
        self.assertFalse(torch.equal(noise[0], noise[1]))  # worlds differ
        velocity = JointVelocity("robot", noise_std=0.1)._initialize(scene(worlds))
        moving = TensorDict({"robot": {"joint_vel": torch.ones(worlds, 3)}}, [worlds])
        self.assertFalse(torch.allclose(velocity(moving, state(keys, 5))[:, :2] - 1, noise[:, :2]))  # own stream
        reseeded = JointPosition("robot", noise_std={".*_knee": 0.1}, noise_seed=1)._initialize(scene(worlds))
        self.assertFalse(torch.allclose(reseeded(physical, state(keys, 5)) - 1, noise))
        with self.assertRaises(ValueError):
            JointPosition("robot", noise_std=-0.1)

    def test_projected_gravity_noise_is_per_axis_and_bounded(self):
        from newrl.mdp.observations import ProjectedGravity

        worlds = 20000
        robot = SimpleNamespace(find_bodies=lambda names, preserve=False: ([1], None),
                                body_indices=torch.zeros(worlds, 3, dtype=torch.long))
        term = ProjectedGravity("robot", "pelvis", noise_std=0.02)._initialize(SimpleNamespace(entities={"robot": robot}))
        down = torch.zeros(worlds, 3, 3)
        down[..., 2] = -1
        physical = TensorDict({"robot": {"projected_gravity": down}}, [worlds])
        keys = initial_keys(1, worlds, "cpu")
        observed = term(physical, state(keys, 2))
        self.assertEqual(observed.shape, (worlds, 1, 3))
        torch.testing.assert_close(term(physical, state(keys, 2)), observed)
        torch.testing.assert_close(observed.norm(dim=-1), torch.ones(worlds, 1))  # still a unit direction
        tilt = observed[..., :2]  # horizontal components: the noise, rescaled by about 1
        self.assertLessEqual(tilt.abs().max().item(), 0.06 / 0.94 + 1e-6)  # 3 std, over the shortest norm
        self.assertAlmostEqual(tilt.std().item(), 0.02 * 0.9865, delta=0.0005)
        self.assertLess((tilt[..., 0] * tilt[..., 1]).mean().abs().item(), 1e-5)

    def test_resets_advance_keys_of_reset_worlds_only(self):
        mdp = MDP(observations={"policy": ObservationGroup({"q": JointPosition("robot", noise_std=0.1)})})
        mdp = mdp._initialize(scene())
        initial = mdp.initial_state(4, 3, "cpu")
        self.assertIn("noise_key", mdp.replay_fields)
        self.assertEqual(len(set(initial["noise_key"].flatten().tolist())), 4)
        reset, _ = mdp.prepare_reset(initial, torch.tensor([1, 3]))
        changed = (reset["noise_key"] != initial["noise_key"]).flatten().tolist()
        self.assertEqual(changed, [False, True, False, True])
        self.assertEqual(MDP(noise_seed=7)._initialize(scene()).initial_state(4, 3, "cpu")["noise_key"].tolist(),
                         MDP(noise_seed=7)._initialize(scene()).initial_state(4, 3, "cpu")["noise_key"].tolist())

    def test_history_stores_the_noise_of_each_observed_step(self):
        noisy = JointPosition("robot", noise_std=0.1)
        mdp = MDP(observations={"policy": ObservationGroup({"history": History(noisy, steps=2), "now": noisy})})
        mdp = mdp._initialize(scene())
        physical = TensorDict({"robot": {"joint_pos": torch.zeros(4, 3)}}, [4])
        current = mdp.initial_state(4, 3, "cpu")
        current, _ = mdp.prepare_reset(current, slice(None))
        current = mdp.finalize_reset(physical, current, slice(None))
        reset_observation = mdp.compute_observation(physical, current)["policy"]
        torch.testing.assert_close(reset_observation[:, 3:6], reset_observation[:, 6:])  # history == now at reset
        _, result = mdp.step(physical, current, torch.zeros(4, 3))
        observation = result["observation", "policy"]
        torch.testing.assert_close(observation[:, 3:6], observation[:, 6:])  # newest sample == now
        torch.testing.assert_close(observation[:, :3], reset_observation[:, 6:])  # previous sample kept its noise
        self.assertFalse(torch.allclose(observation[:, 6:], reset_observation[:, 6:]))


if __name__ == "__main__":
    unittest.main()
