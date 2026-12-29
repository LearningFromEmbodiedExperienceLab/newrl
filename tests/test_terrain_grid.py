"""Merged terrain meshes, the triangle grid, and collision overlapped with Steel's dynamics."""

import unittest
from collections import Counter
from dataclasses import replace

import newton
import torch
from tensordict import TensorDict

from newrl.collision import TerrainGridCollisionConfig
from newrl.core.env import SolverCapacityError, StatefulEnvironment
from newrl.solver_adapters import MujocoSimConfig, SteelSimConfig
from newrl.tasks.locomotion import configs
from newrl.tasks.locomotion.configs import A2LocoRough, G1LocoRough
from newrl.utils.config import cs, dump, load


def _task(factory=A2LocoRough, *, worlds=64, **changes):
    task = factory()
    return replace(task, **{
        "num_envs": worlds, "compile_mdp": False, "collision": TerrainGridCollisionConfig(),
        "solver": SteelSimConfig(articulation_constraint_max=512, contact_gap=0.015),
    } | changes)


def _action(env, step):
    phase = torch.arange(env.num_envs * env.action_dim, device=env.device).view(env.num_envs, -1)
    return TensorDict({"action": 0.5 * (phase + 0.4 * step).sin()}, [env.num_envs])


class ConfigTests(unittest.TestCase):
    def test_round_trip_and_validation(self):
        task = _task()
        self.assertEqual(load(dump(task)), task)
        for bad in ({"cell_size": 0.0}, {"contacts_per_world": 0}):
            with self.assertRaises(ValueError):
                TerrainGridCollisionConfig(**bad)
        for bad in ({"contact_warmstart": True}, {"friction": "patches"}):
            with self.assertRaisesRegex(ValueError, "overlap_collision"):
                SteelSimConfig(overlap_collision=True, **bad)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TerrainGridTests(unittest.TestCase):
    def _contacts(self, pipeline, contacts, env):
        pipeline.collide(env.state, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        # Counting repeats per pair keeps the comparison independent of contact order.
        repeats = Counter()
        rows = []
        for pair in zip(*(getattr(contacts, f"rigid_contact_shape{i}").numpy()[:count].tolist() for i in (0, 1))):
            rows.append((*pair, repeats[pair]))
            repeats[pair] += 1
        return rows

    def _triangles(self, pipeline):
        narrow = pipeline.narrow_phase
        count = int(narrow.triangle_pairs_count.numpy()[0])
        return set(map(tuple, narrow.triangle_pairs.numpy()[:count]))

    def test_contacts_match_newton(self):
        # The triangles must agree. Newton's contact reduction may then keep a few different
        # contacts when the same triangles arrive in another order; two Newton passes can too.
        for factory in (A2LocoRough, G1LocoRough):
            with self.subTest(factory.__name__):
                env = StatefulEnvironment(_task(factory, worlds=128))
                env.reset()
                reference = newton.CollisionPipeline(env.model)
                expected = reference.contacts()
                for step in range(60):
                    env.step_(_action(env, step))
                    if step not in (20, 40, 59):
                        continue
                    want = self._contacts(reference, expected, env)
                    got = self._contacts(env.collision, env.contacts, env)
                    # Enough pairs that the grid, not Newton's small-batch search, answered.
                    narrow = env.collision.narrow_phase
                    self.assertGreater(int(narrow.shape_pairs_mesh_count.numpy()[0]), narrow.num_tile_blocks)
                    self.assertGreater(len(want), 64)
                    found, known = self._triangles(env.collision), self._triangles(reference)
                    self.assertTrue(found and found <= known)
                    self.assertLess(len(set(want) ^ set(got)), 0.02 * len(want))

    def test_overlap_keeps_the_trajectory(self):
        states = []
        for overlap in (False, True):
            solver = SteelSimConfig(
                iterations=4, update_mass_matrix_interval=2, articulation_constraint_max=512,
                contact_gap=0.015, overlap_collision=overlap,
            )
            env = StatefulEnvironment(_task(worlds=128, solver=solver, deterministic=True))
            env.reset()
            for step in range(40):
                env.step_(_action(env, step))
            states.append((env.scene.read(env.state, env.observables).clone(), env))
        torch.testing.assert_close(states[0][0], states[1][0], rtol=0, atol=0)

    def test_capacity_guard(self):
        env = StatefulEnvironment(_task(collision=TerrainGridCollisionConfig(contacts_per_world=1)))
        env.reset()
        with self.assertRaisesRegex(SolverCapacityError, "contacts_per_world"):
            for step in range(40):
                env.step_(_action(env, step))

    def test_terrain_overrides(self):
        with self.assertRaisesRegex(ValueError, "single triangle mesh"):
            StatefulEnvironment(replace(configs.AnymalLocoFlat(), num_envs=2, collision=TerrainGridCollisionConfig()))
        env = StatefulEnvironment(_task(worlds=2, terrain=cs.get("terrain", "rough_easy")))
        self.assertEqual(len(env.scene.terrain_shapes), 1)

    def test_mujoco_solver(self):
        env = StatefulEnvironment(_task(solver=MujocoSimConfig()))
        env.reset()
        for step in range(10):
            env.step_(_action(env, step))
        self.assertEqual(len(env.scene.terrain_shapes), 1)

    def test_single_world_defaults(self):
        # Playback runs one world, so the pooled buffers hold only one world's share.
        for name in ("A2LocoRough", "AnymalLocoRough", "SpotLocoRough", "AS2LocoRough"):
            with self.subTest(name):
                env = StatefulEnvironment(replace(getattr(configs, name)(), num_envs=1, compile_mdp=False))
                env.reset()
                for step in range(150):
                    env.step_(_action(env, step))


if __name__ == "__main__":
    unittest.main()
