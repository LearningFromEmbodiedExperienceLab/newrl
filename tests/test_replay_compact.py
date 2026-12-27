"""Compact frame-table storage in the replay buffer."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from tensordict import TensorDict

from newrl.algos.common.policy_evaluation import n_step_return
from newrl.algos.common.replay import (
    ARCHIVE_VERSION, CompactField, ReplayBuffer, compact_observations, rollout_row,
    sample_replay_batches,
)

GRID = (3, 4, 5)
INTERVAL = 5


def transition(step: torch.Tensor, done: torch.Tensor, frame: torch.Tensor) -> TensorDict:
    """One real transition whose grid is the frame held at `step`."""
    worlds = len(step)
    successor = torch.where(done, torch.zeros_like(step), step + 1)
    return TensorDict({
        "observation": TensorDict({
            "extero": frame[torch.arange(worlds), step // INTERVAL],
            "proprio": torch.stack((step.float(), torch.arange(worlds).float()), -1),
        }, [worlds]),
        "action": torch.zeros(worlds, 2),
        "mdp_state": TensorDict({"episode_step": step[:, None].clone()}, [worlds]),
        "next": TensorDict({
            "observation": TensorDict({
                "extero": frame[torch.arange(worlds), (step + 1) // INTERVAL],
                "proprio": torch.stack((successor.float(), torch.arange(worlds).float()), -1),
            }, [worlds]),
            "reward": TensorDict({"task": torch.zeros(worlds, 1)}, [worlds]),
            "terminated": done[:, None].clone(),
            "done": done[:, None].clone(),
        }, [worlds]),
    }, [worlds])


class CompactReplayTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.worlds, self.steps = 3, 40
        # A distinct grid per world and per capture, so a resolved frame
        # identifies exactly which capture it came from.
        self.frames = torch.arange(
            self.worlds * 32 * 60, dtype=torch.float32
        ).reshape(self.worlds, 32, *GRID)

    def test_checkpoint_archive_round_trip_and_sampling(self) -> None:
        replay = ReplayBuffer(2, self.worlds, "cpu")
        for step in range(2):
            row = transition(torch.full((self.worlds,), step, dtype=torch.int64),
                             torch.zeros(self.worlds, dtype=torch.bool), self.frames)
            if replay.storage is None:
                replay.build(row)
            replay.add_checkpoint(
                TensorDict({"joint_q": torch.full((self.worlds, 4), step)}, [self.worlds]),
                TensorDict({"episode_step": torch.full((self.worlds, 1), step, dtype=torch.long)}, [self.worlds]),
            )
            replay.add(row)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prior.pt"
            replay.save(path)
            restored = ReplayBuffer.from_rollout(path)
            sim, mdp = restored.sample_checkpoints(5, "cpu")
            self.assertEqual(sim.batch_size, torch.Size([5]))
            self.assertEqual(mdp.batch_size, torch.Size([5]))
            torch.testing.assert_close(sim["joint_q"], mdp["episode_step"].expand(-1, 4))

    def fill(self, capacity: int, *, margin: int = 2, ends: tuple[int, ...] = ()) -> ReplayBuffer:
        replay = ReplayBuffer(
            capacity, self.worlds, "cpu", compact=[CompactField("extero", INTERVAL, margin)]
        )
        step = torch.zeros(self.worlds, dtype=torch.int64)
        capture = torch.zeros(self.worlds, dtype=torch.int64)
        for index in range(self.steps):
            done = torch.tensor([index in ends and world == 0 for world in range(self.worlds)])
            row = transition(step + capture * 0, done, self.frames[:, : 32])
            # Index the per-world frame stack by this episode's capture count.
            row["observation", "extero"] = self.frames[torch.arange(self.worlds), capture + step // INTERVAL]
            row["next", "observation", "extero"] = self.frames[
                torch.arange(self.worlds), capture + (step + 1) // INTERVAL
            ]
            if replay.storage is None:
                replay.build(row)
            replay.add(row)
            # Remember what the ring should hand back for this step.
            self.expected = getattr(self, "expected", [])
            self.expected.append((
                row["observation", "extero"].clone(),
                row["next", "observation", "extero"].clone(),
            ))
            capture = torch.where(done, capture + (step + 1) // INTERVAL + 1, capture)
            step = torch.where(done, torch.zeros_like(step), step + 1)
        return replay

    def test_unfinished_prior_bootstraps_at_recording_boundary(self):
        replay = ReplayBuffer(1, self.worlds, "cpu")
        row = transition(torch.zeros(self.worlds, dtype=torch.long),
                         torch.zeros(self.worlds, dtype=torch.bool), self.frames)
        replay.build(row)
        replay.add(row)
        replay.compute_return(.99, lambda r: r["task"])
        self.assertFalse(replay.storage["return_complete"].any())
        batch, _, _ = replay.sample_windows(8, 3, allow_partial=True)
        after = batch["next"]
        _, discount, index = n_step_return(after["reward", "task"], after["terminated"],
                                           after["done"], batch["valid"], gamma=.99)
        self.assertFalse(index.any())
        torch.testing.assert_close(discount, torch.full_like(discount, .99))
        self.assertTrue((after["observation", "proprio"][:, 0, 0] == 1).all())

    def test_window_coordinates_after_wraparound(self) -> None:
        replay = self.fill(13)
        batch, rows, worlds = replay.sample_windows(64, 4, allow_partial=True)
        self.assertEqual(batch.batch_size, (64, 4))
        self.assertEqual(batch["valid"].shape, (64, 4, 1))
        first = batch["observation", "proprio"][:, 0].long()
        torch.testing.assert_close(rows, first[:, 0] % replay.capacity)
        torch.testing.assert_close(worlds, first[:, 1])
        expected = first[:, :1] + torch.arange(4) < self.steps
        torch.testing.assert_close(batch["valid"].squeeze(-1), expected)

    def test_every_window_resolves_to_the_frame_it_saw(self) -> None:
        """A sampled row carries the grid that was in force when it was added.

        Checked through the public sampler, against the step and world the
        dense columns of the same row record.
        """
        replay = self.fill(self.steps)
        batch = replay.sample_windows(64, 4).batch
        self.assertEqual(batch["observation", "extero"].shape, (64, 4, *GRID))
        self.assertEqual(batch["observation", "extero"].dtype, torch.float32)
        self.assertTrue(batch["valid"].all(), "a matched table evicts nothing")
        for name, offset in (("observation", 0), (("next", "observation"), 1)):
            dense = batch[name, "proprio"]
            step, world = dense[..., 0].to(torch.int64), dense[..., 1].to(torch.int64)
            # No episode ends in this fixture, so capture index is step // interval.
            expected = self.frames[world, step // INTERVAL]
            torch.testing.assert_close(batch[name, "extero"], expected)
            self.assertEqual(offset, offset)

    def test_the_ring_no_longer_holds_the_grids(self) -> None:
        """The compact group is out of the dense storage entirely."""
        replay = self.fill(self.steps)
        keys = set(replay.storage.keys(True, True))
        self.assertNotIn(("observation", "extero"), keys)
        self.assertNotIn(("next", "observation", "extero"), keys)
        self.assertIn(("observation", "proprio"), keys)

    def test_resolution_does_not_mutate_storage(self) -> None:
        """Sampling twice resolves to the same frames."""
        replay = self.fill(self.steps)
        torch.manual_seed(7)
        first = replay.sample_windows(16, 3).batch["observation", "extero"].clone()
        torch.manual_seed(7)
        second = replay.sample_windows(16, 3).batch["observation", "extero"]
        torch.testing.assert_close(first, second)

    def test_frames_resolve_exactly_as_added(self) -> None:
        """Every stored step resolves to the grid that step was given."""
        replay = self.fill(self.steps)
        rows = torch.arange(self.steps)
        worlds = torch.arange(self.worlds)
        batch = replay.storage[rows[:, None].expand(-1, self.worlds), worlds.expand(self.steps, -1)]
        live = replay._resolve(
            batch, rows[:, None].expand(-1, self.worlds), worlds.expand(self.steps, -1)
        )
        self.assertTrue(live.all(), "nothing was evicted at exactly matched capacity")
        for step, (observed, successor) in enumerate(self.expected):
            torch.testing.assert_close(batch["observation", "extero"][step], observed)
            torch.testing.assert_close(batch["next", "observation", "extero"][step], successor)

    def test_successor_and_next_decision_share_one_row(self) -> None:
        """The table holds one copy per capture, not one per step."""
        replay = self.fill(self.steps)
        rows = replay.frames["extero"].shape[1]
        self.assertEqual(rows, -(-self.steps // INTERVAL) + 1 + 2)
        # 40 steps of 3 worlds reference 2 * 40 * 3 grids; the table holds 11 per world.
        self.assertLess(rows * self.worlds, 2 * self.steps * self.worlds)
        ids = replay.frame_ids["extero"]
        # A step's successor id is the next step's decision-time id.
        torch.testing.assert_close(ids[:-1, :, 1], ids[1:, :, 0])

    def test_a_reset_rephases_capture_without_colliding(self) -> None:
        """Frames from before and after a reset never share a slot id."""
        replay = self.fill(self.steps, ends=(7, 19))
        ids = replay.frame_ids["extero"][:, 0, 0]
        self.assertTrue((ids.diff() >= 0).all(), "ids are monotonic across episodes")
        rows = torch.arange(self.steps)
        worlds = torch.arange(self.worlds)
        batch = replay.storage[rows[:, None].expand(-1, self.worlds), worlds.expand(self.steps, -1)]
        replay._resolve(batch, rows[:, None].expand(-1, self.worlds), worlds.expand(self.steps, -1))
        for step, (observed, _) in enumerate(self.expected):
            torch.testing.assert_close(batch["observation", "extero"][step], observed)

    def test_an_undersized_table_reports_eviction_instead_of_wrong_frames(self) -> None:
        """A margin too small marks stale rows invalid rather than resolving them."""
        replay = ReplayBuffer(
            self.steps, self.worlds, "cpu", compact=[CompactField("extero", INTERVAL, 0)]
        )
        step = torch.zeros(self.worlds, dtype=torch.int64)
        for index in range(self.steps):
            # End every episode after two steps, so capture re-phases constantly
            # and the table is asked to hold far more frames than it has rows.
            done = torch.ones(self.worlds, dtype=torch.bool) if index % 2 else torch.zeros(self.worlds, dtype=torch.bool)
            row = transition(step, done, self.frames)
            if replay.storage is None:
                replay.build(row)
            replay.add(row)
            step = torch.where(done, torch.zeros_like(step), step + 1)
        batch = replay.sample_windows(128, 2).batch
        self.assertFalse(batch["valid"].all(), "stale rows must be reported")
        self.assertGreater(replay.evicted, 0)

    def test_build_rejects_a_group_the_transition_lacks(self) -> None:
        replay = ReplayBuffer(8, self.worlds, "cpu", compact=[CompactField("depth", INTERVAL)])
        row = transition(torch.zeros(self.worlds, dtype=torch.int64),
                         torch.zeros(self.worlds, dtype=torch.bool), self.frames)
        with self.assertRaisesRegex(ValueError, "not in the transition"):
            replay.build(row)

    def test_add_before_build_raises(self) -> None:
        replay = ReplayBuffer(8, self.worlds, "cpu", compact=[CompactField("extero", INTERVAL)])
        row = transition(torch.zeros(self.worlds, dtype=torch.int64),
                         torch.zeros(self.worlds, dtype=torch.bool), self.frames)
        with self.assertRaisesRegex(ValueError, "Build replay storage"):
            replay.add(row)

    def test_compact_and_dense_buffers_mix(self) -> None:
        """A compact online buffer concatenates with a dense prior."""
        online = self.fill(self.steps)
        dense = ReplayBuffer(self.steps, self.worlds, "cpu")
        step = torch.zeros(self.worlds, dtype=torch.int64)
        for _ in range(self.steps):
            row = transition(step, torch.zeros(self.worlds, dtype=torch.bool), self.frames)
            if dense.storage is None:
                dense.build(row)
            dense.add(row)
            step = step + 1
        dense.storage["return_to_go"] = torch.zeros(self.steps, self.worlds, 1)
        dense.storage["return_complete"] = torch.zeros(self.steps, self.worlds, 1, dtype=torch.bool)
        (batch,), count = sample_replay_batches(online, dense, 32, 0.5, 2, 1)
        self.assertEqual(count, 16)
        self.assertEqual(batch["observation", "extero"].shape, (32, 2, *GRID))

    def test_subsample_moves_frame_slots_with_their_worlds(self) -> None:
        replay = self.fill(self.steps)
        before = replay.frames["extero"].clone()
        replay.subsample_envs(1 / 3, seed=1)
        self.assertEqual(replay.num_envs, 1)
        self.assertEqual(replay.frames["extero"].shape[0], 1)
        matches = [
            world for world in range(self.worlds)
            if torch.equal(before[world], replay.frames["extero"][0])
        ]
        self.assertEqual(len(matches), 1, "exactly one world's table rows survive")
        batch = replay.sample_windows(32, 2).batch
        self.assertTrue(batch["valid"].all(), "the kept world resolves cleanly")
        dense = batch["observation", "proprio"]
        step, world = dense[..., 0].to(torch.int64), dense[..., 1].to(torch.int64)
        self.assertTrue((world == matches[0]).all(), "only the kept world is sampled")
        torch.testing.assert_close(
            batch["observation", "extero"], self.frames[world, step // INTERVAL]
        )


class SoleCompactGroupTest(unittest.TestCase):
    """A camera group can be the only observation group in the transition."""

    def row(self, step: int, grid: torch.Tensor) -> TensorDict:
        return TensorDict({
            "observation": TensorDict({"extero": grid[step // INTERVAL][None]}, [1]),
            "mdp_state": TensorDict({"episode_step": torch.tensor([[step]])}, [1]),
            "next": TensorDict({
                "observation": TensorDict({"extero": grid[(step + 1) // INTERVAL][None]}, [1]),
                "done": torch.zeros(1, 1, dtype=torch.bool),
            }, [1]),
        }, [1])

    def test_an_emptied_observation_group_still_resolves(self) -> None:
        grid = torch.arange(8 * 60, dtype=torch.float32).reshape(8, *GRID)
        replay = ReplayBuffer(20, 1, "cpu", compact=[CompactField("extero", INTERVAL)])
        replay.build(self.row(0, grid))
        for step in range(20):
            replay.add(self.row(step, grid))
        self.assertEqual(list(replay.storage["observation"].keys()), [])
        batch = replay.sample_windows(16, 2).batch
        self.assertTrue(batch["valid"].all())
        self.assertEqual(batch["observation", "extero"].shape, (16, 2, *GRID))
        step = batch["mdp_state", "episode_step"][..., 0]
        torch.testing.assert_close(batch["observation", "extero"], grid[step // INTERVAL])
        torch.testing.assert_close(
            batch["next", "observation", "extero"], grid[(step + 1) // INTERVAL]
        )


class ArchiveTest(unittest.TestCase):
    """`save` writes exactly what `from_rollout` reads."""

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.worlds, self.steps = 2, 24
        self.frames = torch.arange(
            self.worlds * 16 * 60, dtype=torch.float32
        ).reshape(self.worlds, 16, *GRID)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "prior.pt"

    def row(self, step: torch.Tensor, done: torch.Tensor) -> TensorDict:
        row = transition(step, done, self.frames[:, :16])
        row["observation", "extero"] = self.frames[torch.arange(self.worlds), step // INTERVAL]
        row["next", "observation", "extero"] = self.frames[
            torch.arange(self.worlds), (step + 1) // INTERVAL
        ]
        return row

    def fill(self, *, compact: bool, ends: tuple[int, ...] = ()) -> ReplayBuffer:
        fields = [CompactField("extero", INTERVAL)] if compact else []
        replay = ReplayBuffer(self.steps, self.worlds, "cpu", compact=fields)
        step = torch.zeros(self.worlds, dtype=torch.int64)
        for index in range(self.steps):
            done = torch.full((self.worlds,), index in ends, dtype=torch.bool)
            row = self.row(step, done)
            if replay.storage is None:
                replay.build(row)
            replay.add(row)
            step = torch.where(done, torch.zeros_like(step), step + 1)
        return replay

    def test_a_dense_buffer_round_trips_exactly(self) -> None:
        saved = self.fill(compact=False)
        saved.save(self.path)
        loaded = ReplayBuffer.from_rollout(self.path)
        self.assertEqual(loaded.num_envs, self.worlds)
        self.assertEqual((loaded.capacity, loaded.filled, loaded.ptr), (self.steps, self.steps, 0))
        self.assertEqual(
            set(loaded.storage.keys(True, True)), set(saved.storage.keys(True, True))
        )
        for key in saved.storage.keys(True, True):
            torch.testing.assert_close(loaded.storage[key], saved.storage[key])

    def resolved(self, replay: ReplayBuffer) -> TensorDict:
        """Every stored row with its grids filled in."""
        rows = torch.arange(replay.filled)
        worlds = torch.arange(replay.num_envs)
        picked = rows[:, None].expand(-1, replay.num_envs)
        index = worlds.expand(replay.filled, -1)
        batch = replay.storage[picked, index]
        live = replay._resolve(batch, picked, index)
        self.assertTrue(live.all(), "nothing evicted")
        return batch

    def test_a_compact_buffer_round_trips_through_its_table(self) -> None:
        """A compact archive reloads compact, with identical grids."""
        saved = self.fill(compact=True)
        saved.save(self.path)
        loaded = ReplayBuffer.from_rollout(self.path)
        self.assertEqual([field.group for field in loaded.compact], ["extero"])
        self.assertEqual(loaded.compact[0].interval, INTERVAL)
        torch.testing.assert_close(loaded.frames["extero"], saved.frames["extero"])
        torch.testing.assert_close(loaded.frame_slot_ids["extero"], saved.frame_slot_ids["extero"])
        torch.testing.assert_close(loaded.frame_ids["extero"], saved.frame_ids["extero"])
        before, after = self.resolved(saved), self.resolved(loaded)
        for key in (("observation", "extero"), ("next", "observation", "extero")):
            torch.testing.assert_close(after[key], before[key])

    def test_a_compact_archive_never_stores_a_grid_per_step(self) -> None:
        """The file holds one row per refresh, like the buffer."""
        self.fill(compact=True).save(self.path)
        payload = torch.load(self.path, map_location="cpu", weights_only=True)
        self.assertNotIn("extero", payload["transitions"]["observation"])
        self.assertNotIn("extero", payload["transitions"]["next"]["observation"])
        frames = payload["compact"]["extero"]["frames"]
        self.assertEqual(frames.shape[0], self.worlds)
        self.assertLess(frames.shape[1], self.steps)
        self.assertEqual(payload["compact"]["extero"]["ids"].shape, (self.worlds, self.steps, 2))

    def test_a_compact_archive_is_far_smaller_than_a_dense_one(self) -> None:
        dense = Path(self.directory.name) / "dense.pt"
        self.fill(compact=False).save(dense)
        self.fill(compact=True).save(self.path)
        self.assertLess(self.path.stat().st_size * 2, dense.stat().st_size)

    def test_a_loaded_compact_prior_samples_and_subsamples(self) -> None:
        """A restored table serves the operations a prior is used for."""
        self.fill(compact=True, ends=(9,)).save(self.path)
        loaded = ReplayBuffer.from_rollout(self.path)
        loaded.compute_return(0.9, lambda rewards: rewards["task"].sum(-1, keepdim=True))
        batch = loaded.sample_windows(32, 3).batch
        self.assertEqual(batch["observation", "extero"].shape, (32, 3, *GRID))
        self.assertEqual(loaded.evicted, 0)
        loaded.subsample_envs(0.5, seed=0)
        self.assertEqual(loaded.frames["extero"].shape[0], 1)
        self.assertTrue(loaded.sample_windows(8, 2).batch["valid"].any())

    def test_a_wrapped_ring_saves_oldest_first(self) -> None:
        """Saving after the ring wraps keeps chronological order."""
        replay = ReplayBuffer(8, self.worlds, "cpu", compact=[CompactField("extero", INTERVAL)])
        step = torch.zeros(self.worlds, dtype=torch.int64)
        for _ in range(20):
            row = self.row(step, torch.zeros(self.worlds, dtype=torch.bool))
            if replay.storage is None:
                replay.build(row)
            replay.add(row)
            step = step + 1
        self.assertNotEqual(replay.ptr, 0)
        replay.save(self.path)
        loaded = ReplayBuffer.from_rollout(self.path)
        # The last 8 of 20 steps, oldest first.
        self.assertEqual(
            loaded.storage["mdp_state", "episode_step"][:, 0, 0].tolist(), list(range(12, 20))
        )

    def test_a_partly_filled_buffer_saves_only_real_rows(self) -> None:
        replay = ReplayBuffer(self.steps, self.worlds, "cpu")
        step = torch.zeros(self.worlds, dtype=torch.int64)
        for _ in range(5):
            row = self.row(step, torch.zeros(self.worlds, dtype=torch.bool))
            if replay.storage is None:
                replay.build(row)
            replay.add(row)
            step = step + 1
        metadata = replay.save(self.path)
        self.assertEqual(metadata["steps"], 5)
        self.assertEqual(ReplayBuffer.from_rollout(self.path).filled, 5)

    def test_endings_survive_the_round_trip(self) -> None:
        saved = self.fill(compact=True, ends=(6, 15))
        metadata = saved.save(self.path)
        self.assertEqual(metadata["episodes_ended"], 2 * self.worlds)
        loaded = ReplayBuffer.from_rollout(self.path)
        torch.testing.assert_close(
            loaded.storage["next", "done"], saved.storage["next", "done"]
        )

    def test_the_sidecar_describes_the_archive(self) -> None:
        metadata = self.fill(compact=True).save(self.path)
        sidecar = json.loads(self.path.with_suffix(".json").read_text())
        self.assertEqual(sidecar, metadata)
        self.assertEqual(sidecar["version"], ARCHIVE_VERSION)
        self.assertEqual(sidecar["archive"], "prior.pt")
        self.assertEqual((sidecar["worlds"], sidecar["steps"]), (self.worlds, self.steps))
        self.assertEqual(sidecar["reward_groups"], ["task"])
        self.assertEqual(
            sidecar["fields"]["observation/proprio"], {"shape": [2], "dtype": "float32"}
        )
        self.assertEqual(sidecar["compact"]["extero"]["interval"], INTERVAL)
        self.assertEqual(sidecar["compact"]["extero"]["grid"], list(GRID))
        self.assertLess(sidecar["compact"]["extero"]["rows_per_world"], self.steps)
        self.assertNotIn("observation/extero", sidecar["fields"])
        self.assertNotIn(self.directory.name, json.dumps(sidecar))

    def test_saving_an_unloadable_buffer_raises_before_writing(self) -> None:
        """A buffer without the archive's required fields never reaches disk."""
        replay = ReplayBuffer(2, 1, "cpu")
        row = TensorDict({"observation": TensorDict({"a": torch.zeros(1, 2)}, [1])}, [1])
        replay.build(row)
        replay.add(row)
        with self.assertRaisesRegex(ValueError, "missing required fields"):
            replay.save(self.path)
        self.assertFalse(self.path.exists())

    def test_an_empty_buffer_refuses_to_save(self) -> None:
        with self.assertRaisesRegex(ValueError, "Build and fill"):
            ReplayBuffer(4, 1, "cpu").save(self.path)

    def test_rollout_row_builds_the_archive_schema(self) -> None:
        carry = TensorDict({
            "observation": TensorDict({"policy": torch.zeros(2, 3)}, [2]),
            "mdp_state": TensorDict(
                {"episode_step": torch.zeros(2, 1, dtype=torch.long),
                 "other": torch.zeros(2, 1)}, [2]
            ),
        }, [2])
        decision = TensorDict({"action": torch.zeros(2, 4), "value": torch.zeros(2, 1)}, [2])
        successor = TensorDict({
            "observation": TensorDict({"policy": torch.zeros(2, 3)}, [2]),
            "reward": TensorDict({"task": torch.zeros(2, 1)}, [2]),
            "metrics": TensorDict({"speed": torch.zeros(2, 1)}, [2]),
            "terminated": torch.zeros(2, 1, dtype=torch.bool),
            "truncated": torch.zeros(2, 1, dtype=torch.bool),
            "done": torch.zeros(2, 1, dtype=torch.bool),
        }, [2])
        row = rollout_row(carry, decision, successor)
        self.assertEqual(sorted(row["mdp_state"].keys()), ["episode_step"])
        self.assertNotIn("value", row.keys())
        self.assertNotIn("metrics", row["next"].keys())
        self.assertEqual(row["action"].shape, (2, 4))


class _Term:
    def __init__(self, sensor: str | None = None, spatial: bool = True) -> None:
        if sensor is not None:
            self.sensor = sensor
        self.spatial = spatial


class _Group:
    def __init__(self, *terms: _Term) -> None:
        self.terms = tuple((f"t{index}", term) for index, term in enumerate(terms))


class _Env:
    """The parts of an environment `compact_observations` reads."""

    def __init__(self, groups: dict, intervals: dict) -> None:
        self.mdp = type("M", (), {"observations": groups})()
        sensors = {
            name: type("S", (), {"config": type("C", (), {"update_every": every})()})()
            for name, every in intervals.items()
        }
        self.scene = type("S", (), {"sensors": sensors})()


class CompactObservationsTest(unittest.TestCase):
    def test_a_slow_camera_group_is_compact_at_its_sensor_rate(self) -> None:
        env = _Env({"extero": _Group(_Term("head"))}, {"head": 5})
        self.assertEqual(compact_observations(env), (CompactField("extero", 5, 2),))

    def test_vector_groups_and_control_rate_cameras_stay_dense(self) -> None:
        env = _Env(
            {
                "proprio": _Group(_Term(spatial=False)),
                "extero": _Group(_Term("head")),
                "empty": _Group(),
            },
            {"head": 1},
        )
        self.assertEqual(compact_observations(env), ())

    def test_a_mixed_rate_group_refreshes_with_its_fastest_sensor(self) -> None:
        env = _Env(
            {"extero": _Group(_Term("head"), _Term("wrist"))}, {"head": 5, "wrist": 2}
        )
        self.assertEqual(compact_observations(env), (CompactField("extero", 2, 2),))

    def test_a_spatial_term_without_a_sensor_raises(self) -> None:
        env = _Env({"extero": _Group(_Term())}, {})
        with self.assertRaisesRegex(ValueError, "without a sensor"):
            compact_observations(env)


class DescribeTest(unittest.TestCase):
    def test_describe_reports_the_saving(self) -> None:
        replay = ReplayBuffer(100, 4, "cpu", compact=[CompactField("extero", 10)])
        self.assertIn("not built", replay.describe())
        row = transition(
            torch.zeros(4, dtype=torch.int64), torch.zeros(4, dtype=torch.bool),
            torch.zeros(4, 32, *GRID),
        )
        replay.build(row)
        text = replay.describe()
        self.assertIn("extero: 13 rows/world every 10 steps", text)
        self.assertIn("vs", text)


if __name__ == "__main__":
    unittest.main()
