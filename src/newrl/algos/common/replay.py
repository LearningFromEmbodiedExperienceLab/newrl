"""Compact real transitions in a time/world ring; ending successors stay valid.

Spatial observation groups may be stored out of the ring in a frame table.
See :class:`CompactField`.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, NamedTuple, TYPE_CHECKING

import torch
from tensordict import TensorDict

from newrl.core.hindsight import Hindsight
from newrl.core.mdp.groups import is_spatial
from newrl.utils.nan_guard import check_finite

if TYPE_CHECKING:
    from newrl.datasets import LAFAN1Dataset
    from newrl.core.env import StatefulEnvironment


ARCHIVE_VERSION = 3


def rollout_row(
    carry: TensorDict, decision: TensorDict, successor: TensorDict, *, mdp_state: TensorDict | None = None,
) -> TensorDict:
    """One real transition in the rollout archive's schema.

    ``carry`` is the decision-time output, ``decision`` what the policy
    produced from it, and ``successor`` the ``next`` entry the step returned.
    Collection scripts share this so an archive's schema is defined once,
    beside the code that validates and loads it. Supply decision-time memory
    unless it is already stored in the reset checkpoints.
    """
    return TensorDict({
        "observation": carry["observation"],
        "mdp_state": carry["mdp_state"].select("episode_step") if mdp_state is None else mdp_state,
        "action": decision["action"],
        "next": successor.select(
            "observation", "reward", "terminated", "truncated", "done", "physical_state", strict=False,
        ),
    }, batch_size=carry.batch_size)


def _validated_archive(data: dict, label: str) -> TensorDict:
    """The ``[world, time]`` contract `save` writes and `from_rollout` reads."""
    missing = [
        "/".join(key) if isinstance(key, tuple) else key
        for key in ("action", ("mdp_state", "episode_step"), ("next", "terminated"), ("next", "done"))
        if (data.get(key[0], {}).get(key[1]) if isinstance(key, tuple) else data.get(key)) is None
    ]
    if missing:
        raise ValueError(f"Rollout archive is missing required fields {missing}")
    action = data["action"]
    if action.ndim != 3:
        raise ValueError("Rollout actions must have shape [world, time, action_dim]")
    worlds, steps = action.shape[:2]
    if not worlds or not steps:
        raise ValueError("Rollout archive must contain worlds and transitions")
    prior = TensorDict(data, batch_size=[worlds, steps])
    for key in (("next", "terminated"), ("next", "done"), ("mdp_state", "episode_step")):
        if prior[key].shape != (worlds, steps, 1):
            raise ValueError(f"Rollout field {key} must have shape [world, time, 1]")
    done, terminated = prior["next", "done"], prior["next", "terminated"]
    if done.dtype != torch.bool or terminated.dtype != torch.bool:
        raise ValueError("Rollout ending flags must be boolean")
    if (terminated & ~done).any():
        raise ValueError("Terminated transitions must also be marked done")
    check_finite(prior, label)
    return prior


@dataclass(frozen=True)
class CompactField:
    """An observation group stored once per refresh instead of once per step.

    A sensor slower than the control loop republishes the same grid for
    ``interval`` steps, and one step's successor observation is the next
    step's decision-time observation, so a dense ring holds every image about
    ``2 * interval`` times. A compact field keeps one copy per refresh in a
    per-world frame table and leaves monotonic frame ids in the ring.

    An id is ``epoch + episode_step // interval``, where ``epoch`` counts the
    frames a world issued in earlier episodes. A world captures on reset and
    every ``interval`` steps after it, so this dates each frame exactly, and
    a successor and the decision that follows it resolve to one table row.

    ``margin`` is spare frames per world. Partial resets re-phase capture, so
    a window of ``capacity`` steps can reference more than
    ``capacity / interval`` frames and the table is a ring like the storage
    it serves. Eviction cannot be ruled out, so a resolved row is checked
    against the id its slot holds and a stale row is marked invalid rather
    than silently resolving to another frame.
    """

    group: str
    interval: int
    margin: int = 2

    def __post_init__(self) -> None:
        if self.interval < 1 or self.margin < 0:
            raise ValueError("A compact field needs interval >= 1 and margin >= 0")

    @property
    def keys(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The decision-time and successor keys this field replaces."""
        return ("observation", self.group), ("next", "observation", self.group)

    def frames_per_world(self, capacity: int) -> int:
        """Table rows per world: every frame `capacity` steps can reference."""
        return -(-capacity // self.interval) + 1 + self.margin


def compact_observations(
    env: "StatefulEnvironment", *, margin: int = 2
) -> tuple[CompactField, ...]:
    """Compact fields for an environment's slow spatial observation groups.

    The refresh interval is the sensor's own, read from the bound scene, so
    the buffer is told the rate instead of inferring it from the data. A
    group concatenating sensors of different rates refreshes whenever its
    fastest sensor does, so put cameras of different rates in different
    groups to keep the saving.
    """
    fields = []
    for name, group in env.mdp.observations.items():
        terms = [term for _, term in group.terms]
        if not terms or not all(is_spatial(term) for term in terms):
            continue
        sensors = [getattr(term, "sensor", None) for term in terms]
        if any(sensor is None for sensor in sensors):
            raise ValueError(f"Spatial observation group {name!r} has a term without a sensor")
        interval = min(
            getattr(env.scene.sensors[sensor].config, "update_every", 1) for sensor in sensors
        )
        if interval > 1:
            fields.append(CompactField(name, interval, margin))
    return tuple(fields)


class ReplayWindows(NamedTuple):
    """Sampled transitions with live ring coordinates for context lookup."""

    batch: Annotated[TensorDict, "[B, T]"]
    rows: Annotated[torch.Tensor, "int64[B]"]
    worlds: Annotated[torch.Tensor, "int64[B]"]


class ReplaySymmetry:
    """Reflect raw replay windows once per draw, before splitting optimizer batches."""

    def __init__(self, env: "StatefulEnvironment", groups: Sequence[str]) -> None:
        self.observations = {
            name: env.observation_symmetry_transform((name,)).to(env.device)
            for name in dict.fromkeys(groups)
        }
        self.action = env.scene.action_symmetry_transform().to(env.device)

    def pair(self, batch: TensorDict) -> TensorDict:
        # Keep pairs adjacent so each chunk and each online/prior prefix stays balanced.
        mirrored = batch.clone(False)
        for name, transform in self.observations.items():
            mirrored["observation", name] = transform(batch["observation", name])
            mirrored["next", "observation", name] = transform(batch["next", "observation", name])
        mirrored["action"] = self.action(batch["action"])
        return torch.stack((batch, mirrored), dim=1).flatten(0, 1)


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        num_envs: int,
        device: torch.device | str,
        compact: Sequence[CompactField] = (),
        symmetry: ReplaySymmetry | None = None,
    ) -> None:
        if min(capacity, num_envs) < 1:
            raise ValueError('Replay capacity and world count must be positive')
        self.capacity, self.num_envs, self.device = capacity, num_envs, device
        self.symmetry = symmetry
        self.compact = tuple(compact)
        if len({field.group for field in self.compact}) != len(self.compact):
            raise ValueError("Compact fields must name distinct observation groups")
        self.storage = None
        # Allocated by build(): frames[group] is [worlds, rows, *grid], the id
        # each row holds, and the ids the ring points at as [capacity, worlds, 2].
        self.frames: dict[str, torch.Tensor] = {}
        self.frame_slot_ids: dict[str, torch.Tensor] = {}
        self.frame_ids: dict[str, torch.Tensor] = {}
        self._epoch: dict[str, torch.Tensor] = {}
        # Counted on device: reading it every sample would synchronize.
        self._evicted = torch.zeros((), dtype=torch.int64, device=device)
        self.ptr = self.filled = 0
        self.checkpoint_rows: list[tuple[TensorDict, TensorDict]] = []
        self._checkpoint_table: tuple[TensorDict, TensorDict] | None = None

    def build(self, transition: TensorDict) -> None:
        """Allocate storage for one real transition's schema.

        Explicit, and separate from :meth:`add`, so a compact field naming a
        group this transition does not carry raises here instead of silently
        storing that group densely for the whole run.
        """
        if self.storage is not None:
            raise ValueError("Replay storage is already built")
        if transition.batch_size != torch.Size([self.num_envs]):
            raise ValueError('Replay expects one real transition per world')
        template = transition.detach().to(self.device)
        present = set(template.keys(True, True))
        if self.compact and ("mdp_state", "episode_step") not in present:
            raise ValueError("Compact storage needs mdp_state.episode_step to date each frame")
        if self.compact and ("next", "done") not in present:
            raise ValueError("Compact storage needs next.done to close a world's frame epoch")
        for field in self.compact:
            missing = [key for key in field.keys if key not in present]
            if missing:
                raise ValueError(
                    f"Compact field {field.group!r} is not in the transition: missing {missing}"
                )
        dense = template.exclude(*(key for field in self.compact for key in field.keys))
        self.storage = dense.unsqueeze(0).expand(self.capacity, self.num_envs).apply(torch.empty_like)
        for field in self.compact:
            grid = template[field.keys[0]]
            rows = field.frames_per_world(self.capacity)
            # Archives include unused slots, so these must also be finite.
            self.frames[field.group] = grid.new_zeros((self.num_envs, rows, *grid.shape[1:]))
            self.frame_slot_ids[field.group] = torch.full(
                (self.num_envs, rows), -1, dtype=torch.int64, device=self.device
            )
            self.frame_ids[field.group] = torch.zeros(
                (self.capacity, self.num_envs, 2), dtype=torch.int64, device=self.device
            )
            self._epoch[field.group] = torch.zeros(
                self.num_envs, dtype=torch.int64, device=self.device
            )

    @property
    def evicted(self) -> int:
        """Sampled rows dropped because their frame had been overwritten.

        Nonzero means a compact field's ``margin`` is too small for the
        resets this run produces, which costs samples rather than correctness.
        """
        return int(self._evicted)

    def describe(self) -> str:
        """Per-field storage, so a run reports what compaction bought."""
        if self.storage is None:
            return f"replay {self.capacity} steps x {self.num_envs} worlds, not built"
        lines = [f"replay {self.capacity} steps x {self.num_envs} worlds"]
        for field in self.compact:
            frames = self.frames[field.group]
            dense = self.capacity * self.num_envs * 2 * frames[0, 0].numel() * frames.element_size()
            lines.append(
                f"  {field.group}: {frames.shape[1]} rows/world every {field.interval} steps, "
                f"{frames.numel() * frames.element_size() / 2 ** 20:.0f} MiB "
                f"vs {dense / 2 ** 20:.0f} MiB dense"
            )
        return "\n".join(lines)

    @classmethod
    def from_rollout(cls, path: str | Path) -> "ReplayBuffer":
        """Load chronological [world, time] transitions from a rollout archive on CPU.

        The archive carries its own layout: a compact field's frame table is
        stored as a table, so loading never materializes the grids and the
        buffer comes back exactly as it was saved. There is no option here
        because the refresh interval belongs to the sensor that produced the
        data, which the archive records; a caller's guess could only
        contradict it.
        """
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("version") not in (2, ARCHIVE_VERSION):
            raise ValueError("Unsupported replay archive version")
        prior = _validated_archive(payload["transitions"], f"prior replay archive {path}")
        worlds, steps = prior.batch_size
        stored = payload.get("compact") or {}
        replay = cls(steps, worlds, "cpu", compact=[
            CompactField(group, int(entry["interval"]), int(entry["margin"]))
            for group, entry in sorted(stored.items())
        ])
        replay.storage = prior.transpose(0, 1).contiguous()
        replay.filled = steps
        checkpoints = payload.get("checkpoints")
        if checkpoints is not None:
            sims, mdps = checkpoints.get("sim"), checkpoints.get("mdp")
            if not isinstance(sims, list) or not isinstance(mdps, list) or len(sims) != steps or len(mdps) != steps:
                raise ValueError("Checkpoint archive must contain one row per transition step")
            replay.checkpoint_rows = list(zip(sims, mdps, strict=True))
        for group, entry in stored.items():
            frames, ids = entry["frames"], entry["ids"]
            if frames.shape[0] != worlds or ids.shape != (worlds, steps, 2):
                raise ValueError(f"Compact field {group!r} does not match the archive's shape")
            check_finite(
                TensorDict({"frames": frames}, batch_size=frames.shape[:1]),
                f"compact field {group!r} of {path}",
            )
            replay.frames[group] = frames
            replay.frame_slot_ids[group] = entry["slot_ids"]
            replay.frame_ids[group] = ids.transpose(0, 1).contiguous()
            replay._epoch[group] = entry["epoch"]
        return replay

    @torch.no_grad()
    def add_checkpoint(self, sim_state: TensorDict, mdp_state: TensorDict) -> None:
        """Record the exact decision state corresponding to the next row."""
        if sim_state.batch_size != torch.Size([self.num_envs]) or mdp_state.batch_size != torch.Size([self.num_envs]):
            raise ValueError("Checkpoint batch must match replay worlds")
        if len(self.checkpoint_rows) >= self.capacity:
            self.checkpoint_rows.pop(0)
        self._checkpoint_table = None
        self.checkpoint_rows.append((sim_state.detach().to("cpu"), mdp_state.detach().to("cpu")))

    def sample_checkpoints(self, count: int, device: torch.device | str) -> tuple[TensorDict, TensorDict]:
        """Sample independent world/time checkpoints for prior-state resets."""
        if len(self.checkpoint_rows) != self.filled:
            raise ValueError("This replay does not contain complete checkpoints")
        if count < 1:
            raise ValueError("Checkpoint sample count must be positive")
        # Materialize only when prior resets are requested. Index both state
        # tables with the same draw to keep each simulation and MDP pair intact.
        if self._checkpoint_table is None:
            sim, mdp = zip(*self.checkpoint_rows, strict=True)
            self._checkpoint_table = (torch.stack(sim).flatten(0, 1), torch.stack(mdp).flatten(0, 1))
        # Keep the table on the device that consumes it: gathering rows on the
        # host would copy every field across separately.
        sims, mdps = self._checkpoint_table = tuple(table.to(device) for table in self._checkpoint_table)
        rows = torch.randint(len(sims), (count,)).to(device)
        return sims[rows], mdps[rows]

    def save(self, path: str | Path) -> dict:
        """Write the stored transitions as a rollout archive.

        The archive is exactly what :meth:`from_rollout` reads: an
        ``ARCHIVE_VERSION``, a ``[world, time]`` TensorDict of real
        transitions oldest first whatever the ring's own order, and one
        section per compact field holding its frame table verbatim. Nothing
        is resolved, so saving a visual buffer costs neither the time nor the
        memory of a dense copy and the file is as small as the buffer.

        A sidecar JSON beside the archive describes what is stored, for a
        reader who has the file but not the run. Returns that description.
        """
        if self.storage is None or not self.filled:
            raise ValueError("Build and fill replay storage before saving it")
        path = Path(path)
        rows = (
            torch.arange(self.filled, device=self.device) + self.ptr - self.filled
        ) % self.capacity
        archive = self.storage[rows].transpose(0, 1).contiguous().to("cpu")
        prior = _validated_archive(archive.to_dict(), f"replay archive {path.name}")
        compact = {}
        for field in self.compact:
            frames = self.frames[field.group]
            check_finite(
                TensorDict({"frames": frames}, batch_size=frames.shape[:1]),
                f"compact field {field.group!r} of {path.name}",
            )
            compact[field.group] = {
                "interval": field.interval,
                "margin": field.margin,
                "frames": frames.to("cpu"),
                "slot_ids": self.frame_slot_ids[field.group].to("cpu"),
                # Dated per step, so they reorder with the transitions.
                "ids": self.frame_ids[field.group][rows].transpose(0, 1).contiguous().to("cpu"),
                "epoch": self._epoch[field.group].to("cpu"),
            }
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": ARCHIVE_VERSION, "transitions": prior.to_dict(), "compact": compact}
        if self.checkpoint_rows:
            if len(self.checkpoint_rows) != self.filled:
                raise ValueError("Checkpoint count must match filled replay transitions")
            payload["checkpoints"] = {
                "sim": [sim.to("cpu") for sim, _ in self.checkpoint_rows],
                "mdp": [mdp.to("cpu") for _, mdp in self.checkpoint_rows],
            }
        torch.save(payload, path)
        metadata = self._metadata(path, prior, compact)
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        return metadata

    def _metadata(self, path: Path, prior: TensorDict, compact: dict) -> dict:
        """What a human needs to read the archive beside it."""
        worlds, steps = prior.batch_size
        fields = {}
        for key, value in sorted(prior.items(True, True), key=lambda item: str(item[0])):
            name = "/".join(key) if isinstance(key, tuple) else key
            fields[name] = {
                "shape": list(value.shape[2:]),
                "dtype": str(value.dtype).removeprefix("torch."),
            }
        rewards = prior.get(("next", "reward"), None)
        return {
            "version": ARCHIVE_VERSION,
            "archive": path.name,
            "written": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "layout": "[world, time] TensorDict of real transitions, oldest first",
            "loader": "newrl.algos.common.replay.ReplayBuffer.from_rollout",
            "worlds": int(worlds),
            "steps": int(steps),
            "action_dim": int(prior["action"].shape[-1]),
            "episodes_ended": int(prior["next", "done"].sum()),
            "reward_groups": sorted(rewards.keys()) if rewards is not None else [],
            "checkpoints": bool(self.checkpoint_rows),
            "fields": fields,
            "compact": {
                group: {
                    "interval": entry["interval"],
                    "margin": entry["margin"],
                    "rows_per_world": int(entry["frames"].shape[1]),
                    "grid": list(entry["frames"].shape[2:]),
                    "dtype": str(entry["frames"].dtype).removeprefix("torch."),
                    "note": (
                        "one row per refresh; observation/<group> and "
                        "next/observation/<group> index it through compact.ids"
                    ),
                }
                for group, entry in compact.items()
            },
        }

    def subsample_envs(self, fraction: float, seed: int = 0) -> None:
        """Keep a reproducible subset of complete world sequences."""
        if not 0 < fraction <= 1 or self.storage is None:
            raise ValueError("A populated replay and a fraction in (0, 1] are required")
        count = max(1, int(self.num_envs * fraction))
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(self.num_envs, generator=generator)[:count].to(self.device)
        self.storage = self.storage[:, indices].contiguous()
        for group in self.frames:
            # Frame slots belong to a world, so they move with it.
            self.frames[group] = self.frames[group][indices].contiguous()
            self.frame_slot_ids[group] = self.frame_slot_ids[group][indices].contiguous()
            self.frame_ids[group] = self.frame_ids[group][:, indices].contiguous()
            self._epoch[group] = self._epoch[group][indices].contiguous()
        if self.checkpoint_rows:
            self._checkpoint_table = None
            selected = indices.cpu().tolist()
            self.checkpoint_rows = [
                (sim[selected], mdp[selected]) for sim, mdp in self.checkpoint_rows
            ]
        self.num_envs = count

    def compute_return(self, gamma: float, collate_reward: Callable[[TensorDict], torch.Tensor]) -> None:
        """Compute returns to recorded episode endings and mark incomplete tails."""
        if self.storage is None or self.filled != self.capacity or self.ptr != 0:
            raise ValueError("Return computation requires chronological full replay storage")
        reward = collate_reward(self.storage["next", "reward"])
        done = self.storage["next", "done"]
        episode_step = self.storage["mdp_state", "episode_step"]
        returns, complete = torch.empty_like(reward), torch.empty_like(done)
        # Index the true last successor without duplicating large observations.
        endpoints = torch.empty_like(episode_step, dtype=torch.long)
        world = torch.arange(self.num_envs, device=done.device).unsqueeze(-1)
        running = torch.zeros_like(reward[0])
        reaches_end = torch.zeros_like(done[0])
        for step in reversed(range(self.filled)):
            endpoints[step] = step * self.num_envs + world
            if step + 1 < self.filled:
                contiguous = episode_step[step + 1] == episode_step[step] + 1
                endpoints[step] = torch.where(contiguous & ~done[step], endpoints[step+1], endpoints[step])
                running = torch.where(contiguous, running, 0)
                reaches_end = reaches_end & contiguous
            running = reward[step] + gamma * running * ~done[step]
            reaches_end = done[step] | (reaches_end & ~done[step])
            returns[step], complete[step] = running, reaches_end
        self.storage["return_to_go"] = returns
        self.storage["return_complete"] = complete
        self.storage["return_end"] = endpoints

    def to(self, device: torch.device | str) -> "ReplayBuffer":
        self.device = device
        if self.storage is not None:
            self.storage = self.storage.to(device)
        for table in (self.frames, self.frame_slot_ids, self.frame_ids, self._epoch):
            for group, value in table.items():
                table[group] = value.to(device)
        self._evicted = self._evicted.to(device)
        return self

    @torch.no_grad()
    def add(self, transition: TensorDict) -> None:
        if self.storage is None:
            raise ValueError('Build replay storage before adding transitions')
        if transition.batch_size != torch.Size([self.num_envs]):
            raise ValueError('Replay expects one real transition per world')
        row = transition.detach()
        if self.compact:
            self._add_frames(row)
            row = row.exclude(*(key for field in self.compact for key in field.keys))
        self.storage[self.ptr].copy_(row)
        self.ptr = (self.ptr + 1) % self.capacity
        self.filled = min(self.capacity, self.filled + 1)

    def _add_frames(self, row: TensorDict) -> None:
        """Date this row's grids and write them to the slots their ids own."""
        # A buffer on the host is fed transitions from the device, so the
        # dating arithmetic and the grids both come across first.
        step = row['mdp_state', 'episode_step'].reshape(self.num_envs).to(self.device, torch.int64)
        done = row['next', 'done'].reshape(self.num_envs).to(self.device)
        worlds = torch.arange(self.num_envs, device=self.device)
        for field in self.compact:
            epoch = self._epoch[field.group]
            ids = torch.stack(
                (epoch + step // field.interval, epoch + (step + 1) // field.interval), -1
            )
            self.frame_ids[field.group][self.ptr] = ids
            # A held grid is the frame in force, so writing it to that frame's
            # slot every step is idempotent and needs no host synchronization.
            slots = ids % self.frames[field.group].shape[1]
            for column, key in enumerate(field.keys):
                self.frames[field.group][worlds, slots[:, column]] = row[key].to(self.device)
                self.frame_slot_ids[field.group][worlds, slots[:, column]] = ids[:, column]
            self._epoch[field.group] = torch.where(done, ids[:, 1] + 1, epoch)

    def _resolve(
        self, batch: TensorDict, rows: torch.Tensor, worlds: torch.Tensor
    ) -> torch.Tensor:
        """Insert the grids the gathered rows point at; flag evicted frames.

        ``rows`` and ``worlds`` index the ring and broadcast to the batch's
        own shape. Returns a mask that is false where a frame has since been
        overwritten, which means the table is too small for the window.
        """
        live = torch.ones(rows.shape, dtype=torch.bool, device=self.device)
        for field in self.compact:
            frames = self.frames[field.group]
            ids = self.frame_ids[field.group][rows, worlds]
            slots = ids % frames.shape[1]
            index = worlds.unsqueeze(-1).expand_as(slots)
            live &= (self.frame_slot_ids[field.group][index, slots] == ids).all(-1)
            grids = frames[index, slots]
            for column, key in enumerate(field.keys):
                batch[key] = grids.select(-(frames.ndim - 1), column)
        return live

    def _live(self, rows: torch.Tensor, worlds: torch.Tensor) -> torch.Tensor:
        """Which gathered rows still point at frames the table holds."""
        live = torch.ones(rows.shape, dtype=torch.bool, device=self.device)
        for field in self.compact:
            ids = self.frame_ids[field.group][rows, worlds]
            slots = ids % self.frames[field.group].shape[1]
            index = worlds.unsqueeze(-1).expand_as(slots)
            live &= (self.frame_slot_ids[field.group][index, slots] == ids).all(-1)
        return live

    def episode_end(self, rows: torch.Tensor, worlds: torch.Tensor, horizon: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Locate a fixed-horizon terminal transition without crossing resets or the write head."""
        steps = self.storage['mdp_state', 'episode_step'].squeeze(-1)
        done = self.storage['next', 'done'].squeeze(-1)
        first = steps[rows, worlds]
        distance = horizon - 1 - first
        available = (self.ptr - 1 - rows) % self.capacity
        complete = (first >= 0) & (distance >= 0) & (distance <= available)
        offsets = torch.arange(horizon, device=self.device)
        future = (rows[:, None] + offsets) % self.capacity
        continuous = (steps[future, worlds[:, None]] == first[:, None] + offsets)
        continuous &= done[future, worlds[:, None]] == (offsets == distance[:, None])
        complete &= (continuous | (offsets > distance[:, None])).all(1)
        return (rows + distance) % self.capacity, complete[:, None]

    def future(self, rows: torch.Tensor, worlds: torch.Tensor, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return indices [B, length] and completeness [B, 1]. Only the last step may end an episode."""
        if not 1 <= length <= self.capacity:
            raise ValueError("Invalid replay context length")
        offset = torch.arange(length, device=self.device)
        available = (self.ptr - 1 - rows) % self.capacity
        indices = (rows[:, None] + offset.minimum(available[:, None])) % self.capacity
        steps = self.storage["mdp_state", "episode_step"][indices, worlds[:, None], 0]
        done = self.storage["next", "done"][indices[:, :-1], worlds[:, None], 0]
        complete = (available >= length - 1) & ~done.any(1)
        complete &= (steps == steps[:, :1] + offset).all(1)
        return indices, complete[:, None]

    def sample_windows(
        self, batch_size: int, window: int, *, allow_partial: bool = False,
    ) -> ReplayWindows:
        """Gather B windows of T transitions and their starting rows and worlds.

        The boolean valid mask [B, T, 1] includes the ending transition.
        allow_partial also permits starts within T - 1 rows of the write head.
        """
        if batch_size < 1 or window < 1 or not self.filled or (not allow_partial and window > self.filled):
            raise ValueError('Need positive batch/window sizes and enough replay rows')
        starts = self.filled if allow_partial else self.filled - window + 1
        start = torch.randint(starts, (batch_size,), device=self.device)
        world = torch.randint(self.num_envs, (batch_size,), device=self.device)
        offset = torch.arange(window, device=self.device)
        positions = start[:, None] + offset
        rows = (self.ptr - self.filled + positions.clamp_max(self.filled - 1)) % self.capacity
        worlds = world[:, None].expand_as(rows)
        batch = self.storage[rows, world[:, None]]
        done = batch['next', 'done']
        prefix = torch.cat((torch.ones_like(done[:, :1]), ~done[:, :-1]), 1).int().cumprod(1).bool()
        count = batch['mdp_state', 'episode_step']
        contiguous = count == count[:, :1] + offset[None, :, None]
        valid = prefix & contiguous.int().cumprod(1).bool() & (positions < self.filled).unsqueeze(-1)
        if self.compact:
            # An evicted frame is a sizing bug, not a data condition; it joins
            # the mask that already reports structurally unusable rows.
            live = self._resolve(batch, rows, worlds)
            self._evicted += (~live & valid.squeeze(-1)).sum()
            valid = valid & live.unsqueeze(-1)
        batch['valid'] = valid
        return ReplayWindows(batch, rows[:, 0], world)

    def sample_starts(
        self,
        batch_size: int,
        *,
        horizon: int = 0,
        motion: "LAFAN1Dataset | None"=None,
    ) -> TensorDict:
        if batch_size < 1 or not self.filled:
            raise ValueError('Need a positive batch size and nonempty replay')
        rows = (torch.arange(self.filled, device=self.device) + self.ptr - self.filled) % self.capacity
        valid = torch.ones(self.filled, self.num_envs, dtype=torch.bool, device=self.device)
        if self.compact:
            worlds = torch.arange(self.num_envs, device=self.device)
            valid &= self._live(rows[:, None].expand(-1, self.num_envs), worlds.expand(self.filled, -1))
        if motion is not None and horizon:
            ids = self.storage['mdp_state', 'motion_id'][rows].squeeze(-1)
            frame = self.storage['mdp_state', 'motion_t'][rows].squeeze(-1)
            valid &= frame + horizon < motion.clip_end[ids] - motion.clip_start[ids]
        candidates = valid.flatten().nonzero(as_tuple=True)[0]
        if not candidates.numel():
            raise ValueError('No replay starts have enough remaining reference frames for imagination')
        chosen = candidates[torch.randint(len(candidates), (batch_size,), device=self.device)]
        picked, world = rows[chosen // self.num_envs], chosen % self.num_envs
        batch = self.storage[picked, world].clone()
        if self.compact:
            self._resolve(batch, picked, world)
        return batch


def make_hindsight(env: "StatefulEnvironment", capacity: int, window: int) -> Hindsight:
    """Bind a task relabeler after checking replay capacity and successor fields."""
    if not hasattr(env.mdp, "make_hindsight"):
        raise ValueError("This task does not support hindsight replay")
    her = env.mdp.make_hindsight()
    if capacity < her.context_steps(window):
        raise ValueError("Hindsight replay requires enough buffer space for the requested context")
    if not set(her.fields) <= set(env.output_mdp_fields):
        raise ValueError("Missing hindsight fields in task.output_mdp_fields")
    return her


def _relabel(
    replay: ReplayBuffer, sample: ReplayWindows, her: Hindsight, ratio: float,
) -> dict[str, torch.Tensor]:
    """Relabel gathered online windows before mixing in unmodified demonstrations."""
    batch, rows, worlds = sample
    steps = her.context_steps(batch.size(1))
    if her.episode_end:
        indices, complete = replay.episode_end(rows, worlds, steps)
    else:
        indices, complete = replay.future(rows, worlds, steps)
        worlds = worlds[:, None]
    obs = replay.storage["next", "observation"].select(her.observation_key)[indices, worlds]
    memory = TensorDict({}, batch_size=obs.batch_size)
    if her.fields:
        memory = replay.storage["hindsight"][indices, worlds]
        del batch["hindsight"]
    attempt = torch.rand(complete.shape, device=complete.device) < ratio
    return her.relabel(batch, memory, obs, complete, attempt)


def replay_value_means(
    value: torch.Tensor, batch_size: int, prior_ratio: float, rows: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Average task Q over critics and valid positions, separately for each replay source.

    The sampler rounds the prior count before pairing reflected rows. Values
    have shape [B, critics] or [B, horizon, critics] with matching row weights.
    """
    prior_count = int(batch_size * prior_ratio) * (value.shape[0] // batch_size)
    split = value.shape[0] - prior_count
    metrics = {}
    for name, start, stop in (("critic/value_mean", 0, split),
                              ("critic/prior_value_mean", split, value.shape[0])):
        if start < stop:
            part = value[start:stop]
            if rows is None:
                metrics[name] = part.mean()
            else:
                weights = rows[start:stop]
                metrics[name] = (part * weights).sum() / weights.sum().clamp_min(1)
    return metrics


def sample_replay_batches(
    online: ReplayBuffer, prior: ReplayBuffer | None, batch_size: int,
    prior_ratio: float, window: int, count: int, *,
    hindsight: Hindsight | None = None, her_ratio: float = 0.,
    metrics: dict[str, torch.Tensor] | None = None,
) -> tuple[tuple[TensorDict, ...], int]:
    """Return batches and online prefix length, both counting any reflected rows."""
    if count < 1:
        raise ValueError("Replay batch count must be positive")
    prior_count = int(batch_size * prior_ratio) if prior is not None else 0
    online_count = batch_size - prior_count
    online_chunks = prior_chunks = None
    if online_count:
        sample = online.sample_windows(online_count * count, window)
        if hindsight is not None:
            stats = _relabel(online, sample, hindsight, her_ratio)
            if metrics is not None:
                metrics.update(stats)
        batch = sample.batch
        if online.symmetry is not None:
            batch = online.symmetry.pair(batch)
            online_count *= 2
        online_chunks = batch.chunk(count, dim=0)
    if prior_count:
        sample = prior.sample_windows(prior_count * count, window, allow_partial=True)
        batch = sample.batch if online.symmetry is None else online.symmetry.pair(sample.batch)
        prior_chunks = batch.chunk(count, dim=0)
    if online_chunks is None:
        return prior_chunks, 0
    if prior_chunks is None:
        return online_chunks, online_count
    returns = prior.storage["return_to_go"]
    zero_return = returns.new_zeros(online_count, window, returns.shape[-1])
    zero_complete = torch.zeros(online_count, window, 1, dtype=torch.bool, device=online.device)
    batches = []
    for online_chunk, prior_chunk in zip(online_chunks, prior_chunks, strict=True):
        online_chunk["return_to_go"] = zero_return
        online_chunk["return_complete"] = zero_complete
        if "return_end" in prior_chunk:
            online_chunk["return_end"] = torch.zeros_like(zero_complete, dtype=torch.long)
        batches.append(torch.cat((online_chunk, prior_chunk.select(*online_chunk.keys(True, True))), dim=0))
    return tuple(batches), online_count


def sample_replay_mix(
    online: ReplayBuffer, prior: ReplayBuffer | None, batch_size: int,
    prior_ratio: float, window: int,
) -> tuple[TensorDict, int]:
    """Sample a fixed-size batch with prior rows following online rows."""
    batches, online_count = sample_replay_batches(online, prior, batch_size, prior_ratio, window, 1)
    return batches[0], online_count
