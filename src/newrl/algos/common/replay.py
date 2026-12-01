"""Compact real transitions in a time/world ring; ending successors stay valid."""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from newrl.utils.nan_guard import check_finite

if TYPE_CHECKING:
    from newrl.datasets import LAFAN1Dataset


class ReplayBuffer:
    def __init__(self, capacity: int, num_envs: int, device: torch.device | str) -> None:
        if min(capacity, num_envs) < 1:
            raise ValueError('Replay capacity and world count must be positive')
        self.capacity, self.num_envs, self.device = capacity, num_envs, device
        self.storage = None
        self.ptr = self.filled = 0

    @classmethod
    def from_rollout(cls, path: str | Path) -> "ReplayBuffer":
        """Load chronological [world, time] transitions from a rollout archive on CPU."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("version") != 1:
            raise ValueError("Unsupported replay archive version")
        data = payload["transitions"]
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
        check_finite(prior, f"prior replay archive {path}")
        replay = cls(steps, worlds, "cpu")
        replay.storage = prior.transpose(0, 1).contiguous()
        replay.filled = steps
        return replay

    def subsample_envs(self, fraction: float, seed: int = 0) -> None:
        """Keep a reproducible subset of complete world sequences."""
        if not 0 < fraction <= 1 or self.storage is None:
            raise ValueError("A populated replay and a fraction in (0, 1] are required")
        count = max(1, int(self.num_envs * fraction))
        generator = torch.Generator().manual_seed(seed)
        indices = torch.randperm(self.num_envs, generator=generator)[:count].to(self.device)
        self.storage = self.storage[:, indices].contiguous()
        self.num_envs = count

    def compute_return(self, gamma: float, collate_reward: Callable[[TensorDict], torch.Tensor]) -> None:
        """Compute returns to recorded episode endings and mark incomplete tails."""
        if self.storage is None or self.filled != self.capacity or self.ptr != 0:
            raise ValueError("Return computation requires chronological full replay storage")
        reward = collate_reward(self.storage["next", "reward"])
        done = self.storage["next", "done"]
        episode_step = self.storage["mdp_state", "episode_step"]
        returns, complete = torch.empty_like(reward), torch.empty_like(done)
        running = torch.zeros_like(reward[0])
        reaches_end = torch.zeros_like(done[0])
        for step in reversed(range(self.filled)):
            if step + 1 < self.filled:
                contiguous = episode_step[step + 1] == episode_step[step] + 1
                running = torch.where(contiguous, running, 0)
                reaches_end = reaches_end & contiguous
            running = reward[step] + gamma * running * ~done[step]
            reaches_end = done[step] | (reaches_end & ~done[step])
            returns[step], complete[step] = running, reaches_end
        self.storage["return_to_go"] = returns
        self.storage["return_complete"] = complete

    def to(self, device: torch.device | str) -> "ReplayBuffer":
        self.device = device
        if self.storage is not None:
            self.storage = self.storage.to(device)
        return self

    @torch.no_grad()
    def add(self, transition: TensorDict) -> None:
        if transition.batch_size != torch.Size([self.num_envs]):
            raise ValueError('Replay expects one real transition per world')
        if self.storage is None:
            self.storage = transition.detach().to(self.device).unsqueeze(0).expand(self.capacity, self.num_envs).apply(torch.empty_like)
        self.storage[self.ptr].copy_(transition.detach())
        self.ptr = (self.ptr + 1) % self.capacity
        self.filled = min(self.capacity, self.filled + 1)

    def sample_windows(self, batch_size: int, window: int, *, allow_partial: bool = False) -> TensorDict:
        if batch_size < 1 or window < 1 or not self.filled or (not allow_partial and window > self.filled):
            raise ValueError('Need positive batch/window sizes and enough replay rows')
        starts = self.filled if allow_partial else self.filled - window + 1
        start = torch.randint(starts, (batch_size,), device=self.device)
        world = torch.randint(self.num_envs, (batch_size,), device=self.device)
        offset = torch.arange(window, device=self.device)
        positions = start[:, None] + offset
        rows = (self.ptr - self.filled + positions.clamp_max(self.filled - 1)) % self.capacity
        batch = self.storage[rows, world[:, None]]
        done = batch['next', 'done']
        prefix = torch.cat((torch.ones_like(done[:, :1]), ~done[:, :-1]), 1).int().cumprod(1).bool()
        count = batch['mdp_state', 'episode_step']
        contiguous = count == count[:, :1] + offset[None, :, None]
        batch['valid'] = prefix & contiguous.int().cumprod(1).bool() & (positions < self.filled).unsqueeze(-1)
        return batch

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
        if motion is not None and horizon:
            ids = self.storage['mdp_state', 'motion_id'][rows].squeeze(-1)
            frame = self.storage['mdp_state', 'motion_t'][rows].squeeze(-1)
            valid &= frame + horizon < motion.clip_end[ids] - motion.clip_start[ids]
        candidates = valid.flatten().nonzero(as_tuple=True)[0]
        if not candidates.numel():
            raise ValueError('No replay starts have enough remaining reference frames for imagination')
        chosen = candidates[torch.randint(len(candidates), (batch_size,), device=self.device)]
        return self.storage[rows[chosen // self.num_envs], chosen % self.num_envs].clone()


def sample_replay_batches(
    online: ReplayBuffer, prior: ReplayBuffer | None, batch_size: int,
    prior_ratio: float, window: int, count: int,
) -> tuple[tuple[TensorDict, ...], int]:
    """Sample ``count`` mixed batches in one vectorized gather."""
    if count < 1:
        raise ValueError("Replay batch count must be positive")
    prior_count = int(batch_size * prior_ratio) if prior is not None else 0
    online_count = batch_size - prior_count
    online_chunks = (
        online.sample_windows(online_count * count, window).chunk(count, dim=0)
        if online_count else None
    )
    prior_chunks = (
        prior.sample_windows(prior_count * count, window, allow_partial=True).chunk(count, dim=0)
        if prior_count else None
    )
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
        batches.append(torch.cat((online_chunk, prior_chunk.select(*online_chunk.keys(True, True))), dim=0))
    return tuple(batches), online_count


def sample_replay_mix(
    online: ReplayBuffer, prior: ReplayBuffer | None, batch_size: int,
    prior_ratio: float, window: int,
) -> tuple[TensorDict, int]:
    """Sample a fixed-size batch with prior rows following online rows."""
    batches, online_count = sample_replay_batches(online, prior, batch_size, prior_ratio, window, 1)
    return batches[0], online_count
