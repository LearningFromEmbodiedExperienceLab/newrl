"""Relabel recorded rollouts for another task by replaying their physics through its MDP.

Nothing is simulated again. The target task's own step updates its memory and
builds the observations, so an archive cannot drift from the environment that
trains on it. Rewards and endings stay as recorded; training recomputes rewards
when it loads the archive.

A converter chooses the worlds and segments and supplies the starting task state,
which is where the new command goes::

    parts = [replay_segment(env, source, start, length) for length in (193, 100)]
    join_segments(parts).save(destination)
"""
from collections.abc import Callable
from dataclasses import dataclass

import torch
from tensordict import TensorDict

from newrl.algos.common.replay import ReplayBuffer
from newrl.core.env import StatefulEnvironment


@dataclass
class Segment:
    """One replayed stretch of the source, in ``[time, world]`` order."""

    data: TensorDict
    checkpoints: list[tuple[TensorDict, TensorDict]]
    reward: TensorDict  # The target task's reward groups.
    metrics: TensorDict
    state: TensorDict  # Task state after the last step.


@torch.no_grad()
def replay_segment(
    env: StatefulEnvironment,
    source: ReplayBuffer,
    start: Callable[[TensorDict, TensorDict], TensorDict],
    length: int | None = None,
    *,
    worlds: torch.Tensor | None = None,
    observations: tuple[str, ...] = ('command',),
    unloaded: tuple[str, ...] = (),
) -> Segment:
    """Replay the first ``length`` recorded steps under ``env``'s task.

    Args:
        env: Target environment with one world per selected source world, already reset.
        source: Checkpointed rollout with physical states on ``next``.
        start: ``start(physical_state, state)`` returns the task state of the first
            step. ``state`` holds the task's defaults, overlaid with the recorded
            fields that the task also replays.
        length: Number of steps; the whole archive by default.
        worlds: Source worlds to replay; all by default.
        observations: Observation groups to rebuild. Others are kept as recorded,
            so the source needs no physical fields that only they read.
        unloaded: Contact sensors of the target that the source lacks and that
            provably read no load in it. They are filled with zeros.
    """
    length = source.filled if length is None else length
    if not 0 < length <= source.filled or len(source.checkpoint_rows) != source.filled:
        raise ValueError('Replay needs a checkpoint at every recorded step')
    worlds = torch.arange(source.num_envs) if worlds is None else worlds
    if env.num_envs != len(worlds):
        raise ValueError(f'The environment needs {len(worlds)} worlds, not {env.num_envs}')
    mdp, device = env.mdp, env.device
    prefixes = tuple(f'{name}:' for name in unloaded)
    added = {name: torch.zeros_like(value).cpu() for name, value in env.snapshot()[0].items()
             if name not in source.checkpoint_rows[0][0].keys()}
    if wrong := sorted(name for name in added if not name.startswith(prefixes)):
        raise ValueError(f'Cannot fill missing simulator fields {wrong}')
    sims, recorded = [], []
    for sim, state in source.checkpoint_rows[:length]:
        sims.append(sim[worlds].clone().update({name: value.clone() for name, value in added.items()}))
        recorded.append(state[worlds])
    data = source.storage[:length][:, worlds].clone()
    for step, state in enumerate(recorded):
        if not torch.equal(state['episode_step'], data['mdp_state', 'episode_step'][step]):
            raise ValueError(f'Checkpoint {step} was not taken before its step; collect the source again')

    env.restore(sims[0].to(device), env.mdp_state)
    physical = env.scene.read(env.state, env.observables)
    empty = {key: torch.zeros_like(physical[key]) for key in physical.keys(True, True)
             if isinstance(key, tuple) and key[0] in unloaded}
    state = mdp.initial_state(env.num_envs, env.action_dim, device)
    first = recorded[0].to(device)
    state.update({key: first[key] for key in mdp.replay_fields if key in first.keys()})
    state = start(physical, state)
    # Endings stay as recorded, and only the rebuilt observations are evaluated.
    saved = mdp.observations, mdp.terminations, mdp.truncations
    mdp.observations = {name: saved[0][name] for name in observations}
    mdp.terminations, mdp.truncations = {}, {}
    try:
        return _replay(env, data, sims, empty, physical, state, observations)
    finally:
        mdp.observations, mdp.terminations, mdp.truncations = saved


def _replay(env, data, sims, empty, physical, state, observations):
    mdp, device, length = env.mdp, env.device, len(sims)
    observation = mdp.compute_observation(physical, state)

    checkpoints, current, successors, rewards, metrics = [], [], [], [], []
    for step in range(length):
        checkpoints.append((sims[step], state.select(*mdp.replay_fields).cpu()))
        physical = data['next', 'physical_state'][step].to(device).clone()
        for key, value in empty.items():
            physical[key] = value
        action = data['action'][step].to(device)
        executed = action.clone()
        env.scene.actions.process_actions(executed)
        current.append(observation.cpu())
        state, transition = mdp.step(physical, state, executed, action)
        observation = transition['observation']
        successors.append(observation.cpu())
        rewards.append(transition['reward'].cpu())
        metrics.append(transition['metrics'].cpu())
    for name in observations:
        data['observation', name] = torch.stack([row[name] for row in current])
        data['next', 'observation', name] = torch.stack([row[name] for row in successors])
    return Segment(data, checkpoints, torch.stack(rewards), torch.stack(metrics), state)


def join_segments(segments: list[Segment]) -> ReplayBuffer:
    """One archive holding the segments one after another in every world.

    Replay treats the jump in recorded steps between two segments as a boundary.
    """
    storage = torch.cat([segment.data for segment in segments], 0)
    result = ReplayBuffer(*storage.batch_size, 'cpu')
    result.storage, result.filled = storage, storage.batch_size[0]
    result.checkpoint_rows = [row for segment in segments for row in segment.checkpoints]
    return result
