"""Convert checkpointed G1Jump demonstrations to G1JumpStream STOP trajectories."""
import argparse
from pathlib import Path

import torch
from tensordict import TensorDict

from newrl.algos.common.replay import ReplayBuffer
from newrl.tasks.maneuver.configs import G1JumpStream
from newrl.tasks.maneuver.mdp import _advance
from newrl.tasks.maneuver.stream import StreamObservation


def convert(source: Path, destination: Path):
    if destination.exists() or destination.resolve() == source.resolve():
        raise ValueError('Choose a new output file')
    replay = ReplayBuffer.from_rollout(source)
    data = replay.storage
    if len(replay.checkpoint_rows) != replay.filled or data['observation', 'command'].size(-1) != 32:
        raise ValueError('Expected a checkpointed G1Jump archive')
    mdp = G1JumpStream().mdp
    observation = StreamObservation(mdp.goal, _index=0)
    for _, state in replay.checkpoint_rows:
        state.update(mdp.stop_fields(state))
    memory = torch.stack([state for _, state in replay.checkpoint_rows])
    physical = TensorDict({'feet_ground': data['next', 'physical_state', 'feet_ground']}, data.batch_size)
    for endpoint in (data, data['next']):
        command = endpoint['observation', 'command']
        physical['robot', 'body_pose_w'] = command[..., 6:13].unsqueeze(-2)
        if endpoint is not data:
            memory.update(_advance(physical, memory, 'robot', 0, mdp.sensor, mdp.goal))
            memory['jump_step'] = memory['jump_step'] + 1
        endpoint['observation', 'command'] = observation(physical, memory)
    return replay.save(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    arguments = parser.parse_args()
    print(convert(arguments.source, arguments.destination))
