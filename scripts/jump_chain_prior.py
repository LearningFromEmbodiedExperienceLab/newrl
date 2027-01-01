"""Relabel single-jump G1Jump demonstrations as a G1JumpChain prior.

Every demonstration appears once as a final jump, and once as the first
``slot_steps`` steps of a jump that continues. Both earn the same touchdown payment.
"""
import argparse
from pathlib import Path

import torch

from newrl.algos.common.relabel import join_segments, replay_segment
from newrl.algos.common.replay import ReplayBuffer
from newrl.core.env import StatefulEnvironment
from newrl.tasks.maneuver.configs import G1JumpChain


def convert(source: Path, destination: Path, slot_steps: int = 100, seed: int = 101, min_paid: float = .5):
    if destination.exists() or destination.resolve() == source.resolve():
        raise ValueError('Choose a new output file')
    original = ReplayBuffer.from_rollout(source)
    task = G1JumpChain(slot_steps=slot_steps)
    task.num_envs = worlds = original.num_envs
    env = StatefulEnvironment(task)
    env.reset()
    mdp, horizon = env.mdp, env.mdp.goal.horizon
    if (original.filled != horizon or original.storage['observation', 'command'].size(-1) != 32
            or not 0 < slot_steps < horizon):
        raise ValueError('Expected full checkpointed G1Jump demonstrations and a valid slot length')
    if original.storage['next', 'done'][:-1].any() or not original.storage['next', 'terminated'][-1].all():
        raise ValueError('Each demonstration must contain exactly one complete jump')
    generator = torch.Generator().manual_seed(seed)
    turns = original.checkpoint_rows[0][1]['maneuver_target_rotation'][:, 0].rad2deg().round()

    def by_turn(value):
        return {int(turn): value(turns == turn) for turn in turns.unique()}

    parts = []
    for continuing, length in ((False, horizon), (True, slot_steps)):
        def start(physical, state, continuing=continuing):
            feet = mdp._task_reward._feet
            # The takeoff spot is where the feet are after the first step, before they move.
            first = original.storage['next', 'physical_state'][0].to(env.device)
            positions = first['robot', 'body_pose_w'][:, list(feet), :2]
            for name in ('jump_stance', 'jump_support', 'jump_takeoff'):
                state[name] = positions.clone()
            rng = torch.randint(1, 2147483647, state['command_rng'].shape, generator=generator).to(env.device)
            probability = mdp.continuation_probability
            mdp.continuation_probability = float(continuing)  # Fix this copy's role only.
            state.update(mdp._lookahead(rng, state['jump_index']))
            mdp.continuation_probability = probability
            return state

        part = replay_segment(env, original, start, length, unloaded=('body_ground',))
        if continuing and not (part.state['jump_index'] == 1).all():
            raise ValueError('Continuing demonstrations must land by the boundary')
        passed = (part.metrics['success'][..., 0] > 0).any(0)
        total = part.reward['task'].sum((0, -1))
        name = 'continuing prefix' if continuing else 'final jump'
        print(f'{name}: {int(passed.sum())}/{worlds} demonstrations pass the strict check, by turn in degrees '
              f'{by_turn(lambda mask: f"{int(passed[mask].sum())}/{int(mask.sum())}")}')
        print(f'{name}: mean task reward by turn {by_turn(lambda mask: round(float(total[mask].mean()), 1))}, '
              f'lowest {float(total.min()):.1f}')
        if passed.float().mean() < min_paid:
            raise ValueError(f'Fewer than {min_paid:.0%} of the demonstrations pass the strict check')
        parts.append(part)
    return join_segments(parts).save(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--slot-steps', type=int, default=100)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--min-paid', type=float, default=.5,
                        help='least share of demonstrations that must pass the strict check in each copy')
    convert(**vars(parser.parse_args()))
