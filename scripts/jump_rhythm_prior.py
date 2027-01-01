"""Relabel single jumps as STOP and independent continuing prefixes for a fixed rhythm.

With ``--chain`` the count is random, so one continuing copy serves every length.

The live task advances its own memory, observes and scores every transition, so
the archive cannot drift from the environment that trains on it.
"""
import argparse
from pathlib import Path

import torch
from tensordict import TensorDict

from newrl.algos.common.replay import ReplayBuffer
from newrl.core.env import StatefulEnvironment
from newrl.tasks.maneuver.configs import G1JumpChain, G1JumpRhythm, G1JumpRhythmTwoFoot


def convert(source: Path, destination: Path, jumps: int, slot_steps: int, seed: int,
            two_foot: bool = False, chain: bool = False, min_paid: float = .5):
    if destination.exists() or destination.resolve() == source.resolve():
        raise ValueError('Choose a new output file')
    original = ReplayBuffer.from_rollout(source)
    if chain:
        task, jumps = G1JumpChain(slot_steps=slot_steps), 2
    else:
        task = (G1JumpRhythmTwoFoot if two_foot else G1JumpRhythm)(jumps=jumps, slot_steps=slot_steps)
    task.num_envs = worlds = original.num_envs
    env = StatefulEnvironment(task)
    env.reset()
    mdp, device, horizon = env.mdp, env.device, env.mdp.goal.horizon
    if (len(original.checkpoint_rows) != horizon or original.filled != horizon
            or original.storage['observation', 'command'].size(-1) != 32
            or not 0 < slot_steps < horizon or jumps < 1):
        raise ValueError('Expected full checkpointed G1Jump demonstrations and valid slot lengths')
    if original.storage['next', 'done'][:-1].any() or not original.storage['next', 'terminated'][-1].all():
        raise ValueError('Each demonstration must contain exactly one complete jump')
    recorded_sim = original.checkpoint_rows[0][0]
    # Only feet touch the ground in the demonstrations, so an added body sensor reads no load.
    added = {name: torch.zeros_like(value).cpu() for name, value in env.snapshot()[0].items()
             if name not in recorded_sim.keys()}
    if not set(added) <= {'body_ground:force', 'body_ground:loaded'}:
        raise ValueError(f'Cannot fill missing simulator fields {sorted(added)}')
    observe, strict = mdp.observations['command'].terms[0][1], mdp.metrics['success']
    rewards = [term for _, term in mdp.rewards['task'].terms]
    generator = torch.Generator().manual_seed(seed)
    result = ReplayBuffer(horizon + (jumps - 1) * slot_steps, worlds, 'cpu')
    parts = []
    for index in reversed(range(jumps)):
        length = horizon if index == jumps - 1 else slot_steps
        data = original.storage[:length].clone()
        initial = original.checkpoint_rows[0][1].to(device)
        defaults = mdp.initial_state(worlds, data['action'].size(-1), device)
        memory = TensorDict({key: initial[key] if key in initial.keys() else defaults[key]
                             for key in mdp.replay_fields if key.startswith(('jump_', 'maneuver_'))},
                            [worlds], device=device)
        memory['jump_index'].fill_(0 if chain else index)
        if 'jump_stance' in memory.keys():  # The feet have not moved yet after the first step.
            feet = mdp._foot_positions(data['next', 'physical_state'][0].to(device))
            for name in ('jump_stance', 'jump_support', 'jump_takeoff'):
                memory[name] = feet.clone()
        memory['jump_root_z'] = initial['maneuver_origin'][:, 2:3].clone()
        rng = torch.randint(1, 2147483647, initial['command_rng'].shape, generator=generator).to(device)
        memory['command_rng'] = rng
        probability = mdp.continuation_probability
        if chain:  # Fix this copy's role; the slot after it continues at random.
            mdp.continuation_probability = float(index < jumps - 1)
        memory.update(mdp._lookahead(rng, memory['jump_index']))
        mdp.continuation_probability = probability
        start = memory['jump_index'].clone()
        paid = torch.zeros(worlds, 1, dtype=torch.bool, device=device)
        total = torch.zeros(worlds, 1, device=device)
        commands, successors = [], []
        for step, (sim, recorded) in enumerate(original.checkpoint_rows[:length]):
            state = recorded.clone()
            state.update(memory.cpu())
            result.checkpoint_rows.append((sim.clone().update(added), state))
            physical = data['next', 'physical_state'][step].to(device)
            decision = physical.clone()
            decision['robot', 'body_pose_w'][:, mdp._body_index] = data['observation', 'command'][step, :, 6:13].to(device)
            commands.append(observe(decision, memory))
            paid |= strict(physical, memory)[0] > 0
            for term in rewards:
                value = term(physical, memory)
                total += value[0] if isinstance(value, tuple) else value
            memory = memory.clone()
            mdp._advance_task_state(physical, memory)
            successors.append(observe(physical, memory))
        if index != jumps - 1 and not (memory['jump_index'] == start + 1).all():
            raise ValueError('Continuing demonstrations must land by the boundary')
        turns = initial['maneuver_target_rotation'][:, 0].rad2deg().round()
        by_turn = {int(turn): f'{int(paid[turns == turn].sum())}/{int((turns == turn).sum())}' for turn in turns.unique()}
        print(f'slot {index}: {int(paid.sum())}/{worlds} demonstrations pass the strict check, '
              f'by turn in degrees {by_turn}')
        rewarded = {int(turn): round(float(total[turns == turn].mean()), 1) for turn in turns.unique()}
        print(f'slot {index}: mean task reward by turn {rewarded}, lowest {float(total.min()):.1f}')
        if paid.float().mean() < min_paid:
            raise ValueError(f'Fewer than {min_paid:.0%} of the demonstrations pass the strict check')
        data['observation', 'command'] = torch.stack(commands).cpu()
        data['next', 'observation', 'command'] = torch.stack(successors).cpu()
        torch.testing.assert_close(data['observation', 'command'][1:], data['next', 'observation', 'command'][:-1])
        parts.append(data)
    result.storage = torch.cat(parts, 0)
    result.filled = result.capacity
    return result.save(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--jumps', type=int, default=3)
    parser.add_argument('--slot-steps', type=int, default=100)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--two-foot', action='store_true')
    parser.add_argument('--chain', action='store_true', help='G1JumpChain; ignores --jumps')
    parser.add_argument('--min-paid', type=float, default=.5,
                        help='least share of demonstrations that must pass the strict check in every slot')
    convert(**vars(parser.parse_args()))
