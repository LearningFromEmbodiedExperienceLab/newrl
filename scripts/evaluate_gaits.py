"""Evaluate shared PPO on gait switches, measuring actual contacts and centered rank."""

import argparse
import json
from pathlib import Path

import torch
from tensordict import TensorDict

from newrl.commands.playback import PlaybackConfig, build_playback
from newrl.mdp.observations import BodyLinearVelocity
from newrl.tasks.locomotion.terms import VelocityCommandError
from newrl.utils.config import load
from newrl.tasks.locomotion.gaits import GAITS


def rank(samples):
    x = samples.double()
    x -= x.mean(0)
    eig = torch.linalg.eigvalsh(x.T @ x).flip(0).clamp_min(0)
    p = eig.sqrt() / eig.sqrt().sum()
    return dict(effective=float((-torch.special.xlogy(p, p).sum()).exp()),
                pc90=1 + int((eig.cumsum(0) < .9 * eig.sum()).sum()))


@torch.no_grad()
def evaluate(path, worlds, speed, seed, force_trot, probe=None):
    torch.manual_seed(seed)
    snapshot = torch.load(path, weights_only=True, map_location="cpu")
    task = load(snapshot["config"]["task"])
    task.compile_mdp = False
    mdp = task.mdp
    mdp.seed = seed
    if force_trot:
        mdp.fixed_gait = "trot"
    mdp.perturbations.clear()
    if speed is not None:
        mdp.vx = (speed, speed)
        mdp.vy = mdp.yaw_rate = (0., 0.)
    task.output_physical_fields = (("feet_ground", "loaded"),)
    mdp.metrics["xy"] = VelocityCommandError(
        BodyLinearVelocity("robot", mdp.root_body, frame="yaw"), slice(0, 2), 1.,
    )
    env, policy = build_playback(PlaybackConfig(task=task), snapshot=snapshot,
                                 num_envs=worlds, default_worlds=worlds)
    slots = dict(env.mdp.rewards["gait"].terms)["phase_tracking"]._slots
    probe_inputs = []
    if probe is not None:
        if mdp.fixed_gait != "trot":
            raise ValueError("Use a trot-only rollout to compare policies on common states")
        other = torch.load(probe, weights_only=True, map_location="cpu")
        comparison = load(other["config"]["algo"]).build(env).to(policy.device)
        comparison.load_state_dict(other["policy"])
        comparison.eval()
    obs = env.reset()
    live = torch.ones(worlds, dtype=torch.bool, device=policy.device)
    features, actions, masks, ids, stats = [], [], [], [], []
    hook = policy.trunk.register_forward_hook(lambda module, inputs, output: features.append(output.clone()))
    try:
        for _ in range(3 * mdp.gait_steps):
            state = env.mdp_state
            target = state["leg_phase"] < state["cadence_duty"][:, 1:]
            ids.append(state["gait_id"].flatten().clone())
            masks.append(live.clone())
            if probe is not None:
                probe_inputs.append(obs["observation"].clone())
            decision = policy.act(obs.select("observation"), deterministic=True)
            actions.append(decision["action"].clone())
            obs = env.step_(decision)["next"]
            contact = obs["physical_state", "feet_ground", "loaded"][:, slots]
            fl, fr, rl, rr = contact.unbind(-1)
            pairs = [(a == b).float() for a, b in ((fl, rr), (fr, rl), (fl, rl),
                                                    (fr, rr), (fl, fr), (rl, rr))]
            stats.append(torch.stack((
                (contact == target).float().mean(-1), -obs["metrics", "xy"].flatten(),
                contact.float().mean(-1), *(sum(pairs[i:i+2]) / 2 for i in (0, 2, 4)),
            ), -1))
            live &= ~obs["done"].flatten()
    finally:
        hook.remove()

    valid = torch.stack(masks)
    steps = torch.arange(len(masks), device=valid.device)[:, None]
    steady = valid & (steps % mdp.gait_steps >= mdp.transition_steps)
    transition = valid & ~steady & (steps >= mdp.gait_steps)
    gait = torch.stack(ids)
    data = torch.stack(stats)
    actions, features = torch.stack(actions), torch.stack(features)
    rate = actions.diff(dim=0, prepend=actions[:1]).square().mean(-1).sqrt()

    def summary(mask):
        means = data[mask].mean(0).tolist()
        return dict(frames=int(mask.sum()), action_delta=float(rate[mask].mean()), **dict(zip(
            ("agreement", "xy_error", "loaded", "diagonal", "lateral", "front_rear"), means,
        )))

    def ranks(mask):
        idx = mask.flatten().nonzero().flatten()
        idx = idx[torch.randperm(len(idx), device=idx.device)[:8192]]
        return dict(n=len(idx), action=rank(actions.flatten(0, 1)[idx]),
                    trunk=rank(features.flatten(0, 1)[idx]))

    result = dict(checkpoint=str(path), worlds=worlds, seed=seed, speed=speed,
                  finished=int(live.sum()), steady=summary(steady), rank=ranks(steady), gaits={})
    if probe is not None:
        idx = steady.flatten().nonzero().flatten()
        idx = idx[torch.randperm(len(idx), device=idx.device)[:8192]]
        common = torch.stack(probe_inputs).reshape(-1)[idx]
        result["probe"] = str(probe)
        result["common_states"] = {}
        for name, model in (("control", policy), ("probe", comparison)):
            outputs = []
            handle = model.trunk.register_forward_hook(lambda module, inputs, output: outputs.append(output))
            try:
                decision = model.act(TensorDict({"observation": common}, batch_size=common.batch_size), deterministic=True)
            finally:
                handle.remove()
            result["common_states"][name] = dict(action=rank(decision["action"]), trunk=rank(outputs[0]))
    if mdp.fixed_gait is None:
        result["transition"] = summary(transition)
    for label, name in enumerate(GAITS):
        mask = steady & (gait == label)
        if mask.any():
            result["gaits"][name] = dict(**summary(mask), rank=ranks(mask))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=512)
    command = parser.add_mutually_exclusive_group()
    command.add_argument("--speed", type=float, default=.8)
    command.add_argument("--sample-twists", dest="speed", action="store_const", const=None)
    parser.add_argument("--seed", type=int, default=507)
    parser.add_argument("--force-trot", action="store_true")
    parser.add_argument("--probe", type=Path, help="Also evaluate this policy on the control's trot observations")
    args = parser.parse_args()
    report = evaluate(args.checkpoint, args.worlds, args.speed, args.seed, args.force_trot, args.probe)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
