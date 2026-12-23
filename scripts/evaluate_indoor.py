"""Deterministic first-episode evaluation on fresh routes, with optional sensor ablation."""

from dataclasses import replace
import argparse
import json
from pathlib import Path

import torch

from newrl.commands.playback import PlaybackConfig, build_playback
from newrl.utils.config import load


@torch.no_grad()
def evaluate(checkpoint, seed, trials, blind):
    task = load(torch.load(checkpoint, weights_only=True, map_location="cpu")["config"]["task"])
    task = replace(
        task,
        num_envs=trials,
        mdp=replace(task.mdp, route_seed=seed, seed=seed, fixed_level=None),
        output_physical_fields=(("robot", "body_pose_w"),),
    )
    env, policy = build_playback(PlaybackConfig(task=task, checkpoint=str(checkpoint)), default_worlds=trials)
    (base,), _ = env.scene.entities["robot"].find_bodies("base_link")
    results = []
    for level in range(3):
        env.configure_playback({"route": ("Short", "Medium", "Long")[level]})
        carry = env.reset()

        def xy(obs):
            return obs["physical_state", "robot", "body_pose_w"][:, base, :2]

        goal = env.mdp_state["goal"].clone()
        route = env.mdp_state["route"].flatten().clone()
        assert (env.mdp_state["level"] == level).all()
        start = xy(carry).clone()

        def zone(p):
            # Six rooms on either side of the 5 m central gallery in Aster Hall.
            column = (p[:, 0] / 10).floor().long()
            return torch.where((p[:, 1] - 15).abs() < 2.5, 12, column + 6 * (p[:, 1] > 15).long())

        changed = torch.zeros(trials, device=env.device, dtype=torch.bool)
        pos = start
        length = torch.zeros(trials, device=env.device)
        live = torch.ones_like(length, dtype=torch.bool)
        fail, win = ~live, ~live
        steps = torch.zeros_like(length)
        for i in range(task.mdp.truncations["timeout"].steps):
            if blind:
                for key in ("extero", "depth"):
                    carry["observation", key].zero_()
            nxt = env.step_(policy.act(carry, deterministic=True))["next"]
            done = nxt["done"].flatten()
            failed = nxt["terminated"].flatten()
            fail |= live & failed
            win |= live & ~failed & nxt["truncation_terms", "arrival"].flatten()
            steps += live
            moved = torch.where(live[:, None], xy(nxt), pos)
            changed |= zone(moved) != zone(start)
            length += (moved - pos).norm(dim=-1)
            pos = moved
            live &= ~done
            if i % 32 == 31 and not live.any():
                break
            carry = nxt.select("observation")
            reset = env.reset(done.nonzero().flatten())
            carry = reset.select("observation").where(done, carry)
        assert not live.any()
        error = (goal - pos).norm(dim=-1)
        assert (error[win] < 0.5001).all()
        row = dict(
            level=level,
            changed_room=int(changed.sum()),
            cross_room_success=int((win & changed).sum()),
            trials=trials,
            unique_routes=route.unique().numel(),
            success=int(win.sum()),
            failures=int(fail.sum()),
            timeout=int((~win & ~fail).sum()),
            mean_distance_m=float(length.mean()),
            mean_error_m=float(error.mean()),
            mean_duration_s=float(steps.mean() * env.control_dt),
        )
        print(row, flush=True)
        results.append(row)
    return dict(seed=seed, masked=blind, levels=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--trials", type=int, default=256)
    parser.add_argument("--seed", type=int, default=511)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    a = parser.parse_args()
    a.report.write_text(
        json.dumps(evaluate(a.checkpoint, a.seed, a.trials, a.blind), indent=2, allow_nan=False)
    )
