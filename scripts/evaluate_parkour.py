"""Compare deterministic parkour crossings on an equal number of trials per course and level."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from newrl.commands.playback import PlaybackConfig, build_playback
from newrl.tasks.locomotion.parkour import ParkourMDP
from newrl.sensors import PerspectiveHeightMapConfig
from newrl.terrains.parkour_routes import ParkourRoutesConfig
from newrl.utils.config import load


@torch.no_grad()
def evaluate(checkpoint: Path, seed: int, trials: int, flat_scan: bool, mirror: bool = False,
             report: Path | None = None) -> None:
    config = torch.load(checkpoint, weights_only=True, map_location="cpu")["config"]
    task = load(config["task"])
    if not isinstance(task.mdp, ParkourMDP):
        raise ValueError("Expected a parkour checkpoint")
    if trials <= 0:
        raise ValueError("trials must be positive")
    if mirror:
        if not isinstance(task.terrain, ParkourRoutesConfig):
            raise ValueError("--mirror requires a route checkpoint")
        task.terrain = replace(task.terrain, mirrored=not task.terrain.mirrored)
    courses = task.terrain.courses
    levels = task.terrain.levels
    worlds = trials * levels * len(courses)
    task = replace(
        task, num_envs=worlds, output_physical_fields=(("robot", "body_pose_w"),),
        terrain=replace(task.terrain, seed=seed),
        mdp=replace(task.mdp, curriculum=False, fixed_course=None, fixed_level=None, seed=seed),
    )
    env, policy = build_playback(PlaybackConfig(task=task, checkpoint=str(checkpoint)), default_worlds=worlds)
    carry = env.reset()
    (base,), _ = env.scene.entities["robot"].find_bodies(task.mdp.root_body)
    spawn = carry["physical_state", "robot", "body_pose_w"][:, base]
    start_x = spawn[:, 0].clone()
    offset = spawn[:, 1] - env.mdp_state["origin"][:, 1]
    initial_yaw = 2 * torch.atan2(spawn[:, 5], spawn[:, 6])
    peak_lateral = torch.zeros_like(start_x)
    gates = env.scene.terrain.meta.get("gates")
    if gates is not None:
        first, last, side, width = start_x.new_tensor(gates).repeat(trials, 1).unbind(-1)
        origin = env.mdp_state["origin"].clone()
        passed_first = torch.zeros_like(start_x, dtype=torch.bool)
        passed_both = torch.zeros_like(passed_first)
    distance = torch.zeros_like(start_x)
    target = env.mdp_state["velocity_command"][:, :2].norm(dim=-1)
    assert torch.equal(env.mdp_state["level"].flatten().cpu(),
                       torch.arange(levels).repeat_interleave(len(courses)).repeat(trials))
    active = torch.ones(worlds, dtype=torch.bool, device=env.device)
    success = torch.zeros_like(active)
    failure = torch.zeros_like(active)
    steps = torch.zeros_like(active, dtype=torch.long)
    stalled = torch.zeros_like(active)
    contacts = {name: torch.zeros_like(active) for name in ("base_wall", "base_ceiling", "base_ground")
                if name in task.mdp.metrics}
    grid = task.sensors["terrain_scan"]
    if flat_scan and isinstance(grid, PerspectiveHeightMapConfig):
        x = grid.forward_offset + ((grid.rows - 1) / 2 - torch.arange(grid.rows, device=env.device)) * grid.spacing
        y = ((grid.cols - 1) / 2 - torch.arange(grid.cols, device=env.device)) * grid.spacing
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        flat = torch.stack([xx, yy, torch.full_like(xx, -grid.nominal_height), torch.ones_like(xx)])
    best = start_x.clone()
    idle = torch.zeros_like(steps)
    for _ in range(task.mdp.truncations["timeout"].steps):
        if flat_scan:
            scan = carry["observation", "extero"]
            if isinstance(grid, PerspectiveHeightMapConfig):
                scan.copy_(flat)
            else:
                scan[:, 0].fill_(-0.45)
                scan[:, 1].fill_(1)
        decision = policy.act(carry, deterministic=True)
        successor = env.step_(decision)["next"]
        done = successor["done"].flatten()
        success |= active & successor["truncation_terms", "finish"].flatten()
        for name, touched in contacts.items():
            touched |= active & successor["metrics", name].flatten()
        failure |= active & successor["terminated"].flatten()
        steps += active
        # Flag a full second without gaining 10 cm, including episodes that later finish.
        pose = successor["physical_state", "robot", "body_pose_w"][:, base]
        x = pose[:, 0]
        if gates is not None:
            local_x = x - origin[:, 0]
            local_y = side * (pose[:, 1] - origin[:, 1])
            # Sample the base inside each 25 cm barrier slab.
            passed_first |= active & (local_x >= first) & (local_x <= first + 0.25) & (local_y > width - 1.5)
            passed_both |= active & passed_first & (local_x >= last) & (local_x <= last + 0.25) & (local_y < 1.5 - width)
        lateral = (pose[:, 1] - spawn[:, 1]).abs()
        peak_lateral = torch.where(active, torch.maximum(peak_lateral, lateral), peak_lateral)
        distance = torch.where(active, x - start_x, distance)
        moved = x >= best + 0.1
        best = torch.where(moved, x, best)
        idle = torch.where(moved, 0, idle + 1)
        stalled |= active & (idle * env.control_dt >= 1.0)
        active &= ~done
        carry = successor.select("observation")
        if env.use_reset_graph:
            reset = env.reset_masked(done)
        else:
            reset = env.reset(done.nonzero().flatten())
        carry = reset.select("observation").where(done, carry)
    assert not active.any() and not (success & failure).any()
    print(f"{checkpoint} seed={seed} trials={trials} flat_scan={flat_scan} mirror={mirror}")
    if gates is not None:
        hard = width > 1.5
        print(f"finished through both openings={int((success & passed_both).sum())}/{worlds}")
        print(f"non-overlapping openings={int((hard & success & passed_both).sum())}/{int(hard.sum())}")
    if contacts:
        clean = success & ~contacts["base_wall"] & ~contacts["base_ceiling"]
        print(f"contact-free finishes={int(clean.sum())}/{worlds}")
        for i, name in enumerate(courses):
            selected = slice(i, None, len(courses))
            summary = " ".join(f"{k}={int(v[selected].sum())}" for k, v in contacts.items())
            print(f"{name} clean={int(clean[selected].sum())}/{levels * trials} {summary}")
    outcomes = torch.stack((success, failure, ~(success | failure), stalled), -1)
    counts = outcomes.view(trials, levels, len(courses), 4).sum(0).cpu()
    print("course     finish%  fail%  timeout%  stalled%  success per level (%)")
    for i, name in enumerate(courses):
        rates = counts[:, i].float() * (100 / trials)
        print(f"{name:10}", *(f"{x:7.2f}" for x in rates.mean(0)), "  ", *(f"{x:.1f}" for x in rates[:, 0]))
    print(f"overall={int(success.sum())}/{worlds} ({success.float().mean().item():.3%})")
    for label, mask in (
        ("offset >= 0.4 m", offset.abs() >= 0.4),
        ("yaw >= 20 deg", initial_yaw.abs() >= torch.pi / 9),
        ("outward start", (offset.abs() >= 0.4) & (offset * initial_yaw > 0) & (initial_yaw.abs() >= torch.pi / 9)),
    ):
        if mask.any():
            print(f"{label}: {int(success[mask].sum())}/{int(mask.sum())} finishes")
    if report is not None:
        # Keep the individual results so paired starts can be compared across layouts.
        fields = {"finish": success, "failure": failure, "stall": stalled, "steps": steps,
                  "distance": distance, "target": target, "offset": offset, "yaw": initial_yaw, **contacts}
        if gates is not None:
            fields.update(first=passed_first, both=passed_both)
        payload = {"checkpoint": str(checkpoint), "seed": seed, "mirror": mirror, "flat_scan": flat_scan,
                   "courses": courses, "levels": levels, "trials": trials, "dt": env.control_dt,
                   "results": {k: v.reshape(trials, levels, len(courses)).cpu().tolist() for k, v in fields.items()}}
        report.write_text(json.dumps(payload) + "\n")
    if success.any():
        print(f"mean peak lateral excursion={peak_lateral[success].mean().item():.3f}m")
        duration = steps[success] * env.control_dt
        speed = distance[success] / duration
        print(f"successful trials: time={duration.mean().item():.2f}s "
              f"speed={speed.mean().item():.2f}m/s "
              f"mean absolute speed error={(speed - target[success]).abs().mean().item():.3f}m/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--flat-scan", action="store_true")
    parser.add_argument("--mirror", action="store_true", help="Reflect route geometry while keeping spawn draws fixed")
    parser.add_argument("--report", type=Path, help="Write per-trial JSON in trial, level, course order")
    args = parser.parse_args()
    evaluate(**vars(args))
