"""Stateful environment collision sweep with isolated GPU memory measurements."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product
from multiprocessing import get_context
from statistics import median
from time import perf_counter

import torch
from newton import GeoType
import warp as wp
from tensordict import TensorDict

from newrl.collision import MujocoCollisionConfig, NewrlCollisionConfig, NewtonCollisionConfig
from newrl.tasks.hiking.configs import AnymalHikingTrack
from newrl.tasks.locomotion.configs import AnymalLocoFlat
from newrl.utils.config import cs
from newrl.env import StatefulEnvironment
from newrl.terrains import (
    TERRAIN_CONTACT_DAMPING,
    TERRAIN_CONTACT_STIFFNESS,
    BorderConfig,
    FlatMeshTerrainConfig,
    Terrain,
    TerrainConfig,
    flat_ground_mesh,
)
from newrl.utils.profiling import StageProfiler


@dataclass(frozen=True)
class MixedCollisionTerrain(TerrainConfig):
    mesh_resolution: int = 128
    mesh_size: float = 20.0

    def build(self, builder):
        native = replace(cs.get("terrain", "rough_hard"), rows=1, border=BorderConfig(width=0))
        terrain = native.build(builder)
        x = -(native.tile_size + self.mesh_size) / 2 - 1.0
        mesh = flat_ground_mesh(self.mesh_resolution, self.mesh_size, 1.0)
        builder.add_shape_mesh(
            body=-1, mesh=mesh, label="ground_mesh",
            xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()),
        )
        return Terrain(spawn_locations=((x, 0.0, 0.0), *terrain.spawn_locations))


def time_steps(env, initial, inputs, count, profiler=None):
    # Identical simulator and task checkpoints before warmup and each trial.
    env.restore(*initial)
    torch.cuda.synchronize(env.device)
    env.profiler = profiler
    start = perf_counter()
    for step in range(count):
        env.step_(inputs[step % len(inputs)].copy())
    torch.cuda.synchronize(env.device)
    elapsed = (perf_counter() - start) / count
    env.profiler = None
    return elapsed


COLLISION = {"newton": NewtonCollisionConfig, "mujoco": MujocoCollisionConfig, "newrl": NewrlCollisionConfig}


def contact_diagnostics(env, initial, inputs, steps):
    """Sample terrain contacts, constraint rows, and solver iterations after each step.

    Terrain contacts come from Newton's contact buffer (newton and newrl detectors),
    grouped by robot shape type and body name. Constraint rows and iterations come
    from MuJoCo Warp; ``overflow_worlds`` counts world-steps that reached ``njmax``.
    """
    env.restore(*initial)
    model = env.model
    terrain = torch.zeros(model.shape_count, dtype=torch.bool, device=env.device)
    terrain[env.scene.terrain_shapes] = True
    shape_type = wp.to_torch(model.shape_type).long()
    shape_body = wp.to_torch(model.shape_body).long()
    labels = list(model.body_label)
    kinds = {int(value): value.name for value in GeoType}
    njmax = env.config.solver.njmax
    data = getattr(env.sim, "mjw_data", None)
    totals: dict[str, list[float]] = {}
    rows, iterations, overflow, use_bvh, active = [], [], 0, [], []
    for step in range(steps):
        env.step_(inputs[step % len(inputs)].copy())
        if data is not None:
            nefc = wp.to_torch(data.nefc).float()
            rows.append(nefc)
            iterations.append(wp.to_torch(data.solver_niter).float())
            overflow += int((nefc >= njmax).sum())
            active.append(float(data.nacon.numpy()[0]) / env.num_envs)
        for collider in getattr(env.collision, "terrain_colliders", ()):
            counts = getattr(collider, "counts", None)
            if counts is not None:
                use_bvh.append(float((wp.to_torch(counts) == -1).float().mean()))
        if env.contacts is None or data is not None and env.config.collision.__class__.__name__ == "MujocoCollisionConfig":
            continue
        count = int(env.contacts.rigid_contact_count.numpy()[0])
        a = wp.to_torch(env.contacts.rigid_contact_shape0)[:count].long()
        b = wp.to_torch(env.contacts.rigid_contact_shape1)[:count].long()
        pair = terrain[a] ^ terrain[b]
        robot = torch.where(terrain[a], b, a)[pair]
        per_shape = torch.bincount(robot, minlength=model.shape_count)
        touching = per_shape > 0
        for shape in touching.nonzero().flatten().tolist():
            body = labels[shape_body[shape]].rsplit("/", 1)[-1] if shape_body[shape] >= 0 else "static"
            key = f"{kinds.get(int(shape_type[shape]), shape_type[shape])}:{body}"
            totals.setdefault(key, []).append(float(per_shape[shape]))
    result = {
        "terrain_contacts_per_touching_shape": {
            key: {"mean": sum(values) / len(values), "max": max(values), "samples": len(values)}
            for key, values in sorted(totals.items())
        },
        "use_bvh_row_fraction": sum(use_bvh) / len(use_bvh) if use_bvh else None,
    }
    if rows:
        rows, iterations = torch.stack(rows), torch.stack(iterations)
        result.update({
            "nefc_per_world": {"mean": float(rows.mean()), "max": float(rows.max())},
            "mujoco_contacts_per_world": sum(active) / len(active),
            "nconmax": env.config.solver.nconmax,
            "solver_iterations": {"mean": float(iterations.mean()), "max": float(iterations.max())},
            "njmax": njmax,
            "overflow_world_steps": overflow,
            "world_steps": rows.numel(),
        })
    return result


def collision_case(args, n, terrain_name, detector, graph):
    res = args.mesh_resolution or 128
    terrain = {
        "plane": "plane",
        "mesh": FlatMeshTerrainConfig(resolution=res),
        "mixed": MixedCollisionTerrain(mesh_resolution=res),
        "hiking": None,
    }[terrain_name]
    if terrain_name == "hiking":
        cfg = replace(AnymalHikingTrack(), num_envs=n,
                  device=args.device,
                  substeps=args.substeps,
                  collision=COLLISION[detector](),
                  graph_capture=graph)
    else:
        cfg = replace(AnymalLocoFlat(contact_observation=args.contact_observation), num_envs=n,
                  device=args.device,
                  substeps=args.substeps,
                  terrain=terrain,
                  collision=COLLISION[detector](),
                  graph_capture=graph)
    device = torch.device(args.device)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    env = StatefulEnvironment(cfg)
    env.reset()
    robot = env.scene.entities["robot"]
    mesh_worlds = n if terrain_name in ("mesh", "hiking") else 0
    if terrain_name == "mixed":
        root_x = wp.to_torch(env.state.joint_q)[robot.root_q_indices[:, 0]]
        mesh_worlds = int((root_x < env.scene.spawn_locations[0, 0] / 2).sum())
    initial = env.snapshot()
    phase = torch.arange(n * env.action_dim, device=device).reshape(n, -1)
    inputs = [
        TensorDict({"action": 0.1 * (phase + 0.17 * step).sin()}, [n])
        for step in range(16)
    ]
    time_steps(env, initial, inputs, args.warmup)
    samples = [time_steps(env, initial, inputs, args.steps) for _ in range(args.repeats)]
    step_s = median(samples)
    root_z = wp.to_torch(env.state.joint_q)[robot.root_q_indices[:, 2]]
    finite = bool(torch.isfinite(wp.to_torch(env.state.body_q)).all())
    if not finite:
        raise RuntimeError(f"Nonfinite physics state in {terrain_name}/{detector}, {n} worlds")
    case = {
        "workload": {
            "num_envs": n,
            "terrain": terrain_name,
            "mesh_resolution": res if terrain_name in ("mesh", "mixed") else None,
            "mesh_triangles": (
                2 * res * res + 10 if terrain_name in ("mesh", "mixed")
                else len(env.scene.terrain.mesh.indices) // 3 if terrain_name == "hiking" else 0
            ),
            "collision": detector,
            "collision_updates": "every physics substep",
            "custom_pairs": sum(
                collider.query_count for collider in getattr(env.collision, "terrain_colliders", ())
            ),
            "solver_backend": "mujoco",
            "solver_config": asdict(cfg.solver),
            "sim_dt": cfg.sim_dt,
            "substeps": cfg.substeps,
            "deterministic": cfg.deterministic,
            "collision_config": asdict(cfg.collision),
            "terrain_contact_stiffness": getattr(cfg.terrain, "contact_stiffness", TERRAIN_CONTACT_STIFFNESS),
            "terrain_contact_damping": getattr(cfg.terrain, "contact_damping", TERRAIN_CONTACT_DAMPING),
            "contact_observation": args.contact_observation,
            "graph_capture": graph,
            "seed": getattr(cfg.mdp, "seed", None),
            "action_pattern": "0.1 * sin(flat_action_index + 0.17 * (step % 16))",
            "warmup_steps": args.warmup,
            "steps": args.steps,
            "repeats": args.repeats,
            "reset_every_steps": 0,
        },
        "throughput": {"stateful": {
            "samples_ms_per_step": [sample * 1000 for sample in samples],
            "median_ms_per_step": step_s * 1000,
            "median_env_steps_per_second": n / step_s,
        }},
        "memory": {
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "warp_pool_peak_used_bytes": wp.get_mempool_used_mem_high(env.model.device),
        },
        "diagnostics": {
            **contact_diagnostics(env, initial, inputs, args.steps),
            "worlds_spawned_on_mesh": mesh_worlds,
            "last_trial_root_height_m": {
                "min": float(root_z.min()), "mean": float(root_z.mean()), "max": float(root_z.max()),
            },
        },
    }
    if args.profile:
        if graph:
            del env, initial
            env = StatefulEnvironment(replace(cfg, graph_capture=False))
            env.reset()
            initial = env.snapshot()
            time_steps(env, initial, inputs, args.warmup)
        profiler = StageProfiler(device)
        time_steps(env, initial, inputs, args.steps, profiler)
        stages = {}
        for name, (stream_ms, host_ms, calls) in profiler.totals().items():
            if detector == "mujoco":
                name = {"collision": "clear_forces", "solver": "solver_including_collision"}.get(name, name)
            stages[name] = {
                "calls": calls,
                "stream_ms_per_step": stream_ms / args.steps,
                "host_wall_ms_per_step": host_ms / args.steps,
            }
        case["profile"] = {"eager_stateful": stages}
    return case


def run_collision_suite(args):
    terrains = args.terrain or ("plane", "mesh", "mixed")
    detectors = args.collision or ("newton", "mujoco", "newrl")
    graphs = (False, True) if args.graph == "both" else (args.graph == "on",)
    run = {"schema_version": 1, "benchmark": "anymal-collision", "cases": []}
    # Warp's pool high-water mark is process-wide. Give each case its own CUDA
    # process so its peak cannot inherit allocations from the previous case.
    with ProcessPoolExecutor(
        max_workers=1, mp_context=get_context("spawn"), max_tasks_per_child=1,
    ) as pool:
        for n, terrain, detector, graph in product(args.num_envs, terrains, detectors, graphs):
            case = pool.submit(collision_case, args, n, terrain, detector, graph).result()
            run["cases"].append(case)
            stats = case["throughput"]["stateful"]
            memory = case["memory"]
            print(
                f"collision envs={n} terrain={terrain} detector={detector} graph={graph} "
                f"custom_pairs={case['workload']['custom_pairs']} "
                f"step_ms={stats['median_ms_per_step']:.3f} "
                f"env_steps/s={stats['median_env_steps_per_second']:.0f} "
                f"warp_pool_peak_MiB={memory['warp_pool_peak_used_bytes'] / 2**20:.1f} "
                f"torch_peak_MiB={memory['torch_peak_allocated_bytes'] / 2**20:.1f}",
                flush=True,
            )
            diagnostics = case["diagnostics"]
            if "nefc_per_world" in diagnostics:
                print(
                    f"  nefc/world mean={diagnostics['nefc_per_world']['mean']:.1f} "
                    f"max={diagnostics['nefc_per_world']['max']:.0f} (njmax={diagnostics['njmax']}) "
                    f"mj_contacts/world={diagnostics['mujoco_contacts_per_world']:.1f} (nconmax={diagnostics['nconmax']}) "
                    f"solver_iter mean={diagnostics['solver_iterations']['mean']:.1f} "
                    f"max={diagnostics['solver_iterations']['max']:.0f} "
                    f"overflow={diagnostics['overflow_world_steps']}/{diagnostics['world_steps']} "
                    f"use_bvh_rows={diagnostics['use_bvh_row_fraction']}",
                    flush=True,
                )
            for key, value in diagnostics["terrain_contacts_per_touching_shape"].items():
                print(f"  contacts {key}: mean={value['mean']:.2f} max={value['max']:.0f} n={value['samples']}", flush=True)
            for stage, timings in case.get("profile", {}).get("eager_stateful", {}).items():
                print(f"  eager {stage}={timings['stream_ms_per_step']:.3f} ms/step", flush=True)
    return run
