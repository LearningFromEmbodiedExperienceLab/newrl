---
name: tune-solver-collision
description: Choose and validate NewRL physics solver (MuJoCo Warp, Steel) and collision-detection settings for a task — contact gap, iteration counts, constraint capacity, Steel contact row gating, and collision backend. Use when a task is slow, unstable, penetrates, slips, overflows solver buffers, or when switching solver or collision mode.
---

# Tuning solver and collision parameters

This guide is for anyone, human or agent, changing physics settings in NewRL.
Physics settings change the MDP. Treat every change as a physics change
first and a speed change second: prove the dynamics still hold, then measure
throughput.

## Where the settings live

| Setting | Where | Default |
| --- | --- | --- |
| Physics step, substeps | `EnvironmentConfig.sim_dt`, `substeps` | 0.005 s × 4 |
| Solver backend | `task.solver=mujoco` / `task.solver=steel` | MuJoCo Warp |
| MuJoCo iterations | `task.solver.iterations`, `ls_iterations` | 30 / 40 |
| MuJoCo capacity | `task.solver.nconmax`, `njmax` (per world) | 80 / 100 |
| MuJoCo cap warnings | `task.solver.warn_overflow` | off |
| Steel iterations | `task.solver.iterations` | 12 |
| Steel capacity | `task.solver.articulation_constraint_max` | 256 |
| Steel friction model | `task.solver.friction=point` / `patches` | `point` |
| Contact detection gap | `task.solver.contact_gap` (per shape, m) | MuJoCo 0.01, Steel `None` (asset gaps) |
| Steel row gating | `task.solver.contact_friction_gap_max`, `contact_gap_gate`, `contact_speculative_scale` | Steel's defaults: `None`, `None`, `1.0` |
| Collision backend | `task.collision=newton` / `newrl` / `mujoco` | `mujoco` for flat legged and rough tasks; `newrl` for hiking and rounded-wheel plane tasks |
| newrl face cache | `task.collision.max_cached_faces`, `cache_skin` | see `collision.py` |

Code: `src/newrl/solver_adapters.py`, `src/newrl/collision.py`,
`src/newrl/core/env.py` (`_EnvironmentCore.__init__` applies `contact_gap`).
Background: `docs/simulation.md` ("Solvers, state, and contact sensors" and
"Contact detection gap").

## Principles

1. **The detection band is a pair property.** A shape pair reports contacts
   within the sum of both shapes' gaps, so a per-shape gap `g` gives a `2g`
   band.
2. **MuJoCo: the band is cost only.** MuJoCo creates constraint rows only
   below the contact margin, and collision refreshes every substep. Contacts
   farther out are inert but are still detected, converted and processed.
   Keep the band narrow (the 0.01 m default). Newton's 0.1 m asset default
   made mesh terrain up to 2.4× slower with identical dynamics. It does not
   need per-task tuning.
3. **Steel: the band is physics.** Every reported contact becomes rows
   (normal plus two friction rows with point friction). Speculative contacts
   limit closing to `contact_speculative_scale · φ / sim_dt` per step. Size
   the gap from speeds: the pair band must cover the largest closing
   displacement per substep, `v_close · sim_dt`, plus slack. Too narrow lets
   fast feet tunnel or penetrate. Too wide adds rows and can over-constrain
   motion near surfaces. Gate rows (`contact_friction_gap_max=0.0`,
   `contact_gap_gate`) before widening further.
4. **Iteration caps trade accuracy for speed, and they don't always save
   time.** The step costs as much as the slowest world: CUDA-graph solver
   loops run until every world converges or hits the cap. Lower caps are
   cheaper only when most worlds actually hit them.
5. **Capacity overflow changes physics.** When rows or contacts exceed
   `njmax`, `nconmax` or `articulation_constraint_max`, the solver drops
   them. With the NaN guard on, a Steel step that dropped constraints raises
   `SolverCapacityError`. Raise the capacity; never disable the guard to get
   past it. Size capacity for the worst contact configuration, e.g. a robot
   lying on the ground or a humanoid bracing on several surfaces. Joint
   limits take two rows per limited DOF in Steel; a 29-DoF G1 needs about
   190 rows standing, within the default 256.
6. **Steel friction: point creeps, patches hold.** Point friction slides
   under sustained tangential load at any iteration count (a bracing palm
   slid 12 cm in 0.8 s). Use `friction=patches` for loaded static contact
   such as grasping, carrying or climbing. Patch anchors are cleared each
   control step, so checkpoints stay complete and replay stays exact.
7. **Planners may use a cheaper model.** Checkpoints restore into an
   environment with the same scene and task but different iteration counts
   or substeps of the same backend. Validate the planner model by how well
   it ranks candidates (step 4), not by matching the executor exactly.
8. **Change one parameter at a time** and keep the reset seed, action trace,
   world count and GPU fixed between comparisons.

## Procedure

1. **State the goal and the baseline.** Faster steps? Fixing penetration,
   slip, jitter or NaNs? Switching solver? Record the current config and run
   the baseline before changing anything.
2. **Measure where time and contacts go.** Use the collision suite. It reports
   step time, contacts per touching robot shape, MuJoCo contacts, rows
   (`nefc`) and iterations per world, rows reaching `njmax`, and the newrl
   face-cache fallback rate:

   ```sh
   uv run python scripts/benchmark_environments.py --suite collision --profile \
     --terrain plane mesh hiking --collision newton newrl --num-envs 4096 \
     --output benchmark-results/<label>.json
   ```

   Check that the GPU is idle first (`nvidia-smi`). Timings from a shared GPU
   are not comparable. For a quick correctness pass use
   `--num-envs 4 --steps 10 --warmup 4 --repeats 1`. The collision suite
   currently runs MuJoCo only. Measure Steel through the state-API suite or a
   play run until the suite supports it.
3. **Diagnose from the numbers:**
   - Many contacts per foot (more than ~2 on flat ground) but few rows: the
     detection band is too wide (MuJoCo) → narrow `contact_gap`.
   - Rows at `njmax`, `SolverCapacityError`, or Newton capacity warnings →
     raise capacity. Never accept dropped constraints.
   - Mean iterations at the cap → the solver is not converging. Check the
     time step and contact stiffness before raising iterations.
   - Collision dominates on meshes → try `task.collision=newrl`. Tune
     `max_cached_faces` if the face-cache fallback rate is high.
4. **Validate physics before speed.** Compare the candidate against the
   baseline, or against a high-iteration reference of the same solver (e.g.
   Steel at 200 iterations, MuJoCo at 100):
   - Short-horizon trajectory error from identical checkpoints and actions.
     Use the stateless API to branch from saved checkpoints, since runs with
     `deterministic=False` are not bit-reproducible over long horizons.
   - Penetration depth and stance-foot slip under sustained load.
   - Open-loop holds: a statically loaded pose (standing, gripping, leaning)
     should not creep or collapse over about 1 s. Steel point friction is
     known to creep under sustained tangential load; compare with patches.
   - For planners and value targets, the rank correlation of rollout costs
     against the reference matters more than raw error.
   - Repeat at the task's real `sim_dt` and substeps. Results do not transfer
     across time steps; Steel has been seen to behave differently at
     `sim_dt ≤ 0.0067` s than at 0.01–0.02 s.
5. **Run the regression suites** (stateful/stateless parity and checkpoint
   replay must still hold, especially when the row structure changes):

   ```sh
   uv run python -m unittest discover -s tests -v
   uv run python -m unittest discover -s tests -p test_terrain_collision.py -v
   newrl play task=<Task> viewer=none steps=5 episode_steps=2 task.num_envs=4
   ```

6. **Measure throughput** with graph capture on, at the training world count,
   on the same idle GPU as the baseline.
7. **Report and record.** Give a before/after table with step time,
   contacts and rows per world, iterations and the physics checks. Update
   the defaults in `solver_adapters.py`, the task preset in `configs.py` or
   `docs/simulation.md` only with this evidence. Learning validation, i.e.
   whether policies still train, belongs to the experimenter.

## Pitfalls

- MuJoCo Warp prints a device warning for every world that hits the
  iteration cap. With low caps these prints dominate step time, so
  `warn_overflow` is off by default. Turn it on only to diagnose convergence,
  never while timing.
- Measured on the MPC G1 tasks: Steel reached reference fidelity
  (rank ≥ 0.95) at about 12 iterations with patches on climbing and about 25
  on box carrying; MuJoCo needed about 10. A cheaper planner tolerated fewer
  iterations but not a coarser time step on the carry. Recheck these for
  other tasks.
- `task.collision=mujoco` requires `task.solver=mujoco`.
- Code that reads raw Newton contacts sees the narrowed band; read solved
  forces through contact sensors instead.
- Switching `contact_friction_gap_max` between `None` and a finite value
  changes Steel's row layout and requires a new solver. It is a construction
  option, not a runtime knob.
- Rewards are never scaled by `dt`. Changing `sim_dt` or substeps changes the
  control period and thereby the task.
