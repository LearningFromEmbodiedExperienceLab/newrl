---
name: tune-sampling-mpc
description: Set up, validate and speed up a sampling-based MPC task on NewRL's stateless environment — executor and planner environments, task costs as MDP rewards, porting a scene from another simulator, planner noise and stopping, and rollout throughput. Use when building a sampling planner (MPPI, CEM, predictive sampling) on NewRL, porting an MPC example, or when such a planner fails or runs slowly.
---

# Setting up and tuning sampling-based MPC

A sampling planner rolls out many candidate action sequences from the
current state and executes the best. On NewRL that means a stateless
environment for the system being controlled, a larger one for the candidates,
and an MDP whose rewards are the planner's costs. The algorithm itself belongs
in a project (see AGENTS.md); this guide covers what makes it work and what
makes it fast. The numbers below come from three ported robokit SimMPC tasks:
a G1 carrying a box, a G1 climbing a box, and a Go2 jumping onto target
circles.

## Order of work

1. Reproduce the reference implementation's result before changing anything.
2. Port the scene and confirm the physics match (the most common failure).
3. Port the costs and the planner; confirm the task passes across seeds.
4. Then make it fast, validating each speedup against the slow result.

Do not tune planner parameters to compensate for a physics mismatch.

## 1. Structure

- **Executor**: `StatelessEnvironment` with one world per planning instance,
  at full fidelity. It is the system being controlled and the one graded.
- **Planner**: the same config with `num_envs = instances * draws`. Tile the
  executor's checkpoint into it (`sim_state[rows]`, `mdp_state[rows]`); rows
  are per world. Every scene and task setting must match, including
  perturbations, randomization and object variants. Disable perturbations and
  randomization unless the planner should average over them.
- **Scoring**: use `rollout_rewards(sim, mdp, actions, compile_mdp=True)`. It
  steps like `rollout_action_sequence` but returns only reward groups and
  `valid`. Use `rollout_action_sequence` only when you need states, for
  example to record what a plan expected.
- **Plan vs best draw**: score the refined plan on the same model as the draws
  (the planner model), not on the executor, or the comparison mixes models.
- Construct the planner with `nan_guard=False`: an exploding draw is an
  expected outcome. Give non-finite costs infinite cost and raise if all elite
  draws are non-finite. The executor keeps the NaN guard.
- Worlds never auto-reset. A draw that ends (falls) keeps simulating; mask its
  later rewards with `valid` and make ending expensive through a termination
  term or a cost.

## 2. Task as an MDP

- Keep the reference or target schedule in the task: a frame counter in
  `mdp_state` (a replay field), targets for the next frame refreshed in
  `_advance_task_state` and on restore. Rewards then score the successor
  state against the frame the action was meant to reach.
- Rewards are negative costs, per step, at their configured weights (never
  scaled by `dt`). Reproduce the reference's cost exactly: whether an error is
  a norm or a squared sum, and which terms are summed, changes the optimizer.
  Weight the last horizon step separately if the reference does.
- Reward terms must be pure and free of host synchronization. Build index and
  offset tensors once in `_initialize`; converting a Python list or tuple to a
  tensor in `__call__` synchronizes twice per step (it cost a 2048-world
  rollout about 0.7 ms per step). Check with
  `torch.cuda.set_sync_debug_mode("warn")` around one rollout.
- Body-fixed points (feet, palms, sites) are body pose plus rotated offset;
  read `body_pose_w` and declare it in `physical_fields`.
- Scripts that use project presets, robots or asset recipes must call
  `newrl.projects.load_projects()` first.

## 3. Porting a scene: match the physics first

The reference's know-how usually lives in its scene, not its planner. The
Go2 jump passed 1 of 6 seeds with Menagerie's model and an unchanged
planner, and 6 of 6 once the scene matched robokit's. Most of that came from
joint damping: Menagerie's 2.0 left the legs too slow to land in time, while
robokit uses 0.65.

1. **Start from the same model file.** Menagerie ships variants (`go2.xml`,
   `go2_mjx.xml`) with different damping, friction, contacts and foot sizes.
2. **Apply the reference's edits in the asset recipe**, as an assetx
   `Transform` on the spec, and rebuild the cooked bundle
   (`newrl assets rebuild <name>`). Recipe changes do not invalidate cooked
   bundles on their own.
3. **Diff the compiled models numerically.** Compile the reference scene and
   compare it with the model NewRL hands the solver,
   `env._solver.solver.mj_model`: options (time step, iterations, cone,
   integrator, Euler damping), per-DoF damping, armature and friction loss,
   actuator gains and bias, body masses, and for each colliding geom its type,
   size, contact bits, condim, priority, friction, solref, solimp and margin.
4. **Map what NewRL owns through config, not the asset:**
   - Servo gains and damping: `ActuatorGroup(stiffness, damping,
     viscous_damping, friction)`. `viscous_damping=None` keeps the asset's
     passive damping, which then adds to the servo's.
   - Explicit damping (MuJoCo Euler with Euler damping disabled): put it in
     the servo (`damping`) and zero the passive damping. Euler integrates
     the actuator velocity term explicitly; NewRL cannot disable Euler
     damping.
   - Floor contact: legged `RobotConfig`s that use `legged_foot_contact` set
     raw MuJoCo `solref`/`solimp` (priority beats terrain). `ke`/`kd` then do
     not drive standing contact. Otherwise Newton turns `(ke, kd)` into
     `solref = (2/kd, kd / (2 sqrt(ke)))`. MuJoCo's default `(0.02, 1)` is
     `PlaneTerrainConfig(contact_stiffness=2500, contact_damping=100)`.
     See `newrl.assets.robots.config` and `docs/simulation.md`.
   - Contact detection like MuJoCo's own: `MujocoCollisionConfig()`.
   - Solver options: `MujocoSimConfig(cone, integrator, iterations,
     ls_iterations, impratio)`.
5. **Confirm with an identical action trace.** Drive the reference scene and
   the NewRL environment with the same joint targets from the same state and
   compare base positions. Matched scenes agree to float precision through
   the first contact events and then drift slowly (Go2: 0.0 cm over 0.5 s,
   1 cm at 1 s). Then ablate: revert one setting at a time to learn which
   ones matter.

Check that the reference's pass criterion reads the same quantities. A
landing check that counts a foot as down within 34 mm passed a 22 mm foot
sphere hovering 1 cm above the floor.

## 4. Realistic actuators

Reference scenes often use very stiff servos (the robokit G1: stiffness 500,
armature 1, no torque limit). With realistic gains, small target offsets give
small torques, so the robot sags under gravity and loads and the planner
cannot reach the needed offsets.

- **Gravity feedforward.** Add holding torque divided by stiffness to the
  reference targets, from inverse dynamics on the reference. For supported
  joints (legs in stance) compute it with the stance contact; for the waist it
  can exceed 1 rad of offset and hurt, so check each joint group. On the G1
  carry, leg feedforward plus scaled noise turned 0 of 1 passes into 4 of 4.
- **Noise in torque units.** Floor each joint's knot noise at
  `torque_std / stiffness`, so soft joints explore enough. Alternatively,
  scale the noise to each joint's target range, as DIAL-MPC does.

## 5. Planner settings

- **Knots and horizon.** Use knots every 0.1 s over a 0.4–0.8 s horizon.
  Execute the first 0.02–0.1 s, then shift the knots. Hold the first knot
  unless the reference draws it.
- **Bounds.** Clamp targets to joint or servo ranges. Clamping each draw's
  knots (and folding the clamp into its noise) keeps the mean and the refit
  spread inside the range.
- **Stopping.** An absolute improvement threshold is scale-dependent: with
  costs of 1–3 a threshold of 0.01 stopped after one or two iterations. Use a
  threshold relative to the plan's cost, or a minimum number of iterations.
- **Elites.** Use the elite cost spread as temperature, the weighted mean
  over elites only, a refit spread with decay, and fallback to the best draw
  when the refined plan scores much worse. Port the reference's values
  verbatim before changing any.
- **Seeds.** Margins are often thin. Evaluate at least six seeds and report
  the pass count and the spread, not one run. Runs with
  `deterministic=False` are not bit-reproducible. Use `deterministic=True`
  when comparing two code paths for exactness.

## 6. Speed

Profile one planner rollout with `StageProfiler`, at the planner's real world
count and horizon. Use an idle GPU.

- **Physics-bound** (G1 tasks, about 4–10 ms per step at 2048 worlds):
  - Reduce substeps or solver iterations in the planner model only. Keep the
    executor at full fidelity (split settings; checkpoints restore across
    iteration counts and substeps of one backend).
  - Validate the cheaper model by how it ranks draws against a converged
    reference from the run's own checkpoints: Spearman correlation and
    top-20% overlap. Aim for about 0.95 or better.
  - Measured: MuJoCo at 5 iterations ranked at 0.86, at 10 at 0.99. The carry
    tolerated fewer iterations but not a coarser time step; the climb
    tolerated both and halved plan time.
- **Task-bound** (cheap physics, e.g. the Go2 at 0.29 ms of physics per
  step): the reward terms' small kernels dominate. `compile_mdp=True` fused
  110 kernels per step and took the step from 1.01 ms to 0.32 ms. The Go2
  then planned at 0.09 s per plan, matching robokit's CUDA-graph
  implementation.
- **MuJoCo with low iteration caps**: keep `warn_overflow` off (the default).
  Per-world device prints made 5/10 iterations 2× slower than 30/40.
- **Steel**: use `friction="patches"` for loaded static contact (carrying,
  bracing); point friction creeps. Raise `articulation_constraint_max` until
  no `SolverCapacityError`. At matched fidelity, Steel was slower than MuJoCo
  on these tasks. See the solver tuning skill.
- **Fill the GPU first.** A 2047-world climb step cost only twice a
  1-world step (1.53 vs 0.77 ms), so add draws before iterations. Compare
  timings only on the same idle GPU.

## 7. Inspecting runs

- Save executed actions and executor checkpoints every few steps. Branching
  from saved checkpoints is the only exact way to study a run, because
  open-loop replay drifts after about 100 steps.
- Record what each plan expected, with one extra `rollout_action_sequence` of
  the chosen plan that requests `body_pose_w`. View it in the browser viewer
  as ghosts over the executed motion. The plan's prediction should match
  execution over the executed steps; growing error further out shows how far
  ahead the model is trusted.
- When a seed fails, find the failing step and quantity (which foot, which
  frame) before changing parameters.
