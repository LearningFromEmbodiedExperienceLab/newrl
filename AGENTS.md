# NewRL development guide

NewRL is a batched robot-learning environment built on Newton, MuJoCo Warp,
and PyTorch. Newton builds and replicates the scene and provides entity I/O.
The locomotion tasks use velocity tracking. The on-policy learners are Gaussian
PPO and GenPO++.

Start with the [code map](docs/architecture.md) to find which file owns what.
Update it when you move a module or change the training or step path.

## Experiment monitor

Training writes `run.json`, `metrics.jsonl`, `heartbeat.json` and `notes.json`
beside the checkpoints. Use this local monitor to inspect runs. Trackio still
logs by default; set `logger.trackio=false` to write only the monitor files.
`logger.enabled=false` disables both. Label a run with `logger.campaign`,
`logger.group`, `logger.tags` and `logger.name`.

Start the dashboard on the training host with `uv run newrl monitor serve`.
It binds `127.0.0.1:8765`. If that dashboard is already running, `serve`
reports the URL and restarts it. Over SSH, tunnel that one port. **Watch** is
proxied at `/watch/<run_id>/`.

Query and annotate runs without the UI:

```sh
uv run newrl monitor list --json
uv run newrl monitor show abcd1234
uv run newrl monitor metrics abcd1234 --keys learning/return,eval_ema/success_rate
uv run newrl monitor storage
uv run newrl monitor tag abcd1234 seed-3 c51
uv run newrl monitor note abcd1234 "stopped after 0% eval" --author agent
uv run newrl monitor campaign jump-v3 --title "Two-foot rhythm" --conclusion "0% at 10k"
uv run newrl monitor delete abcd1234 --yes
```

The dashboard reads files that already exist. Evaluation scores and videos
appear on a run only after `newrl eval` writes
`outputs_train/<task>/evaluations/<run>/`. Notes, tags and campaigns are
written only when they are saved in the UI or with `monitor note`, `tag` or
`campaign`. Do not delete a live or stalled run; stop training first.
See [training](docs/training.md#monitor) for the dashboard controls.

## Compatibility

- Do not keep compatibility or legacy code. Update callers and stored formats
  to the current API instead of adding aliases, wrappers, deprecated paths, or
  fallback behavior for old interfaces.

## Python style

- Mark a method with `@override` (`from typing import override`) when it
  overrides a superclass method or implements a member of a Protocol the class
  inherits. Place `@override` immediately above `def`, after `@property`,
  `@classmethod`, `@staticmethod`, or other decorators. Do not mark
  `__init__`, `__new__`, `__init_subclass__`, or `__post_init__`. Do not put
  `@override` on methods that do not override.

## Algorithm implementation

- Prefer simple, self-contained implementations. Keep each algorithm, its
  configuration, and its algorithm-specific update logic together in one file.
- Keep learners and their configs independent. Do not add a learner base class
  or mixin, and do not share, inherit or generate config fields.
- Share what off-policy learners have in common as objects the learner owns, from
  `algos/common/`: `critics.py`, `actor_loss.py`, `reward_units.py` and
  `experience.py` (replay, priors, hindsight and collection). The learner passes
  its config fields in explicitly and registers any normalizers itself, which
  keeps checkpoint keys flat. Critic targets beyond one Bellman backup, update
  steps and `train_op` stay in the learner's file.
- Give each on-policy config a stable `algo_id` and a `build(env)` method.
  Register its preset under `algo` and import its module from `newrl.algos`.
- Keep single-use logic at its call site. Extract a method when it gives a
  substantial operation a clear boundary or makes that operation independently
  testable.

## Research projects

- Keep project dependencies and package sources in the project repository.
  Resolve them in that project's environment and keep `uv.lock` out of
  version control so machines can use different package indexes.
- Register project presets through a `newrl.projects` entry point with a
  `register(store, project)` callback. Use the project name as the preset
  namespace, such as `task=foo_project:AnymalLocoFlat`.
- Projects own custom training and playback scripts. Use NewRL's built-in
  commands when they fit the experiment.

## Off-policy prior safeguards

- Prior resets are essential for RLPD experiments that rely on checkpointed demonstrations. Do not disable `prior_reset_probability` to work around an incompatible archive. Rebuild the prior checkpoints with the current simulator and sensor schema instead.
- If a training run shows no meaningful learning for a sustained period, terminate it and diagnose the task or reward path. Do not wait for the full schedule by default.

## Visual task validation

When the model is a smart coding model (Astra, Opus or Sonnet, not Terra or
Haiku), visually examine at least one successful and one failed rollout of
every newly implemented task before trusting its numerical results. Inspect
the actual behavior, not only the metrics, and record any behavioral mismatch
before drawing conclusions. After the task's behavior has been established,
subsequent experiments may rely on numerical evaluation unless the task or
policy changes materially.

## Robot assets and factories

- Register every robot as an importable, zero-argument factory returning a
  fresh `RobotConfig` in the `robot` group. Core factories live in
  `newrl.assets.robots`. Project factories use the project entry point and namespace.
- Keep asset acquisition lazy. Projects own their asset sources and may ship
  prepared USD files, fetch assets, or use assetx. Register assetx recipes
  in the `asset` group and use namespaced asset names for project recipes.
  Reuse complete cooked bundles and rebuild explicitly when recipes change.
- Check asset and robot discovery, config serialization, USD import and a
  short rollout when adding a robot. Follow the [robot contribution guide](docs/robots.md).

## Environment lifecycle

**The environment never auto-resets.** The outer loop consumes terminal
transitions and explicitly resets the selected worlds. A step always returns
the true successor observation, including on termination or truncation; any
requested physical snapshot describes that same successor. Preserve the physics and MDP state of unselected worlds during
a partial reset.

- `StatefulEnvironment.step_(step_inputs)` accepts a TensorDict containing the
  action, attaches the true successor under `next` in place, and advances the
  environment's internal physics and MDP state. Use this API for play and
  ordinary rollout collection. Call `reset()` before the first step and
  `reset(env_ids)` to reset selected worlds.
- `StatelessEnvironment.step(sim_state, mdp_state, sim_inputs)` returns
  `(next_sim_state, next_mdp_state, transition)`. The simulator checkpoint
  includes joint coordinates, persistent solver buffers, and action-component
  state. Body pose and twist are rebuilt by forward kinematics on restore, so
  each `step` repeats that pass. Prefer `rollout_policy` or
  `rollout_action_sequence` for more than one step, and `rollout_rewards`
  when only rewards and validity are needed, as in sampling planners. Follow
  the [sampling MPC skill](skills/tune-sampling-mpc/SKILL.md) when building
  or tuning a sampling planner. The optional
  `physical_state` in the transition is a physical snapshot. Use the explicit
  simulator checkpoint for branching or replay. A partial stateless reset
  requires both prior checkpoints and `env_ids`.
- Keep both APIs on the shared transition implementation in
  [env.py](src/newrl/core/env.py). Preserve ordering between Torch and Warp when
  using shared GPU buffers. CUDA graph capture covers the physics
  loop and is on by default (`task.graph_capture`). Preserve both starting-buffer cases for odd substep counts.

## Transition schema and training

Both environment step APIs accept a TensorDict of simulator inputs containing
`action` with shape `[num_envs, action_dim]`. A task whose commands are its
control input, such as a downstream task driving a frozen controller, lists them
in `MDP.command_fields`; an optional `command/<field>` input overwrites those
MDP state fields before the step, so the action components and rewards see the
written command and checkpoints replay it. Other fields, and every field of a
task that samples its own commands, are rejected. The MDP declares ordered action
components in `mdp.actions`. The scene binds their joint targets before solver
construction, and the environment writes the targets. Use the bound layout
for action size, channel order, previous-action observations, and symmetry.
The step output contains the true successor
observation, MDP outputs, optional physical snapshot, reward and ending flags.
Implement action interfaces through the `ActionConfig` and `Action` ABCs.
Use separate action classes for different command semantics. Joints outside
the policy use `CommandedJointPosition`, which writes a decision-time MDP
command field to their targets each control step.

The shared collector in [rollout.py](src/newrl/algos/rollout.py) assembles a
TensorDict with batch size `[num_envs]` for each real transition.

```text
observation/<group>             decision-time observation
mdp_state/<field>               decision-time MDP output
physical_state/<entity>/<field> optional decision-time physical snapshot
action                          action applied to the simulator
<learner fields>                data produced by act()
next/
    observation/<group>         true successor observation
    mdp_state/<field>            successor MDP output
    physical_state/<entity>/<field>
                                optional true successor physical snapshot
    reward/<group>               reward for the action
    metrics/<name>              diagnostic scalars, never trained on
    terminated                  terminal flag
    truncated                   truncation flag
    done                        terminated | truncated
    termination_terms/<name>    individual termination flags
    truncation_terms/<name>     individual truncation flags
```

- `act(decision)` adds action and learner-specific data at the root.
  The collector passes the resulting TensorDict to `step_`, which attaches
  its output at `next`, and calls `record(transition)` before
  any reset. Reset observations replace only the selected worlds in the
  carry for the following decision. Learner-owned successor fields carry
  forward and are zeroed for reset worlds.
- A learner that carries its own state across decisions, such as a recurrent
  module, keeps that state in the carry rather than inside the module. `act`
  reads the decision-time state from the root and writes the successor state
  under `next`, which `step_` merges with the environment's own outputs. The
  learner implements `reset(carry)` to fill that state for every world of an
  environment reset observation; the collector, the trainer, and the play
  loops apply it through `learner_reset` and copy only the worlds they reset.
  A learner without the hook keeps the zeroing default. Nothing about a run's
  worlds then lives in the module, so it needs no world count to build and
  the same code path serves collection, play, and evaluation.
  The one exception is exploration noise that no replay, checkpoint, or later
  decision depends on, such as the colored noise in
  [noise.py](src/newrl/algos/common/noise.py). It lives in the learner, is
  sized at build by the world count, needs no reset signal, and never enters
  the carry or replay. It advances once per environment step, so call `act`
  stochastically once per step. Keep it a static-shape tensor computation,
  because the trainer compiles `act` with `fullgraph=True`.
- A learner may publish viewer-only quantities under the reserved
  `visualization` root key in `act` and declare the markers that read them
  from `visualizations()`. The playback adapter collects those terms next to
  the task, sensor, and perturbation markers and receives the latest decision
  through `set_inputs`. Keep these values out of learner storage and out of
  the environment, which owns only physics and MDP state.
- `record(transition)` writes directly into learner-owned storage. The
  collector accumulates episode statistics from each transition. On-policy
  learners reuse persistent rollout storage across updates.
  Retain `mdp_state.episode_step` from decision time and reward groups and
  ending flags under `next`. Episode length is the decision-time count plus
  one at an ending transition.
- PPO, PPO SymAug and GenPO retain the normalized actor input as
  `policy_observation`, the behavior action log probability as
  `action_log_prob`, the critic input at `critic_observation`, and collection-time critic values
  at `value` and `("next", "value")`. Recompute cached values after resets
  and at each rollout boundary. Extra algorithm-specific inputs, such
  as flow history or normalized mirrored observations, remain at the root.
  Use `next.terminated` to mask value bootstrapping and `next.done` to
  stop the advantage trace.
- SuperMimic encodes physical snapshots into `state` and
  `("next", "state")`, and copies these, decision-time replay MDP state,
  action, summed reward and ending flags into persistent replay storage.
- The shared trainer uses `collect(env, carry)` and
  `train_op()` for all learners. Collection returns `(carry, stats)`, with
  global frame count and episode metrics. A learner may implement
  `warmup(env, carry)` with the same return convention. Warmup frames
  and episode statistics count toward training totals. SuperMimic performs
  world-model and imagined actor/critic updates inside `train_op`.

- Non-finite values fail fast. With the NaN guard enabled (the trainer's
  `nan_guard`, on by default), the environment checks its action input and
  outputs, the collector checks each policy output, and the trainer checks
  metrics and learner state after each update. During training the collector
  defers its checks through `PendingChecks` and settles them before returning,
  so no update sees a bad value. Tensors handed to a deferred check must not be
  overwritten afterwards; clone views of live simulator buffers. Never sanitize,
  mask, or skip non-finite values to keep training going.

## Scene, terrain, and task

- Keep environment, scene, learner, asset, sensor, mechanism, solver, terrain,
  and visualization contracts in `newrl.core`. Put concrete implementations
  in their domain packages and register presets outside core.
- Keep MDP contracts and lifecycle machinery in `newrl.core.mdp`, reusable
  components in `newrl.mdp`, and task-specific MDPs and terms in `newrl.tasks`.
  Import `newrl.tasks.presets` to register the built-in task factories.
- A task factory may use one private configuration template defined in the
  same file. Do not build a preset from another preset or chain templates.
  Share behavior and asset definitions, and keep experiment settings local.
- Declare disturbances in `mdp.perturbations`. The environment binds the
  selected MDP's sources and owns their physics execution and checkpoints.

- Unlike mjlab or Isaac Lab, NewRL never scales rewards by `dt`. Environment
  presets and MDP reward terms apply their configured weights directly, without
  timestep scaling. Any reward scaling is the algorithm or trainer's
  responsibility, for example scaling by the effective horizon.
- Register task presets as config factories (`cs.store(..., factory=True)`),
  constructing fresh configs on selection. Built-in task factories accept
  `history=K`, e.g. `task=G1LocoFlat(history=4)`. K=1 preserves single-frame
  terms; larger K wraps existing joint-position/velocity observations only.
- Define task presets in [tasks](src/newrl/tasks), environment configuration in
  [configs.py](src/newrl/core/configs.py), robot
  asset and actuator settings in [robot families](src/newrl/assets/robots/), and
  terrain geometry in [terrains](src/newrl/terrains). The scene builds
  a template world and replicates it with Newton.
- Plane terrain is the default. Mesh terrain accepts a Newton mesh, a mesh
  file, or a mesh factory. The flat slab shares its geometry generator
  with the collision benchmark. Optional spawn locations are world-space
  ground anchors shared by the replicated worlds.
- Generated terrain builds one static tile grid and returns its spawn anchors
  during scene construction. Use native heightfields for sampled roughness
  and boxes for flat slabs and stairs. Terrain generation uses its own seed,
  while world resets sample the anchors through the MDP's per-world RNG.
- Task resets use `MDP.prepare_reset(mdp_state, ids)` to sample task state and
  poses, then `MDP.finalize_reset(physical_state, mdp_state, ids)` after the
  environment applies poses, resets solver/sensors, and rebuilds FK. Finalization
  initializes physical history without RNG sampling or physics mutation. Both
  stages return new state and preserve unselected worlds. Reset observations
  use the same physical snapshot as finalization.
- The MDP samples task state and optional reset poses. The environment
  applies the sampled poses, clears solver history, and rebuilds
  kinematics. `VelocityMDP` owns pose noise, spawn sampling, command
  scheduling, and their per-world RNG state. Carry these values in
  `mdp_state` so partial resets and replay preserve the RNG streams.
- `History(term, steps=K)` observation wrappers store K physical samples,
  including current, oldest first, in explicit `mdp_state` replay fields.
  Finalize reset by repeating the spawned sample; append successor samples once
  per control step before observations. Reads never mutate history. Preserve
  partial-reset isolation and imagination gradients. Wrapping MDP-dependent,
  nested, or spatial history readers is unsupported.
- Metric terms (`MDP.metrics`, [metrics.py](src/newrl/mdp/metrics.py)) are
  diagnostics scored exactly where rewards are, so any reward term is also a
  metric term and reports the same value. Nothing trains on them: learners keep
  `("next", "metrics")` out of their storage, and the collector averages each
  one per frame into `train/metrics/<name>`. `MDP.step(observe=False)` omits
  them, so sampling planners do not pay for them.
- Action components clamp the policy action. Rewards read the executed action at
  `mdp_state["action"]`, which also enters the action history, and the policy's
  own at `mdp_state["commanded_action"]`. Replay stores the policy's own action:
  the clamp is part of the environment. Penalize clipping with `ActionClip`,
  whose cost per channel stays below its weight for any action.
- Evaluate rewards against the command used to choose the action. Apply
  command changes after scoring and before building the next observation.
  The scene supplies projected gravity when requested by the physical read plan.
- `MDP.step(successor_physical_state, mdp_state, action)` owns task transitions
  and returns `(next_mdp_state, transition)` without mutating its inputs. Its
  shared implementation scores decision-time goals/history, advances counters,
  task memory and history, then evaluates successor endings and observations.
  Tasks customize `_advance_task_state` instead of reimplementing assembly.
  `compute_observation`, `compute_reward`, `compute_termination`, and
  `compute_truncation` are pure evaluations: never mutate state or sample RNG.
  Terms needing physical history declare `state_history` readers; the MDP
  initializes and selectively resets that history, updates it after scoring,
  and includes it in replay state. Preserve gradients through imagined history.
- Term interfaces live in [terms.py](src/newrl/core/mdp/terms.py). Resolve scene
  indices once in `_initialize(scene)`. Terms with `frame="anchor"` read the gravity-aligned
  anchor an anchoring MDP keeps in `mdp_state["anchor_pose"]` (x, y, z, yaw; see
  [anchor.py](src/newrl/mdp/anchor.py)). Observation `shape` excludes the world dimension
  and is available after scene binding for scene-dependent terms. All batched
  scalar tensor fields have shape `[*batch, 1]`, including episode steps,
  individual rewards, episode-end flags, and task state such as RNG counters.
  Episode-end flags are boolean. Indices and other unbatched or intermediate
  tensors follow their own API requirements.
  Reward terms declare `bounds`: a `RewardBounds` with the weighted extremes of
  one payment, the payments allowed per episode (`max_payments`) and the fewest
  steps between them (`min_interval`), or a `PotentialBounds` for discounted
  potential differences. The upper bound must be finite once bound to the
  scene. Declare a one-time or spaced payment as such: learners derive their
  value supports from `RewardGroup.discounted_bounds(gamma)`, and a dense
  declaration makes them up to `1 / (1 - gamma)` times too wide. The critic must
  observe whatever decides the remaining payments. Keep large one-time rewards
  in their own group, since group bounds add up. With the NaN guard enabled,
  `StatefulEnvironment` raises when a term pays more, or more often, than it
  declares. Reward groups concatenate their terms into one vector per group. An
  observation group is either all vector terms, flattened and concatenated
  into one vector, or all spatial terms (`spatial = True`, shape `[C, H, W]`,
  shared H, W and dtype) concatenated along channels; mixing them raises.
  Spatial terms reflect only their last (width) dimension and use compact
  dtypes (FP16 heights and depth, uint8 RGB). Name spatial groups `extero` by
  convention. Step outputs expose reward groups at `("reward", group_name)`.
  PPO sums the reward columns across groups before computing advantages.
- Built-in flat legged and generated rough-terrain tasks default to MuJoCo collision.
  Hiking and rounded-wheel plane tasks use NewRL collision. Custom environment
  configs default to Newton's `CollisionPipeline`.
  `task.collision=mujoco` uses MuJoCo Warp's built-in detector and requires the
  MuJoCo solver. `task.collision=newrl` routes supported primitive–terrain mesh
  pairs and rounded-wheel–infinite-plane pairs to the custom collider and delegates the remaining pairs to Newton.
  Every mode refreshes contacts on each physics substep. Compare modes with
  the collision sweep in [benchmark_environments.py](scripts/benchmark_environments.py).
  Solver and timing defaults are configured in `EnvironmentConfig`. MuJoCo Warp
  is the default backend; Steel uses augmented drives and, by default, point
  friction. Its optional friction patches persist across control steps and
  store their anchors in per-world checkpoints. Its actuator torque is
  reconstructed from the final substep's implicit drive dynamics.
  `EnvironmentConfig.solver` is a backend-specific solver config; choose a
  registered config with `task.solver=mujoco` or `task.solver=steel`. Its
  `contact_gap` sets every shape's detection gap. MuJoCo defaults to a narrow
  0.01 m because contacts beyond the margin are inert; Steel keeps asset gaps
  for its speculative rows. Follow the
  [solver and collision tuning skill](skills/tune-solver-collision/SKILL.md)
  when changing solver, gap, capacity, or collision settings.
  Legged robot contact (condim, priority, raw MuJoCo solref/solimp vs Newton
  ke/kd, Steel differences) is documented on `RobotConfig` /
  `legged_foot_contact` and in [simulation.md](docs/simulation.md)
  ("Contact material"). Tune sink with solref/solimp, not
  `contact_stiffness`/`contact_damping`, when `legged_foot_contact` is used.
- Terrain contact sensors bind named robot bodies and terrain shape IDs at
  initialization and read solved forces on every physics substep. Sensor
  fields aggregate over the control step: `force_w` is the net force in
  newtons averaged over substeps (impulse per control period), `loaded`
  is set when the force exceeded the configured threshold on any substep,
  `first_contact` is true on an unloaded-to-loaded transition, and
  `impact_force_w` is the unweighted force on those transition substeps only.
  Reset clears selected sensor rows. Stateless checkpoints preserve reduced
  forces for unselected worlds without storing raw contact rows.
  Optional first-contact, air-and-contact-time, and touchdown-pose tracking
  samples every physics substep. Sensor history and control-step events are part of
  the simulator checkpoint and are reset only for selected worlds.

## Validation and benchmarking

### OptiX camera compatibility

On Linux x86-64, use `scripts/optix.sh -m unittest tests.test_optix_camera -v`
for camera tests and `scripts/optix.sh -m newrl.cli` for OptiX training or play.
The launcher selects Warp 1.19.0+cu12 and isolates its kernel cache. Keep
CUDA 12 and CUDA 13 Warp caches separate.

On 2026-12-23 with driver 590.48.01, pyoptix 9.1.5 and warp-optix 0.4.0,
the CUDA 13.4 wheels of Warp 1.19.0 and 1.20.1 both failed fresh compilation
of `tests.test_optix_camera.OptixTests.test_surface`. OptiX rejected the PTX
for `_optix_hitobject_traverse` (expected float, got i32). The same test
passed with Warp 1.19.0+cu12. After driver or compiler upgrades, retest with
fresh `WARP_CACHE_PATH` and `OPTIX_CACHE_PATH` directories before retiring
the workaround.

### Regression tests

Run the environment regression suite and the terrain collision tests after
changing the relevant paths. The CUDA suite covers stateful and
stateless parity, checkpoint replay, selective resets, and mesh spawn replay.

```sh
uv run python -m unittest discover -s tests -v
uv run python -m unittest discover -s tests -p test_terrain_collision.py -v
newrl play task=AnymalLocoFlat viewer=none steps=5 episode_steps=2 task.num_envs=4
```

See the [benchmark guide](benchmarks/README.md) for throughput and stage
profiling commands. Compare revisions on the same runner and workload.
Keep local histories in the ignored `benchmark-results/` directory and add
only selected shareable references under `benchmarks/reference/`. Use
anonymous labels such as `runner-01`. Benchmark exports must omit usernames,
hostnames, local paths, device identifiers, and environment variables.

MDP terms may declare `physical_fields` as a set of `(entity, field)` pairs.
The bound MDP unions these requirements across observation, reward, and episode-end
terms. Terms without a declaration retain a full scene snapshot.
`Scene._initialize` combines the MDP requirements with
`output_physical_fields` and initializes the sensors needed for those reads.
Training discards observation groups the learner does not declare. A learner
with an auxiliary module, such as a supervised estimator, declares that
module's input and target groups in `extra_obs_keys` on its config.
`output_physical_fields` controls which physical fields appear in outputs;
`output_mdp_fields` requests additional MDP fields. Outputs always include
`mdp_state.episode_step`, with shape `[num_envs, 1]`, describing the returned
observation: zero on reset and the successor count on step. Output snapshots
own their storage and remain valid after later steps and partial resets.

Articulated fixtures such as the procedural `door` and `drawer` are robots
without action channels. Joint-space behavior beyond drives (latches, snaps)
is a mechanism declared in `RobotConfig.mechanisms` (see
[mechanisms.py](src/newrl/mechanisms.py)): its per-world state is in the
simulator checkpoint, it adds forces to `Control.joint_f` in the captured
substep loop (mechanisms on one joint sum), and it publishes readings as its
robot's physical fields.

Passive objects use `EnvironmentConfig.objects`. Bind physical fields and
contact sensors through named scene entities. Use `scene.actions` for the
bound policy action layout. Object variants preserve
ordered body and joint topology across worlds. See the
[simulation guide](docs/simulation.md#passive-objects-and-per-world-variants)
for the backend-specific geometry constraints and replay contract.
