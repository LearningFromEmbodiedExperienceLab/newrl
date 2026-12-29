# Simulation and task design

## Package layout

Import `EnvironmentConfig` from `newrl.core.configs`, the stateful and stateless
environments from `newrl.core.env`, and scene entities from `newrl.core.scene`.
The contracts in `newrl.core.mdp` define the task lifecycle. Reusable actions,
perturbations and terms live in `newrl.mdp`. Task-specific terms and factories
live in `newrl.tasks`. Keep each configuration template private to its file.
Register a factory directly to expose it under a project namespace.

Sensor, terrain, robot and object contracts live in `newrl.core.sensors`,
`newrl.core.terrain`, `newrl.core.robots` and `newrl.core.objects`.
Import concrete sensors, terrain generators and asset factories from
`newrl.sensors`, `newrl.terrains` and `newrl.assets`. Learner protocols and
collection results live in `newrl.core.learners`.


## Solvers, state, and contact sensors

The environment defaults to Newton's MuJoCo Warp solver. Set
`replace(AnymalLocoFlat(), solver=SteelSimConfig(), collision=NewtonCollisionConfig())` to use Newton's Steel solver, or
run `newrl play task=AnymalLocoFlat task.solver=steel task.collision=newton`. Steel uses augmented
position drives and by default updates its mass matrix each physics step. Its iteration
count and per-articulation constraint capacity are configurable with
`iterations` and `articulation_constraint_max` in `SteelSimConfig`. A step that
exceeds the capacity drops constraints; with the NaN guard on, the environment
raises `SolverCapacityError` after that step. Joint limits use two rows per
limited DOF on every step, so the default of 256 covers the 29-DoF G1 standing or
walking (about 190 rows); humanoids bracing on several surfaces can need more.

`SteelSimConfig.friction` selects the friction model. `"point"` (the default)
solves two tangent rows per contact and creeps under sustained tangential load,
such as hands bracing on a box. `"patches"` uses Steel's persistent friction
patches, which hold static friction. Anchors survive control steps. Explicit checkpoints
pack the active anchors and previous poses by world. A selective reset clears
the selected worlds' anchors. This uses Newton 1.9's private patch storage,
so run the branch replay tests when upgrading Newton. A checkpoint raises
if a world exceeds 128 live anchors or the combined contact buffer is exceeded.

For Steel tuning, use `task.solver.articulation_constraint_max=null` to let
Newton estimate capacity. For A2 parkour use 512 rows and keep the capacity
guard enabled. The guard checks global and per-world overflow flags and
queries Steel for the specific cause on failure.

- `reuse_kinematics=true` requests cached kinematics within a control step.
  Newton can decline this optimization for unsupported models.
- `update_mass_matrix_interval=2` or `4` amortizes factorization within a
  control step. The first substep always recomputes it.
- `contact_warmstart=true` uses Newton's latest contact matching with
  `newton` or `box_bvh` collision. Impulses carry across physics substeps.
  Warm starts and mass intervals above one both reset solver history
  at each decision, so they cannot be combined with persistent patches.
- `nesterov_momentum=true` requests Newton's accelerated CUDA sweep.
- To reproduce the short quadruped training comparison, use
  `task.solver=steel task.solver.iterations=8 task.solver.articulation_constraint_max=512 task.solver.contact_friction_gap_max=0.01`.
  This retains speculative normal contacts across the asset detection band
  and gates friction by the separation of the pair. Check policy quality on
  the target task before adopting these settings.

- `overlap_collision=true` detects contacts on a second CUDA stream while the
  solver computes the unconstrained motion. The trajectory is unchanged. It
  cannot be combined with `contact_warmstart` or persistent patches.

`task.solver=steel_light` is a preset for legged locomotion throughput: 4 iterations,
a mass matrix every second substep, 512 constraint rows, `contact_gap=0.015`,
`contact_friction_gap_max=0.02` and overlapped collision. It needs a collision
backend other than `mujoco`. It is the default for the rough-terrain, Parkour, Diverse and
Routes tasks of ANYmal, A2, AS2 and Spot where they exist. Other tasks default to MuJoCo.
Steel's cost grows quickly with joints and contacts, so the preset does not suit humanoids.
Use `task.solver=mujoco task.collision=mujoco` to train a quadruped task in MuJoCo, or
`task.solver=mujoco` alone to keep the task's collision backend.

MuJoCo Warp prints a device warning for every world that reaches the solver or
linesearch iteration cap. With low caps nearly every world does so each
substep, and the prints dominate the step time, so `MujocoSimConfig` disables
them unless `warn_overflow=True`.

When joint torque is requested, the Steel backend reconstructs the actuator
force from the final physics substep. It includes the implicit drive correction;
Steel clamps the explicit drive component before that correction, so the final
force can exceed the configured effort limit. It excludes passive damping and
constraint forces. MuJoCo and Steel have different dynamics and contact models;
their trajectories and actuator forces need not match.

Stateful `reset()` returns observations and a projected `mdp_state`
containing `episode_step` (shape `[num_envs, 1]`) by default. `step_()` attaches
those successor fields, rewards, and episode-end flags under `next` in the
input TensorDict. The count belongs to the returned observation:
it is zero after reset and advances even on a terminal step. Reset explicitly
after consuming a terminal transition. Use `output_mdp_fields` and
`output_physical_fields` in the environment configuration to include additional
snapshots. The internal physical read plan also includes fields required by MDP
terms. The stateless API additionally returns complete simulator and MDP
checkpoints for replay or branching.

### Captured partial resets

Built-in task presets enable `task.reset_graph=true` with physics
graph capture. Stateful `reset(env_ids)` still accepts any number of world
indices. After the initial full reset, `env.reset_masked(mask)` accepts a
device boolean vector of shape `[num_envs]` when `env.use_reset_graph` is true.
Each live physics buffer owns one lazily captured graph. Odd substep counts
use two graphs. Changing the number or identity of selected worlds reuses them.

The reset graph computes candidates for every world. Only selected rows
advance RNG streams, update task memory and change simulator state. Outputs
own their storage across replays. The initial full reset and stateless resets
use the ordinary reset path.

Runtime actions, mechanisms, perturbations and sensors receive a boolean
device mask of shape `[num_envs]` on both paths. Keep tensor shapes fixed
and preserve unselected rows, including RNG counters, sensor refresh clocks
and filtered targets. Resolve indices during scene binding. Sensors reset
after forward kinematics and expose their replay buffers via `checkpoint_views`.
Newton cameras and height maps support capture. A sensor that requires
host work can set `supports_reset_graph = False`. The optional Gaussian
renderer opts out while active, so those environments use indexed resets.

Custom tasks default to `reset_graph=false`. Opt in only when reset stages
and observation terms are CUDA-capturable, use per-world randomness and
produce the same selected rows when evaluated over the full batch. Keep
perturbation state in stable per-world checkpoint views. Set
`task.reset_graph=false` to disable reset capture independently of physics.

Task reset has two explicit stages shared by both environment APIs:

```python
mdp_state, poses = mdp.prepare_reset(mdp_state, env_ids)
# Environment applies poses, clears solver/sensor history, rebuilds FK,
# and reads the resulting physical snapshot.
mdp_state = mdp.finalize_reset(physical_state, mdp_state, env_ids)
observation = mdp.compute_observation(physical_state, mdp_state)
```

Tasks sample reset commands, spawn anchors, and pose noise in `prepare_reset`.
`finalize_reset` initializes memory derived from the actual spawned physics;
its base implementation seeds declared physical history from that snapshot.
It must not sample randomness or modify physics. Subclasses extend either
stage through `super()`. Both stages preserve their inputs and unselected worlds.
The reset observation uses the same physical snapshot passed to finalization.

### Locomotion reset ranges

`VelocityMDP` samples a new physical state per reset world, using the
checkpointed `reset_rng` stream independently of the velocity command.

- `uniform_joint_position` maps joint names or full-match regular expressions
  to uniform offset ranges in joint units. The default `{".*": (-0.2, 0.2)}`
  perturbs every joint independently. Offsets are added to the robot's default
  positions and clamped to joint limits. Unmatched joints receive zero offset.
  Each pattern must match at least one joint and patterns must be disjoint.
- `uniform_root_linear_velocity` maps world axes to uniform root center-of-mass
  velocities in m/s. All `VelocityMDP` tasks default to ±0.5 on X and Y and
  ±0.1 on Z. Omitted axes, root angular velocity and joint velocities start at zero.
  Other `LocomotionMDP` tasks default to zero root velocity.

Each override replaces its entire map. An empty map disables that randomization.
For example, perturb only the knees and start with forward world-X velocity.

```sh
newrl train task=G1LocoFlat algo=sac \
  'task.mdp.uniform_joint_position={".*_knee_joint":[-0.1,0.1]}' \
  'task.mdp.uniform_root_linear_velocity={"x":[0.2,0.6]}'
```

Built-in tasks are registered as factories. Set joint position/velocity history
at construction time, for example:

```sh
newrl train 'task=G1LocoFlat(history=4)' algo=ppo
newrl play 'task=AS2WLocoFlat(history=4)' task.num_envs=4
```

`history=1` is the default and preserves the original single-frame terms without
allocating history buffers. Values above one include the current sample plus
past samples for the existing joint position and velocity observations. Other
terms retain their original shape. The option also applies to motion tracking
and hiking; the tabletop example wraps its existing joint-position term.
Dotted overrides such as `task.num_envs=4` apply to the resulting config. Saved
configs contain the fully constructed terms, so playback restores their shapes.

Observation terms can also request history directly:

```python
from newrl.core.mdp import ObservationGroup
from newrl.core.mdp import History
from newrl.mdp.observations import JointPosition, JointVelocity

cfg.mdp.observations["joint_history"] = ObservationGroup({
    "position": History(JointPosition("robot"), steps=4),
    "velocity": History(JointVelocity("robot"), steps=4),
})
```

`steps` includes the current sample. Samples run oldest to newest, at control
frequency. Term shape is `[steps, *source.shape]`; observation groups flatten
this in time-major order. Spatial (grid or image) terms cannot be wrapped. Reset finalization fills all slots from the reset
physical snapshot, only for selected worlds. Every MDP step appends successor
physics before successor observations; evaluating observations never advances
history. Buffers live in `mdp_state`, under names derived from group/term names,
and are included in `replay_fields` and simulator/MDP branching workflows.
Ordinary transitions expose them only if requested through `output_mdp_fields`;
the observation itself already contains the history.

The first version wraps readers declaring physical fields, without nested or
MDP-dependent history. Custom readers must depend only on the physical snapshot.
Symmetry applies the underlying reader's transform independently to every slot.
Shift/append uses differentiable tensor operations, preserving imagined-history
gradients and arbitrary leading step batch dimensions. No ring-buffer cursor or
mutable term-owned state is needed.

A simulator checkpoint stores joint coordinates and solver history, not body
pose or twist. Restore rebuilds those with forward kinematics before the next
collision pass. `StatelessEnvironment.step` does that on every call. For more
than one step, `rollout_policy` and `rollout_action_sequence` restore once and
then advance the private buffers:

```python
sim_state, mdp_state, initial_output = env.reset()
final_sim, final_mdp, transitions = env.rollout_policy(
    sim_state, mdp_state, policy.act,
    initial_output=initial_output, steps=4, snapshot_final=False,
)
# Alternatively, actions has shape [num_envs, steps, action_dim].
final_sim, final_mdp, transitions = env.rollout_action_sequence(
    sim_state, mdp_state, actions, initial_output=initial_output,
)
```

The `initial_output` must correspond to the checkpoints. It preserves the
exact recorded observation rather than reconstructing sensor outputs. A policy
receives a fresh current-output TensorDict and returns it with `action` and optional
learner fields. The rollout calls neither `record` nor reset, and runs without
autograd. The caller owns policy RNG/recurrent state and normalization mode.

Transitions have batch size `[num_envs, steps]`, decision fields/action at the
root and successor fields under `next`, as in the shared collector. Boolean
`valid` has shape `[num_envs, steps, 1]`: the first terminated or truncated row
is valid, all later rows for that world are invalid. The learner must mask those
rows and choose its bootstrap semantics. All worlds continue simulating for the
fixed horizon; final checkpoints describe that horizon, not the first ending.
Use the last valid row's successor observation for bootstrapping. With
`snapshot_final=False`, the first return value is `None`; full final MDP state
is still returned. Input checkpoints/outputs are not mutated, and outputs own
their storage. Calls on an instance must be sequential. Existing physics
capture works; the complete rollout and policy are not newly captured.

Checkpoint rows are per world, so they can be selected or repeated into another
environment built from the same config with a different `num_envs`. Sampling
planners use this to branch many candidates from one state:

```python
rows = torch.arange(num_states, device=device).repeat_interleave(candidates)
planner = StatelessEnvironment(replace(config, num_envs=num_states * candidates))
scored = planner.rollout_rewards(sim_state[rows], mdp_state[rows], actions, compile_mdp=True)
scored["reward"], scored["valid"]  # reward groups and validity, batch [num_envs, steps]
```

`rollout_rewards` steps exactly like `rollout_action_sequence` but returns only
reward groups and `valid`: it skips observations, output snapshots and
per-step transition rows. Reward terms launch many small kernels, which
dominate the step when physics is cheap. `compile_mdp=True` fuses the MDP step
with `torch.compile` (a few seconds on the first call; equal to the eager step
to float rounding). For a 12-DoF quadruped at 1228 worlds and one 20 ms
physics step, the step fell from 1.01 ms (`rollout_action_sequence`) to
0.78 ms without and 0.32 ms with fusion; physics-bound scenes gain little.

The scene and every task setting must be identical, including perturbations,
randomization and object variants; with variants, a row only replays in a world
with the same `scene.object_variant_ids` assignment. Checkpoints do not record
that assignment, so the caller must ensure it. Solver settings that leave the
checkpoint fields unchanged, such as iteration counts or substeps of the same
backend, may differ: a planner can branch an executor's checkpoint with a
cheaper, approximate model of the executor's dynamics.

G1 locomotion uses `gait/stance_foot_tilt` to discourage walking on the toes.
For each loaded ankle-roll link, `StanceFootTilt` subtracts
`weight * max(0, cos(tolerance) - cos(tilt))`, where tilt is the angle between
the sole's local +Z and world up. The default weight is 1.0. Swing feet and
yaw contribute nothing. The tolerance is 10° on flat ground and 20° on rough
terrain. The rough preset allows more tilt because the reference is world up,
even on a slope. Adjust `task.mdp.rewards.gait.terms.stance_foot_tilt.tolerance_deg`
or the term's `weight` to tune it.

In Python, use `AnymalLocoFlat(contact_observation=True, foot_slip_weight=0.1)`
to add privileged foot load flags and a horizontal foot slip penalty.
For diagnostics, request `("feet_ground", "force_w")` or
`("feet_ground", "loaded")` in `output_physical_fields`. These fields report
solved terrain force in world coordinates over the control step: `force_w` is
the force averaged over the physics substeps (the contact impulse divided by
the control period), and `loaded` is set if the force exceeded
`load_threshold` on any substep, so contacts that begin and end between control
steps still register.
Immediately after reset, selected worlds report zero force until they step.

Contact sensors map shape IDs to monitored bodies and eligible counterparts
once at scene initialization. Each substep reduces solved contact forces
directly into per-body sums. Pose tracking also accumulates the contact
midpoint weighted by force magnitude and its total weight. These temporary
sums use double precision to reduce sensitivity to GPU accumulation order.
The checkpoint contains the published readings and history. Scratch space
scales with the number of monitored bodies and shapes, without a dense
body-by-shape matrix.

`ContactSensorConfig` can enable `track_first_contact`, `track_air_time`, and
`track_contact_pose`. The sensor then samples every physics substep. A
first-contact event (`first_contact`) records any unloaded-to-loaded
transition during the control step, including contact on the first substep
after reset. `impact_force_w` is the unweighted sum of substep forces on
those transitions, so stance load is omitted. `SoftLandingForce` penalizes the
excess of that magnitude over a newton deadband. `track_air_time` follows Isaac
Lab and times both phases: `current_air_time` accumulates while unloaded and
`current_contact_time` while loaded, each resetting to zero in the other phase,
so only one of the pair is ever running. `last_air_time` is committed at
touchdown and `last_contact_time` at lift-off, holding the most recent
completed swing and stance. Contact pose follows Isaac Lab's current/last split.
`current_contact_pose_w` is the force-weighted midpoint of the stance in
progress (updated every loaded substep). `last_contact_pose_w` is that pose
committed on lift-off, so it is the previous stance point while the foot is
down. `*_valid` is false until that sample exists. These histories are
checkpointed and cleared for selected worlds on reset. `LastContactPosition`
reads the last (completed) translation in world, root-body, or yaw coordinates.

### Gait rewards

The locomotion presets keep every term that shapes the gait in a separate
`gait` reward group, so its weights can be tuned without touching tracking or
regularization. PPO sums the groups, so the split costs nothing.

`FeetAirTimeInRange` (mjlab) rewards each foot whose current air time lies
strictly between its configured thresholds. `FeetAirTimeOnContact` (Isaac Lab)
credits `min(last_air_time, threshold_max) - threshold` on first contact.
The upper clamp stops a hovering foot from accumulating unbounded credit.
Neither gates on the velocity command. The locomotion preset enables the mjlab
term with air-time and first-contact tracking.

`FeetDutyCycle` pays each foot the time spent in its current phase and nothing
once that time passes half of `cycle_time`, so swings and stances converge on
the same duration without a prescribed phase offset between feet. While no
motion is commanded and the base is slower than `velocity_threshold`, it
rewards stance time minus swing time instead, clipped to the same half cycle,
which holds a stand rather than a march in place. `FeetTimingVariance`
penalizes the spread of the last completed swing and stance across feet,
clipped at `cap`, which is what makes the duty cycle agree between legs.
`FootClearance` rewards each foot for reaching `target_height`, weighting the
squared height error by `tanh(speed_scale * horizontal speed)` so a planted
foot is excused. It reads absolute height, so it assumes level ground.

`SpotLocoFlat` enables all three on a 0.6 s cycle.

## Randomization and wheeled robots

Quadruped locomotion and hiking tasks penalize terrain contact on calf or
shank links using `UndesiredContact`. The default cost is 1 per loaded link
per control step, with the contact sensor's default 1 N load threshold.
`IllegalContact` is available as an episode termination term for a named
contact sensor and ends the episode if any monitored body is loaded.

The `LocoFlat` tasks apply random horizontal pushes to the robot's base by
default. Adjust the pulse settings under `task.mdp.perturbations.push`.

```sh
newrl train task=AnymalLocoFlat algo=ppo 'task.mdp.perturbations.push.acceleration=(0.5,1.5)'
```

Each world waits 2–5 seconds after reset and between pulses. A pulse lasts
0.10–0.20 seconds. Each pulse picks a point on the target link from eight
points estimated using its collision bounds. Set `contact_points` to provide
explicit link-local XYZ positions in meters. The force points horizontally
inward at onset with up to 30 degrees of variation, set by
`direction_spread_deg`. Its world direction stays fixed during the pulse.
The link-local point moves with the link, so the torque about its center of
mass is recomputed every physics substep. The force magnitude is the nominal
total mass of the target entity times a sampled acceleration of 1–3 m/s².
Set `wait_s`, `duration_s`, `acceleration`, or `seed` under
`task.mdp.perturbations.push` to change those defaults. Sampled times round up to
whole control steps.

In Python, use `task.mdp.perturbations.clear()` to disable disturbances or set
`task.mdp.perturbations = {"push": RandomForcePulse(body="trunk")}`.
Named sources have separate per-world RNG state and their forces add together.
Simulator checkpoints preserve the schedules, active forces, and contact points for replay.
In the browser viewer, the **Applied force (push)** overlay points toward the
contact point during a pulse. Arrow length scales with the equivalent acceleration.
The policy and the SuperMimic world model both receive their usual inputs,
with no force channel.

Velocity locomotion samples XY and yaw commands on reset. Every `hold_steps`
afterward, it independently refreshes XY and yaw with probabilities
`xy_resample_probability` and `yaw_resample_probability` (both default to 0.5).
Either, both, or neither can change at an event. Thus a component with the
default probability lasts 500 control steps on average. XY is sampled jointly.

On each yaw refresh, `heading_probability` (default 0.5) selects a world-frame
heading target from `heading_range`; otherwise the yaw rate is sampled directly.
Each yaw refresh also samples a per-world gain from `heading_gain` (default
`(0.5, 1.0)`). In heading mode, the yaw-rate command is the wrapped heading
error times that gain, clipped to `yaw_rate`, and updated each control step. The
policy observes the resulting velocity command. Rewards use the decision-time
command, and the next observation uses the successor command. Per-world RNG,
mode, and target are part of MDP replay state; resetting one world does not
advance another world's streams.

Enable startup domain randomization for Unitree G1 with MuJoCo Warp or Steel
(`task.solver=steel`).

```sh
newrl train task=G1LocoFlat algo=ppo task.randomization=g1
```

The preset samples pelvis mass and inertia together, foot sliding friction,
and joint target gains once per world. Samples remain fixed through resets.
Use `task.randomization.seed` to change the samples. Request
`("robot", "body_mass_scale")`, `("robot", "shape_friction")`,
or `("robot", "joint_gain_scale")` in `output_physical_fields` to
include copies in transition outputs. Stateless checkpoints carry the samples
and restore the corresponding model parameters before solver history.

Wheeled locomotion presets are available as `task=M20SLocoFlat`,
`task=AS2WLocoFlat`, and `task=AS2WSphereLocoFlat`. The sphere variant keeps
the AS2W tire visuals and uses spheres for wheel contacts. The other two
presets use a rounded wheel, modeled as a disk swept by a sphere. AS2W has
an 86 mm rolling radius and 26 mm half-width, with tread centers 54.6 mm
outboard of the foot origins. M20S uses 90 mm and 27 mm respectively.
Newton and NewRL collide the analytic barrel cylinder. MuJoCo native
collision uses a 32-sided convex mesh sampled from the same profile. Leg actions set
joint position offsets, and wheel actions set target angular velocities.
The actuator gains and action scales are starting values for training.

## Action layout

The MDP declares an ordered mapping of action components. Each joint action
selects scalar joints on one robot and contributes one
policy channel per match, in scene joint order. The environment concatenates
the components in declaration order. The resulting layout defines the width
and order of `sim_inputs["action"]`, the previous-action observation, and
action symmetry.

`mdp_state["action_history"]` holds the last applied actions, `[num_envs,
steps, action_dim]`, oldest first and zero before an episode's first step. Its
depth is the most any term reads: `PreviousAction(steps=K)` observes the last K
actions (shape `[K, action_dim]`, flattened time-major), and
`ActionRate(weight, order=1|2)` penalizes the first or second finite
difference of the action. Each step appends the applied action after rewards
are scored, so rewards compare the new action with the decision-time history.

```python
from newrl.mdp.actions import JointPosition, JointVelocity

task.mdp.actions = {
    "position": JointPosition(joint_names=".*_knee_joint", scale=0.3),
    "velocity": JointVelocity(joint_names=".*_knee_joint", scale=1.5),
}
```

The two components write distinct target fields for the same joints. Position
commands are scaled offsets from the nominal pose. Velocity commands are
absolute targets in joint units per second. Set the robot's stiffness and
damping for the fields in use. A velocity-only channel requires zero stiffness.
Each joint target field can have one writer. Unselected fields keep their
reset targets of nominal position and zero velocity.

Joint actions may also set `clamp` to a scalar or regex-keyed mapping. The
bound is symmetric and applies to the policy action before `scale`, for
example `JointPosition(scale=0.5, clamp={".*_knee_joint": 4.0})`. This is a
numerical safety bound for outlier commands, not a replacement for the
robot's physical joint limits. Keep it generous when low-gain PD control may
need position-target overshoot.

The `ActionLayout` constructor calls `ActionConfig.build()` to resolve channels
and set actuator modes on the robot templates before replication. After
replication, the layout calls `Action._initialize(scene, outputs)` and supplies
writable views for any declared joint outputs. Every action implements `process_action()`.
Mark overriding methods with `@override` as in [AGENTS.md](../AGENTS.md).
Actions that update at physics rate set `every_substep` and implement
`apply_substep()`. Stateful actions expose their persistent tensors through
`checkpoint_views()` and reset only the selected worlds.

`CommandedJointPosition(joint_names=..., command=...)` drives joints that are
outside the policy. It has no policy channels; each control step the layout
calls `process_command(mdp_state)` after `process_action()`, and the component
writes the decision-time `mdp_state[command]` (absolute positions, entity joint
order) to the joints' targets. The MDP samples and replays the command like
any other task state.

### Spot with arm

`task=SpotArmLoco` trains a leg policy for planner-steered loco-manipulation,
following Sumo's split (arXiv 2604.08508): the policy controls the 12 leg
joints, while the arm and gripper follow commanded joint targets. Its
`ArmLocomotionMDP` extends velocity tracking with a body command (base height
and pitch, positive nose down) and arm targets that move toward sampled goals
at sampled joint speeds (0.5–4 rad/s), holding for 0.5–3 s, within Sumo's
planner soft limits. A fifth of velocity resamples command standing still. The
policy observes the velocity, body and arm commands. Training adds base pushes,
horizontal gripper pulls of about 10–40 N, a payload of up to 2.2 kg at the
finger, and foot friction and gain randomization.

Both Spot robots use the gains and torque limits of Spot's RL locomotion
policy on hardware (legs kp 75, kd 1.5, 45/45/60 N m; arm kp 120/100, kd 2),
the standing pose `hx ±0.12, hy 0.72, kn −1.45`, and judo's body inertials
(31.8 kg, 39.3 kg with the arm). The menagerie inertials weighed 50.5 kg.

Use `env.scene.actions.channels` and `.slices` to inspect the bound policy
order. A checkpoint's policy expects the same channel order and mapping
during playback.

Set `alpha<1` on `JointPosition` or `JointVelocity` to low-pass filter its
target. Each physics substep applies `filtered += alpha * (desired - filtered)`.
Reset seeds a filtered position from the actual reset pose and a filtered
velocity from zero. The default `alpha=1` publishes the direct target once per
control tick, before the first solver substep.

`JointPositionDelta` writes position targets by integrating `scale * action`
as a rate in joint units per second. Each substep low-pass filters that rate
using `alpha`, then adds `sim_dt * filtered_rate` to the previous position
target. Reset starts from the actual reset pose with zero rate. Both the last
target and the filtered rate are part of the simulator checkpoint.

Use `JointReferenceModel` for one policy channel per joint with filtered
position and velocity targets.

```python
from newrl.mdp.actions import JointReferenceModel

task.mdp.actions = {
    "knees": JointReferenceModel(
        joint_names=".*_knee_joint", scale=0.3, omega=20.0, zeta=1.0,
    ),
}
```

The action sets the desired position relative to nominal. At each physics
substep, the filter applies acceleration
`omega**2 * (desired - reference_position) - 2 * zeta * omega * reference_velocity`.
It integrates velocity first, then position, and sends both to the PD drive.
`omega` is in radians per second and `zeta` is the damping ratio. Both accept
a scalar or a joint-name mapping. Use matching filter parameters on mirrored
joints for symmetry augmentation, and select a physics timestep small enough
for stable integration.

Bound components own their live filter buffers. The simulator checkpoint
copies them under `action/<component>/<field>`. Reset seeds the reference
model from the actual reset joint positions and zero reference velocity.
The desired position is regenerated from the action at the next control step.
Changing `sim_dt` requires rebuilding the environment. SuperMimic residual
actions require direct position channels.

An action component can declare policy channels with no joint outputs.
The layout dispatches the component's input and lifecycle hooks and
publishes joint targets for components that declare them.

## MDP term selection

Observation and reward `body_names`/`joint_names` selectors accept a name, a
full-match regex, or a sequence mixing both. Short names match the final path
component (`pelvis` matches `robot/pelvis`); queries containing `/` match the
full label. Results follow scene order by default; `preserve_order=True` follows
query order. Unmatched or overlapping queries raise an error during scene binding.

```python
JointPosition("robot", joint_names=".*_knee_joint")
BodyLinearVelocity("robot", ".*_foot", frame="body")
JointLimit(2.0, joint_names="(left|right)_knee_joint")
```

Raw entity fields have one observation class each: `JointPosition`,
`JointVelocity` and `JointTorque` accept `joint_names`, `BodyPose` (world
pose) accepts `body_names`, and `ModelParameter` reads a randomized model
parameter such as `body_mass_scale`. Body velocities come from
`BodyLinearVelocity` and `BodyAngularVelocity`. Selectors resolve once during
initialization, and observation shapes reflect the selection.

`JointPosition` and `JointVelocity` (and `JointTorque`) take `noise_std`, one
value or a joint-pattern mapping, for per-joint Gaussian noise clamped to
three standard deviations; `ProjectedGravity` takes a per-axis `noise_std` and
renormalizes the noisy vector to unit length. The noise is a pure function of each world's
`mdp_state.noise_key`, its `episode_step`, the term's `noise_seed` and the
joint, so observations stay pure, replay and branching reproduce it, and
SuperMimic imagination sees the same noise. `MDP.noise_seed` seeds the
per-world keys; each reset advances the reset worlds' keys, so every episode
draws new noise. Wrapped in `History`, samples keep the noise of the step they
were observed at.

## Two-storey office

`SpotLocoOffice` places the arm-free Spot in a furnished 24 × 16 m office. For a wider
layout, run

```sh
newrl play task=SpotLocoOffice task.terrain.width=20 num_envs=1
```

### Navigation

`OfficeNavigationMDP` gives Spot 20 seconds (1,000 control steps) to reach
successive goals. The policy controls all 12 leg joints. The `command`
observation contains the goal XYZ offset from the base in its yaw frame,
the waypoint offset in the same frame and a guidance flag. Unguided goals
have a zero waypoint offset. The `privileged` group also includes remaining
path length. Optional cameras use only the head mount.

Train with the standard PPO observation groups. Both networks receive
`proprio`, `privileged`, `command` and the `extero` scan.

```sh
uv run newrl train task=SpotLocoOffice algo=ppo task.num_envs=1024 iterations=2000
```

The sampler chooses a route before choosing a spawn. The default mix is 40%
level, 45% uphill and 15% downhill. Stair routes can end at a landing or
cross both flights. Within a route, the 1–3, 3–6 and 6–10 m path length
bands carry weights of 20%, 40% and 40%. After arrival the robot stays
where it is. Both draws redistribute weight over feasible options only.

Each goal independently gets guidance with probability
`task.mdp.guidance_probability=0.5`. Set it to 0 for goals alone or 1 for
continuous guidance. The waypoint follows a shortest path from the robot's
current graph node, looking ahead `task.mdp.waypoint_lookahead=1.5` metres.

The `navigation` reward gives 50 points per metre of net graph progress
and a +5 arrival bonus. At 50 Hz, 1 m/s of progress earns an average of
one point per step. To keep the scan facing the direction of travel,
`scan_heading` applies a penalty of `0.5 × (horizontal speed − forward speed)`.
Turning in place has no travel cost. Guided goals add a penalty of
`0.2 × (1 − cos(waypoint bearing))`, fading to zero over the last 0.5 m.

The task shares Spot locomotion's action filtering, random pushes, gait
and regularization terms. Duty cycle always uses the walking branch.
Swing clearance uses each foot's support height at lift-off, including
on the stairs and upper floor.

Arrival requires both graph and horizontal distances
within 0.5 m, a support height error within 0.4 m and no failure. A new
goal appears in the next observation without resetting the clock. Set
`task.mdp.terminate_on_success=true` for single-goal evaluation.
`goals_reached` counts successful arrivals per step and the MDP state
keeps the episode total in `goals_completed`.

The first build caches shortest path tables in `.cache/newrl/navigation`.
A 15 cm grid follows tread heights and leaves 40 cm of horizontal clearance
around walls and furniture. Tables are shared across worlds and keyed by
layout, graph settings and lookahead. To precompute the default tables
without starting simulation, run

```sh
uv run python -c 'from newrl.tasks.locomotion.office_graph import cache_office_graph; from newrl.terrains import OfficeTerrainConfig; print(cache_office_graph(OfficeTerrainConfig().layout()))'
```

### Perspective terrain scan

Office uses `PerspectiveHeightMapConfig` for `task.sensors.terrain_scan`.
The 31 × 21 grid has 0.1 m spacing and a 0.8 m forward offset. Its 651 rays span
−0.7 to 2.3 m forward and ±1 m laterally at the nominal ground level,
0.5 m below `base_link`. Rows run from front to back and columns from
left to right. The grid follows yaw and stays level through pitch and roll.

Each ray starts at the mount and passes through one grid point. It stops at
the first static terrain intersection or at 4 m range. A wall blocks the
floor behind it. A lower stair tread can return a hit beyond the grid.
The actual footprint changes with mount height. All rays aim downward,
so the scan can miss overhangs above the mount.

`PerspectiveHeightMapObservation` supplies the `extero` group as FP16
`[3, 31, 21]` hit offsets in metres (forward, left, up) in the mount's yaw
frame at sample time. A miss returns three zeros. Set `include_valid=True`
on the term for a fourth channel. The sensor also exposes `valid`,
`hit_pos_yaw`, `hit_pos_w` and `mount_pos_w`. When `update_every` exceeds
one, all four fields hold the same sample until the next refresh.
Use `HeightMapConfig` and `HeightMapObservation` for vertical scans.

### Geometry

Use `task.terrain=office task.collision=newrl` to reuse the mesh with a
compatible robot and task. The scene builds one static surface across both
storeys. The two switchback stairs each rise 3.2 m in two flights of ten
risers. The landing and upper floor supply the last riser of each flight.
Changing `floor_height` or `stair_steps_per_flight` recomputes the rise.

Each floor has four private offices, a six-seat meeting room, a lounge and a
kitchen. The office and shared wings swap sides upstairs. Every room opens
onto a corridor through a 1.4 m wide, 2.15 m high doorway. The partitions,
windows and furnishings are static collision geometry. Room wings require
at least 15.3 m of interior width, 14.4 m along the wing beyond the stair
approach and 2.35 m of headroom.

The default floor has 12 workstations in the open area and one in each
private office. Set `task.terrain.workstation_spacing` to change the open
area spacing (default 3.9 m, minimum 3.5 m). The generator omits stations
near stairs and spawns. Use `task.terrain.rooms=false` for the open plan
with 20 stations per default floor. Set `task.terrain.workstations=false`
and `task.terrain.plants=false` as well to clear the open plan.

Each floor opens east onto a 6 × 2.8 m balcony through a flush 2 m opening.
The decks have 1.1 m solid guards and can receive navigation goals. Set
`task.terrain.balconies=false` to close the facade and remove both decks.
By default each level has five indoor potted plants and two on the balcony.
The pots and leaves share the static terrain mesh. Routes keep clear of the
whole plant, and the generator omits plants near custom spawn anchors.

Each level has nine general spawn anchors and two stair approaches. Pass XYZ triples
in `spawn_locations` to restrict spawning to specific places or a single level.

`scene.terrain.meta["office"]` contains the floor elevations, stair entrances,
landings, exits, solid parts and spawn anchors in world coordinates.
Its `workstations` tuple records each station's floor, centre, variant and
component bounds. Each entry in `rooms` gives the room number, use, floor,
interior bounds, doorway centre and fixed shared furniture. Private desks
are in `workstations`.
A downward ray from above the entire building will hit the upper floor first.
Use a ray origin on the robot's current storey when measuring local ground.

## Procedural locomotion terrain

```sh
newrl train task=AnymalLocoRough task.terrain=rough_easy algo=ppo
newrl play task=AnymalLocoRough
```

`rough_easy` mixes two native heightfield roughness scales. `rough_hard`
mixes rougher heightfields with box stairs and pyramid slopes. `flat_tiles` uses box slabs and
`plane` selects the infinite plane. The worlds share one static terrain grid
and sample the tile centers as spawn anchors at reset. Set
`task.terrain.seed=1` to change the generated roughness or
`task.terrain.rows=4` to repeat the tile families along another row.
Generated terrains default to outer walls. Use `task.terrain.border=apron`
for a flat border and `task.terrain.border.width=5.0` to set its width.
`task.terrain.border=wall` selects walls explicitly.

Flat legged tasks and the rough tasks of G1 and wheeled robots default to MuJoCo collision. The quadruped rough tasks use `terrain_grid`. Hiking and rounded-wheel plane tasks use the NewRL collider.
Set `task.collision=newton` for Newton's detector, `task.collision=mujoco`
for MuJoCo Warp's built-in detector, or `task.collision=newrl` to use the
custom detector on supported mesh pairs and rounded wheels against infinite planes. The custom mode delegates heightfields,
boxes, and other pairs to Newton. All modes refresh contacts on each physics
substep in training. Each preset is a config in `newrl.collision` that owns its
scene-specific settings: `task.collision.wheel_mesh_segments` (MuJoCo, rounded
wheels converted to meshes) and `task.collision.max_cached_faces` and
`task.collision.cache_skin` (newrl, the per-query terrain face cache). In
Python, pass `collision=NewrlCollisionConfig(...)` and so on.

All A2, AS2 and Spot parkour tasks, and AS2W Routes and Perceptive, default to `task.collision=box_bvh`.
One BVH indexes the shared static terrain boxes across all worlds. Newton
filters local pairs and computes contacts for the MuJoCo or Steel solver.
Separate box IDs preserve ground, wall and ceiling contact classification.
The terrain must be a contiguous suffix of global static boxes with one
collision group and no pair exclusions. Body variants are unsupported.
The candidate buffer holds `task.collision.pairs_per_world` (default 256)
times the world count. A step raises if any substep exceeds this pooled
capacity. This limit is separate from the solver's constraint budget.

`task.collision=terrain_grid` is for terrain that is a single static triangle mesh.
It stores the triangles above each `cell_size` square of ground once, and looks
them up there instead of walking Newton's BVH. Newton still generates the contacts,
for either solver. The scene merges the tiles of a generated terrain into one mesh.
Merging replaces boxes and heightfields with their triangles, so contacts can
differ slightly at seams. The contact buffer holds
`task.collision.contacts_per_world` (default 192) times the world count, and a
step raises if a substep exceeds it. Robots or objects with colliding meshes are
rejected.

### Contact material (solref, solimp, ke/kd)

Foot sink and bounce are **MuJoCo `solref` / `solimp`**, applied in
`RobotConfig` after USD import (`legged_foot_contact` in
`newrl.core.robots`). Legged robots currently use `solref=(0.01, 1)`
on every collision geom and foot `solimp=(0.9, 0.95, 0.003)` (impedance reaches
~full stiffness in 3 mm). That **overrides** imported MJCF (Spot's menagerie
foot used `solimp` width = 36 mm sphere radius, so the pad looked like it
went through the floor).

`RobotConfig.contact_stiffness` / `contact_damping` are Newton `ke` / `kd`.
SolverMuJoCo uses them **only** when the shape is not in raw-`solref` mode
(no authored MJCF `solref` and `contact_solref` left `None`). Then
`solref ≈ (2/kd, kd/(2√ke))`. With `legged_foot_contact`, robot geoms are
raw, so changing `ke`/`kd` does **not** change standing contact. Steel
ignores `solref`/`solimp`/priority entirely.

MuJoCo mixes a contact by **geom priority**: the higher geom supplies
`condim`, friction, `solref`, and `solimp`. Terrain is priority 0; robots
default to 1 and feet to 2, so foot–ground uses the foot. Terrain
`task.terrain.contact_stiffness` / `contact_damping` (defaults 1e3 / 1e2)
still set the **terrain** shapes' `ke`/`kd` and only win a pair if priority
does not prefer the robot. Builder-callback terrains use the same defaults.

`condim` 6 on feet is sliding+torsion+roll under MuJoCo. `condim` 1 on other
bodies is frictionless **if** robot priority beats terrain. Steel ORs both
shapes' modes, so non-foot–ground stays sliding against default terrain.
LAFAN1 tracking sets `body_condim=3` so the torso and limbs can push off.

### Contact detection gap

Every shape has a detection gap, and a pair reports contacts within the sum of
both gaps. `task.solver.contact_gap` sets every shape's gap after the scene is
built. MuJoCo (`0.01` m by default, a 2 cm band) creates constraint rows only
below the contact margin, and collision refreshes every substep, so contacts
farther out are inert. They are still detected, converted and processed,
however. With Newton's default gap (0.1 m, a 20 cm band), the ANYmal feet and
shanks reported every terrain face within 20 cm. Feet received 4–9 contacts
each on meshes versus one on the analytic plane. MuJoCo contacts per world
dropped from 15–58 to 4–9 with the narrow band. Constraint rows, solver
iterations and dynamics were unchanged: trajectories matched to float rounding.

Graph-captured step time, 4096 ANYmal worlds, small open-loop actions, MuJoCo
Warp (`scripts/benchmark_environments.py --suite collision --terrain plane mesh hiking`):

| Terrain | Detector | 20 cm band | 2 cm band |
| --- | --- | --- | --- |
| Analytic plane | newton | 7.1 ms | 7.0 ms |
| Flat mesh | newton | 20.8 ms | 8.8 ms |
| Flat mesh | newrl | 16.3 ms | 7.4 ms |
| Hiking trail | newton | 15.3 ms | 9.2 ms |
| Hiking trail | newrl | 12.5 ms | 6.9 ms |

The narrow band also keeps inert candidates from displacing active contacts in
the newrl manifold on rough meshes. `AnymalHikingTrack` uses
`task.collision=newrl` by default.

For Steel the gap band is physics, not just cost. Every reported contact
becomes rows: with point friction, one normal row and two friction rows. A
contact with positive separation φ may close only
`contact_speculative_scale · φ / sim_dt` per step, which prevents penetration
before it happens. `task.solver=steel` therefore keeps the asset gaps
(`contact_gap=None`) unless you set one. Choose a Steel gap from the task's
speeds rather than by trial: the pair band (twice the per-shape gap) should
cover the largest closing displacement per substep, `v_close · sim_dt`, plus
slack. For ANYmal at `sim_dt=0.005` s with feet closing at up to about 3 m/s,
that is about 1.5 cm, so `task.solver.contact_gap=0.015` gives a 3 cm band.
Faster tasks or longer substeps need more.

`SteelSimConfig` also passes Steel's row-gating options through. The
defaults match Steel's and leave the physics unchanged:

- `contact_friction_gap_max`: contacts whose gap exceeds it get a normal row
  only; friction engages on touch. `0.0` cuts speculative contacts from three
  rows to one.
- `contact_gap_gate`: contacts whose gap exceeds it get no rows, so the
  reporting band can stay wide for sensors while only the near part is solved.
- `contact_speculative_scale`: fraction of a positive gap a contact may close
  in one step; `0` removes the speculative allowance.

These settings have not been swept on the benchmark yet. Validate a new
setting with the checks in the
[solver and collision tuning skill](../skills/tune-solver-collision/SKILL.md).

On static meshes where at least 10% of faces touch a coplanar internal
feature, rounded wheels use exact face witnesses for shallow contacts and
Newton's convex query for exposed edges, vertices, and deep overlap. This
path suppresses artificial contacts at coplanar internal features.
Predominantly noncoplanar meshes use the generic convex query. Both paths
reuse cached BVH candidates.

### Hiking tracks

```sh
newrl play task=AnymalHikingTrack task.num_envs=1
newrl play task=AnymalHikingTrack task.num_envs=1 task.terrain.first_flight_uphill=false
```

`AnymalHikingTrack` starts on a flat landing and follows a 40-meter winding
trail with a cliff wall, a drop, and a fork that rejoins around a raised island.
The trail has grade, cross-slope, and rough patches. Stair flights vary in
rise and tread depth, with skewed risers and uneven treads. Convex rocks and
partially buried roots sit along the trail edges. Successive stair flights
alternate between ascent and descent.

A sharp corner on a landing leads into the first downhill flight, or the
uphill flight on a single-ascent course. That flight has eroded tread pockets
and exits onto a narrowed ledge banked toward the drop. Set
`task.terrain.sharp_turn_degrees` to change the turn angle. Negative values
turn the opposite way and zero disables the corner. Set
`task.terrain.featured_flight=0` to put these features on the first flight.

The task observes a local lookahead goal and the forward height scan. Training
samples spawn points along the course and on both branches at reset. Each
spawn uses the heading and ground height at that point. A spawn on a branch
follows that branch. Worlds reset on the shared trail alternate their branch
assignment.
The task rewards signed distance along that route and ends at the finish,
on excessive tilt, on leaving the assigned trail, or if a downward ray
shows insufficient ground clearance under the base.

Each world shares the same static terrain. Set `task.terrain.seed` to vary
the layout, `task.terrain.fork_length=0` for a single path, or
`task.terrain.rock_count=0 task.terrain.root_count=0` to clear the obstacles.
Set `task.terrain.spawn_spacing` to change the nominal distance between
spawn candidates. The generator checks ground support and avoids obstacles,
sharp corners, and risers. Explicit `task.terrain.spawn_locations` replace
the generated points. Playback starts at the first point by default. Set
`randomize_hiking_spawns=true` to sample as in training, or
`task.mdp.spawn_index=N` to select a fixed point.
The `hiking_track` terrain preset also works independently of the task.
Playback without a checkpoint applies zero actions.

### Wheel collision follow-ups

On the flat and rough triangle meshes tested, the analytic wheel with
`task.collision=newrl` stepped 1.56–2.33× and 1.28–1.49× faster,
respectively, than a 32-sided hull sampled from the same profile. Both used
the MuJoCo Warp solver. NewRL handled the analytic wheel–terrain pairs
and delegated the hull–terrain pairs to Newton. Treat these results as a
baseline for this detector and workload.

1. **Find what dominates on each terrain.** Profile cache hits, candidate
   triangles, direct face contacts, convex queries, and emitted contacts.
   Compare AS2W and M20S at 2,048 and 4,096 worlds with the same geometry,
   reset seed, and action trace. Measure collision and solver time in a
   separate eager pass and report captured step time. Use flat, mixed, and
   rough meshes to check the current 10% coplanar threshold. See the
   [benchmark guide](../benchmarks/README.md).
2. **Reduce triangle visits where they dominate.** Merge connected coplanar
   triangles into collision patches or index those patches above the
   triangle BVH. Preserve boundaries, holes, material boundaries, and sharp
   features. Mixed terrain may benefit from selecting the fast path per
   patch if the extra dispatch and storage pay for themselves.
3. **Specialize remaining contact queries if profiling warrants it.** For
   separated cores, the closest distance from the wheel's disk to a triangle
   minus the sweep radius gives clearance. Try direct disk–edge and
   disk–vertex queries when the convex fallback dominates. Keep the convex
   query for overlapping cores and ambiguous witnesses. For generated stairs,
   benchmark wheel–box separately before adding a dedicated kernel.

Validate each change against the infinite plane and several tessellations
of the same surface, then check a ramp seam, stair nose, and concave valley.
Track axle-height ripple, lateral impulses, normal continuity, and contact
counts. Check winding and boundaries on reconstructed meshes, and verify
that contact and constraint buffers have room during batch benchmarks.

## Robot asset cache

See the [robot contribution guide](robots.md) for adding robot definitions
and asset recipes to NewRL or a research project.

Robot bundles are fetched and cooked lazily into `.cache/robots` under the
NewRL checkout (`ROBOT_MODEL_DIR` overrides this location). Complete bundles
are reused offline, even after recipe or assetx source changes. Missing or
incomplete bundles are cooked automatically. To apply recipe changes, rebuild
the selected robots explicitly:

```sh
newrl assets rebuild spot as2w
```

Robot names are `g1`, `spot`, `as2`, `as2w`, `as2w_sphere`, and `m20s`.
Rebuilding may fetch vendor sources through assetx's separate vendor cache.

## Passive objects and per-world variants

Run the tabletop example to see a G1 and a fixed four-legged table in each
world. The four default worlds include all three tabletop shapes (box, sphere
and cylinder). Steel simulates the mixed primitives, and every transition
earns one survival point.

```sh
newrl play task=G1Tabletop
```

Add named configs to `EnvironmentConfig.objects`. A box, sphere, cylinder,
chair, or table has one rigid body. Positions are in meters and orientations
are XYZW quaternions. Articulated fixtures, such as the door and the drawer
cabinet, are robots; see [Articulated fixtures and mechanisms](#articulated-fixtures-and-mechanisms).

```python
from dataclasses import replace
from newrl.tasks.locomotion.configs import G1LocoFlat
from newrl.assets.objects import BoxConfig, ObjectVariants, TableConfig
from newrl.sensors import ContactSensorConfig

task = replace(G1LocoFlat(),
    num_envs=32,
    objects={
        "parcel": ObjectVariants((
            BoxConfig(position=(1, 0, 0.2)),
            BoxConfig(position=(1, 0, 0.2), half_extents=(0.2, 0.1, 0.15)),
        ), weights=(3, 1)),
        "table": TableConfig(position=(2, 0, 0)),
    },
    object_seed=17,
    output_physical_fields=(("parcel", "body_pose_w"), ("parcel_touch", "loaded")),
)
task.sensors["parcel_touch"] = ContactSensorConfig("robot", ".*wrist.*", counterpart="parcel")
```

For a rigid or articulated USD, use `USDObjectConfig(asset=path)`.
The default preserves the asset's root attachment. Set `fixed=True` or
`fixed=False` to request a fixed or floating base on import. Projects can
supply a config with a `build() -> newton.ModelBuilder` method and resolve
their own assets there. Use body and joint labels that remain stable across
variants. Scalar joint observations and reset overrides address hinges and
slides by entity order. Free-root pose and twist overrides require one free
root. Model defaults apply on reset and velocities default to zero. Object
motion participates in selective reset and stateless replay. Only robots
consume action columns. Goals and task progress belong in the MDP state.

### Heterogeneity support

The scene samples each object's variant at construction using `object_seed`.
Inspect `scene.object_variant_ids[name][world]` for its index. Resets keep
that assignment. Replay requires the same scene layout and assignment.
Without variants, Newton replicates one template in bulk. With variants,
NewRL builds each asset once, caches templates for the sampled combinations
and adds the selected template to each world.

All variants of a named object must share ordered body and joint names, joint
types, connectivity, DOF dimensions and articulation boundaries. This keeps
entity tensors, policy inputs and per-world simulator checkpoints rectangular.
Mass, density, friction, geometry dimensions and initial poses can differ.
With shape friction randomization, each world exposes its matched shapes in
model order. Shorter rows have trailing zeros in the physical snapshot.

| Backend | Geometry across worlds |
| --- | --- |
| Steel | Each world supplies its own shapes. A single-body chair assembled from six boxes can share a batch with a single box. Steel groups articulation work by size internally. NewRL currently requires matching articulation topology for its batched state API. |
| MuJoCo Warp | Corresponding primitive slots must match body, type, contact dimension and priority. Primitive sizes can vary. Newton can pad missing mesh slots. Native MuJoCo contacts also require compatible collision flags, groups and exclusions. Padding has restrictions with explicit MuJoCo contact pairs. |

For topology heterogeneity, a future design would need per-world entity
bindings with validity masks or separate batches per topology, along with
corresponding observation, action and checkpoint layouts. Backend geometry
support alone does not supply those task-level contracts.

## Articulated fixtures and mechanisms

Every articulated entity with drives is a robot. A fixture is a robot
without action channels: its drives hold their nominal targets, and a task
may still add action components for it. `RobotConfig.asset` accepts a USD
path or a procedural asset whose `build(builder, xform)` adds the
articulation. Procedural assets inherit the robot's contact and joint
defaults and, like USD imports, disable self-collision unless
`self_collision_groups` allows it.

The `door` robot factory builds a fixed frame, a `hinge` about +Z on the
panel's -X edge, and a lever `handle` about +Y. Positive hinge angles swing
the panel toward +Y; pressing the lever down gives a negative handle angle.
The handle's drive is a return spring and the hinge has viscous damping.
Customize the geometry with `door(DoorAsset(width=1.0), position=...)`
inside your own importable factory.

The `drawer` robot factory builds a fixed carcass with `DrawerAsset.num_drawers`
stacked drawers (two by default, `drawer_0` at the bottom). Each
`slide_<i>` is prismatic along +X, out of the cabinet front, from shut (0) to
`DrawerAsset.travel`. Each drawer has an overlay face with a bar handle
along Y. Slides have viscous damping and no lock. By default a `Snap` holds
shut drawers; pass `drawer(snap=None)` for free slides.

```python
from dataclasses import replace
from newrl.assets.robots import door
from newrl.tasks.locomotion.configs import G1LocoFlat

def front_door():
    return door(position=(2.0, 0.0, 0.0))

task = G1LocoFlat()
task = replace(task, robots={**task.robots, "door": front_door},
               output_physical_fields=(("door", "joint_pos"), ("door", "latch_locked")))
```

Mechanisms add stateful behavior that drives cannot express. A robot
declares them in `RobotConfig.mechanisms`; the scene binds each one to its
robot as `scene.mechanisms["<robot>.<name>"]`. A mechanism

- keeps per-world state in the simulator checkpoint
  (`mechanism:<robot>.<name>:<field>`), so stateless steps, branching, and
  partial resets are exact;
- advances inside the captured physics loop on every substep and adds
  generalized forces to `Control.joint_f`, which MuJoCo Warp and Steel both
  apply, without host synchronization or model changes. The scene clears
  every mechanism-owned DOF first, so mechanisms on the same joint sum;
- resets selected worlds without sampling randomness (a task that varies
  mechanisms per episode owns that in `mdp_state`);
- publishes readings as physical fields of its robot.

`Latch(held, trigger, release)` holds the `held` joints at their nominal
(shut) positions with a clamped PD force while locked. It releases once the
`trigger` joint is displaced at least `release` from nominal in either
direction, and locks again when every held joint is within `relock` of shut
and the trigger is back below `release`. Its state is the boolean field
`<name>_locked`, `("door", "latch_locked")` for the door. The holding force
is explicit, so keep `stiffness * sim_dt**2` small relative to the held
joint's inertia.

`Snap(joints, engage, force)` is adhesion without memory. Within `engage` of
shut, each joint is pulled toward shut with `force * (1 - distance / engage)`
plus viscous `damping`. Opening a shut joint takes about `force` (newtons for
slides, newton-meters for hinges), and a joint released inside `engage`
snaps shut. Place shut at a joint limit so the limit absorbs the pull. The
drawer default is `engage=0.01`, `force=20.0`, `damping=20.0`. A snap adds no
checkpoint fields and no physical fields.

## Spatial observations

Height maps (`HeightMapObservation`), depth (`DepthCameraObservation`) and RGB
(`RGBCameraObservation`) are spatial terms with shape `[C, H, W]`. Height is
terrain Z minus the mounting body's Z, clipped to ``clip`` (default
``(-1.5, 1.5)``). Height and
depth return FP16, in meters, followed by an optional validity channel; RGB
returns uint8. An observation group is either all vector terms, flattened and
concatenated into one vector as before, or all spatial terms concatenated
along channels into `[sum C, H, W]`. Spatial terms in one group need equal
`H`, `W` and dtype; mixing kinds or shapes raises. A spatial group's mirror
reverses its width (last) dimension and negates any lateral coordinate
channels. Request a spatial group on its own with
`env.observation_symmetry_transform((name,))`. `AnymalHikingTrack` exposes its
trail scan as the spatial group `extero`. Learners that only concatenate
vectors (`group_width`) reject spatial groups; PPO and PPO SymAug encode them
(see the [training reference](training.md#spatial-observations-in-ppo)).

### SpatialRT in Office

Use the optional SpatialRT backend for Spot's head camera on CUDA. The
first run needs `nvcc` for the renderer. Newton remains the default.

```sh
uv run --extra spatialrt newrl play 'task=SpotLocoOffice(cameras=(rgb,depth),camera_backend=spatialrt)' task.num_envs=4 viewer=none steps=10
```

The camera bakes the Office terrain mesh into shared RGB-D cubemaps at
startup. It selects walkable points about a metre apart on both floors
and the stairs and places probes 0.72 m above them. The default layout
uses 629 probes at 128 pixels per face edge, about 413 MiB of RGB and
depth data. Adjust `task.sensors.head.face_resolution` for detail and
`task.sensors.head.max_scratch_cams` for the dynamic rendering batch size.

The bake uses matte shading and a sky colour. Depth near occlusions and
thin furniture is approximate. Moving visuals must be identical meshes
across worlds. The camera simplifies those meshes to fit SpatialRT's
per-tile triangle limit. Physics uses the original geometry. Each capture
renders only due worlds, which requires synchronizing the selection with
the CPU and disables reset graph capture. Physics graph capture is unchanged.
The existing `extero_rgb`, `extero_depth` and `head.frame_index` fields
keep their usual formats.

### OptiX for static scenes

On Linux x86-64 with an NVIDIA GPU, run the Office camera with

```sh
scripts/optix.sh -m newrl.cli play 'task=SpotLocoOffice(cameras=(rgb,depth),camera_backend=optix)' task.num_envs=4 viewer=none steps=10
```

The launcher enables the OptiX extra on Python 3.13 and overlays NVIDIA's Warp
1.19.0 CUDA 12.9 wheel for this command. The installed OptiX compiler rejected
the CUDA 13.4 build's ray argument types. Both wheels share the Warp version,
so the launcher also separates their compiled kernel caches. Allow time for the
first physics compilation. Ordinary runs keep their default Warp dependency.

`OptixCameraConfig` follows the body mount, timing and observation conventions
of `CameraConfig`. It traces a shared static triangle mesh. Moving bodies,
including the camera carrier, are invisible. All triangles are opaque.
Office uses matte terrain shading. For textured scenes, pair
`MeshTerrainConfig(source=folder / "collision.ply")` with
`OptixCameraConfig(surface=str(folder / "optix/surface.npz"), outputs=("rgb", "depth"))`
on the appropriate robot body. Keep both files in the same world frame.
See the [interior cooker](../tools/interiors/README.md) for bake and benchmark commands.
