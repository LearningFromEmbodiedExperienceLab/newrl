# Training and learner reference

## Logging, checkpoints, and distributed runs

The training dashboard refreshes up to four times a second and on the final
iteration. The header shows global frames, steps per world, ETA and throughput.
Total throughput includes learner updates. Rollout throughput covers collection.

Episode statistics describe the last closed window, including warmup. Signed
changes compare consecutive windows. When no episodes finish, the dashboard
still reports reward per step and omits return, length and ending rates.
Reward terms are ranked by absolute mean contribution per step. Ending rates
are fractions of completed episodes and can overlap.

The learner panel shows current update metrics. The rollout panel keeps the
latest sampled timings, labeled with the reporting step, in milliseconds per
batched step and percent of rollout time. The physics graph includes collision
and solver work. Wider or taller terminals show more terms and task diagnostics.
Redirected output stays on one line per update. The GPU
row is `used/total` in GiB, then PyTorch live memory, PyTorch cache, memory
outside that allocator, and replay when the learner has one. Replay is already
included in the PyTorch figure. Checkpoint
saves print above it. Set `status=false` to restore the full one-line metric
log and Warp's per-kernel load messages. The same switch applies to `newrl play`
and `newrl play-timeline`.

### Monitor

Training writes local run files beside the checkpoints:
`run.json`, `metrics.jsonl`, `heartbeat.json` and `notes.json`. Start the
dashboard on the training host with `uv run newrl monitor serve`. It binds
`127.0.0.1:8765` by default. If that dashboard is already running, `serve`
reports the URL and restarts it so the new process picks up code changes. The fleet table shows live, stalled, finished and
untracked runs, with a progress bar from the current iteration and the
configured iteration count. Opening the dashboard shows a progress bar while
the fleet loads each run and its disk usage. Select runs to plot metrics in sections grouped by
name prefix, pin a chart to keep it at the top, and use hover highlight.
Each chart has its own axis limits and linear or log scale, with readable
ticks and grid lines. `env_frames` and `iteration` can share one chart when
the selected runs use the same frames per iteration. Selecting `wall_time`
clears those two axes. `wall_time` is elapsed process time from the first
logged metric. Opening Plots shows a progress bar while configs, series, and
charts load. Plots also compares the selected runs' configs and
defaults to showing only the keys that differ. **Accessibility** sets chart font size, line width,
contrast, colorblind-safe colors, and the grid. **Watch** starts `newrl play-attach` and opens the viewer
through the dashboard at `/watch/<run_id>/`, so one SSH tunnel to port 8765 is
enough. The fleet shows disk used by each run, including its evaluations, and
the header shows the total run storage and free space. Select runs with the
row checkboxes, **Select all**, or **Deselect all**. **Delete selected**
removes the selected finished, stopped, crashed, or untracked runs after
confirmation. Live runs cannot be deleted.

Agents can query and annotate runs without the UI:

```sh
uv run newrl monitor list --json
uv run newrl monitor storage
uv run newrl monitor show abcd1234
uv run newrl monitor delete abcd1234 --yes
uv run newrl monitor tag abcd1234 seed-3 c51
uv run newrl monitor note abcd1234 "stopped after 0% eval" --author agent
uv run newrl monitor campaign jump-v3 --title "Two-foot rhythm" --conclusion "0% at 10k"
```

Use `logger.campaign`, `logger.group`, `logger.tags` and `logger.name` to label
a run. `logger.group` still defaults to the task name. `logger.campaign`
defaults to that group. Set `logger.trackio=false` to write only the monitor
files. `logger.enabled=false` disables both.

### Trackio

Training also logs locally to the `newrl` Trackio project by default. Start the
Trackio dashboard on the training host with `uv run trackio show --project newrl`. Trackio uses
`$HF_HOME/trackio` by default. To change the location, set `TRACKIO_DIR` to the
same directory for training and the dashboard. Leave `TRACKIO_SPACE_ID` and
`TRACKIO_SERVER_URL` unset for local logging. NewRL disables Trackio's extra
CPU, GPU and console collection. Only rank zero writes metrics.

If a shell-wide SOCKS proxy interferes with the dashboard's local connection,
start just the dashboard without proxy variables.

```sh
env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy -u HTTPS_PROXY -u https_proxy \
  uv run trackio show --project newrl --host 127.0.0.1
```

Use `logger.project`, `logger.group` and `logger.name` to change the project,
task group and display name. Each name starts with the local checkpoint run ID
followed by the requested name or the task, algorithm and UTC timestamp.
Set `logger.enabled=false` to disable logging. Checkpoints still save locally.

Each episode window and each update gets its own Trackio step. Both
`iteration` and `env_frames` accompany every row, so multiple episode windows
within an update remain distinct. Use the suggested axes below for comparisons.

| Section | Suggested axis | Metrics |
| --- | --- | --- |
| `learning` | `env_frames` | Episode return and length, reward, and termination and truncation rates |
| `performance` | `iteration` | Rollout, update, and iteration time in ms, throughput in environment steps/s, and sampled GPU memory in MiB |
| `reward_episode`, `metric_episode` | `env_frames` | Mean of completed episode sums per term |
| `reward_active`, `metric_active` | `env_frames` | Mean over active transitions per term |
| `episode_native`, `episode_prior` | `env_frames` | SAC episode counts, return, length and optional success by reset origin when prior resets are enabled |
| `endings` | `env_frames` | Individual termination and truncation causes |
| `diagnostics` | `iteration` | Learner metrics such as KL and losses |

`episode_log_interval=500` reports every 500 environment control steps, including
warmup. One step advances all worlds on all workers. With 4096 worlds in total,
the first report is at 2,048,000 frames. Windows can cross update boundaries;
only complete windows are logged. Losses and performance still log every update.

`learning/episodes` is cumulative. `learning/episodes_in_window` counts the
episodes used for the current return, length and ending rates, including their
full histories if they started earlier. If none finished, those averages and
rates are omitted. Active means still appear for terms with samples. Termination
and truncation can coincide, so their rates need not sum to one.

A reward or metric term can return a tensor for all steps or a pair
`(value, active)`. Both have shape `[*batch, 1]` on the same device and
`active` is boolean. Include zero-valued failures in the mask when they
represent valid attempts. For example, a terminal success term can return

```python
final = state["episode_step"] + 1 >= horizon
return (final & success).float() * 10, final
```

The mask affects only the active mean. Raw values determine episode sums
and training rewards. A window with no active samples omits that mean.
Workers pool sums and counts before division. With 80 successes in 100
attempts, both reward charts show 8 for the example above. A separate
unit-valued success metric reports 0.8. For prior starts, length counts
actions executed after restoration and return excludes the demonstration
prefix. Compare `episode_native/success` across runs with different reset
probabilities.

`env_frames` counts transitions across all workers, including learner warmup.
`iteration` counts completed training updates starting at one. Rollout
throughput covers collection. Training throughput includes collection, episode
statistics, and the update, excluding Trackio logging and checkpoint saves.

Off-policy learners also log `performance/replay_mib` on every iteration: the
GPU memory held by the online replay buffer and any GPU-resident prior archive.

### Rollout timing

Overall rollout and update timing is always on. With physics graph capture,
rank zero also samples 16 control steps every 500 steps, starting after learner
warmup and 32 settling steps. Set `rollout_profile_interval=0` to disable
sampling. Eager simulation defaults to off; set `rollout_profile_interval=500`
to opt in. Change `rollout_profile_steps=16` to adjust the sample length.

Trackio records `timing/*_ms` (milliseconds per batched control step) and
`timing_share/*` (percent of sampled rollout time) alongside `env_frames`.
CUDA events span policy action selection through carry preparation, including
stream idle time while waiting for the host. These are not kernel utilization
figures. Events are reused and read after the existing rollout synchronization.
Samples accumulate across collections and are reported at the update boundary.
The full rollout wall timer also includes work outside the control loop.

- `policy_act` includes policy input processing and sampling. PPO's successor
  critic evaluation is part of `record`.
- `physics_graph` includes all captured substeps, including collision, solver,
  actuation, applied forces and contact sensing. In eager mode, external
  detectors expose `collision` and `solver` separately. Native MuJoCo reports
  `solver_including_collision` because detection runs inside the solver.
  Eager timings cannot be used to partition a graph measurement.
- `mdp` covers the MDP transition and output assembly. Environment transitions
  use `torch.compile` by default; set `task.compile_mdp=false` for eager mode.
  This is independent of physics graph capture and policy compilation.
- `policy_guard`, `step_guard` and `record_guard` check policy outputs, environment
  inputs and outputs, and recorded transitions for non-finite values.
  `capacity_guard` checks for dropped constraints.
- `reset_selection` finds finished worlds. `reset` resets the simulator, MDP and
  learner carry for them. `carry` prepares the next decision and copies reset
  rows. Rare resets and periodic sensors can skew short windows. `other` is
  the residual time between measured regions.

In the Performance section, you can overlay `rollout_ms` and `update_ms`
in one panel. Use separate panels for the `*_peak_allocated_mib` series
(PyTorch allocator peaks) and the `*_device_used_mib` series (whole-device
usage at phase boundaries, including other processes). Both memory series
come from rank zero and appear only on sampled iterations. Trackio records
detailed stage timing and memory samples as individual scalar series under
`profile/` and `memory/`.

The trainer saves a local checkpoint every 250 completed updates under
`<newrl-root>/outputs_train/<task>/checkpoints/<UTC-start>-<run-id>/`, regardless
of the working directory. The UTC timestamp uses `YYYYMMDD-HHMMSSZ`, so run
folders sort by start time. Set `checkpoint_interval=<updates>`
to change the cadence or `checkpoint_interval=0` to disable saves.

### Resuming a run

Start a new run from a checkpoint with:

```sh
newrl train resume=run:<run-id>:5000 algo.lr=1e-4 algo.action_grad_clip=3
```

`resume` takes the same path or `run:<run-id>[:<iteration>]` as playback. The
checkpoint supplies the whole configuration, including the task, algorithm,
seed and logger project, and other overrides apply on top. It cannot be combined
with `+exp=`. Repeating `algo=<preset>` restarts from that preset's defaults, and
the algorithm type cannot change. `iterations` stays the total number
of updates, so raise it to extend a finished run. The new run has its own ID and
checkpoint folder, continues the parent's `iteration` and `env_frames`, and
records `parent_run` and `parent_iteration` in its Trackio config.

Networks, optimizers, normalizers and `alpha` come from the checkpoint. Overrides
of optimizer settings such as `algo.lr` replace the saved ones, but overrides
that only set an initial value, such as the initial `alpha`, have no effect. Every
world restarts, and random streams and replay are not saved. Off-policy learners
refill replay with `algo.warmup_steps` steps of the loaded policy, so a resumed
run is a branch, not an exact continuation.

### Code version

Each run records the Git commit of NewRL and every other editable package in its
environment, such as Newton or a research project, under `code` in its Trackio
config. `patch_sha256` identifies uncommitted changes. The patches are saved with
`versions.json` in the run's `code/` checkpoint subfolder and cover tracked files
and untracked, unignored Python files. Restore a version by checking out its commit
and running `git apply <package>.patch`.

### NaN guard

Training stops with `NonFiniteError` when a NaN or infinity appears. The guard
is on by default and checks three boundaries: every policy output, every
environment reset and step (action input and all outputs), and the learner
metrics, parameters and buffers after each update. The error names the
offending fields and worlds. For environment failures it also reports the
largest action magnitude in those worlds, and the action and joint state of the
first one. Values are never replaced or masked.

Checks during collection do not wait for the GPU. Each control step leaves one
flag that is read when it arrives, at most `nan_guard_delay` steps later
(default 4), and all of them are read before the learner updates. The error
states which collection step failed and reports the earliest failed check. A
bad value may reach the simulator or replay storage in those few steps, but
never an update. `nan_guard_delay=0` checks every boundary immediately, before
the value goes further. Playback, evaluation and the stateless API always do.
Prior replay archives are always rejected if they contain non-finite values.
The environment step also raises `SolverCapacityError` when the solver dropped
constraints for lack of capacity (Steel's `articulation_constraint_max`).
Set `nan_guard=false` to disable the checks. An immediate check costs one host
synchronization.

A learner may implement `reset(carry)`, which fills its own carry fields on an
environment reset observation. The trainer calls it once after `env.reset()`,
the collector and the play loops call it for every partial reset, and each
copies only the worlds it reset. This is how a recurrent module keeps its
state in the carry instead of inside the module: `act` reads the state from
the root and writes the successor under `next`, which `step_` preserves.
Fields a learner does not claim are zeroed for reset worlds instead.

With [captured partial resets](simulation.md#captured-partial-resets), the
collector passes the device `done` mask directly after recording the true
successor. Even an empty mask goes through the graph, because skipping it
would make the host wait. With `nan_guard_delay=0` the host already waits
in the record guard, so the collector checks for an empty mask at the same
time and skips the reset if the result is ready. Learner reset hooks should
compute fresh carry fields without mutating learner state.

`discard_unused_obs` (on by default) builds the task with only the observation
groups the learner declares: its actor and critic keys, its spatial keys, and
any group named by an optional `extra_obs_keys` on the learner config. A
learner with an auxiliary module, such as a supervised state estimator, lists
that module's inputs and targets there so they survive the pruning.

### Reward payment bounds

A reward's per-step maximum does not say how large its return can be. A success
bonus of 150 paid once has a discounted return of at most 150. The same number
paid at every step reaches 15,000 at `gamma=0.99`. A support sized for the
second leaves the first one atom of resolution. Reward terms therefore declare
when they pay:

| declaration | meaning | largest return |
| --- | --- | --- |
| `RewardBounds(low, high)` | any step | `high / (1 - gamma)` |
| `RewardBounds(low, high, max_payments=N)` | at most `N` times per episode | `high * (1 - gamma^N) / (1 - gamma)` |
| `RewardBounds(low, high, min_interval=m)` | at least `m` steps apart | `high / (1 - gamma^m)` |
| both | `N` payments, `m` steps apart | `high * (1 - gamma^(mN)) / (1 - gamma^m)` |
| `PotentialBounds(low, high, gamma)` | `gamma * potential(next) - potential(now)` | `high - low` |

A payment is any step with a nonzero reward. `low` and `high` include the
weight. A learner whose `gamma` differs from a `PotentialBounds` discount raises,
because the shaping would then change the task.

Give a large one-time reward its own group. Each group has its own value head,
and one large bound in a shared group costs the other terms their resolution.

For limited or spaced payments, the critic must observe what decides the
remaining ones, such as an already-paid flag, a count, or a cooldown. Two states
that differ only in this have different values, and no check can detect that the
observation is missing.

With `nan_guard=true`, the stateful environment counts payments per world and
raises `RewardBoundsError` when a term pays more, or more often, than declared.
A world restored mid-episode counts from the restored state. Imagined and
stateless rollouts are not checked.

### PPO backbones

The default `algo.backbone.kind=mlp` preserves the dense MLP. Select
`residual` for two projections with the configured activation, or `swiglu`
for a packed SiLU gate and value projection followed by a down projection.
Both use `algo.backbone.inner` for the intermediate width. The residual
stream starts with a linear input projection. Each repeated hidden width
adds a block. A change in width adds a dense projection with LayerNorm and
activation. The block input and final residual output use
`algo.backbone.norm=layer`, `rms` or `none`.

For `ppo_shared` these choices affect only the shared trunk. For `ppo`
and `ppo_symaug` they apply independently to both networks. Each residual
network needs at least two adjacent equal widths.

```sh
uv run newrl train task=G1LocoFlat algo=ppo_shared task.num_envs=4096 \
  algo.backbone.kind=swiglu algo.backbone.inner=176 algo.backbone.norm=rms
```

### PPO gradient signal-to-noise ratio

With `algo.gradient_snr=true` (default), the final epoch of each update
reports `diagnostics/actor/grad_snr` and `diagnostics/critic/grad_snr`.
Shared networks also report `diagnostics/trunk/grad_snr`. Each includes
its own spatial encoders. The trunk measures the combined loss gradient.

For N equal-sized minibatches let g be the mean of their gradients.
The reported ratio is the L2 norm of g divided by the square root of the
sum of the per-coordinate sample variances, with a denominator floor of
1e-8. One minibatch gives no variance estimate and omits the metric.
The diagnostic uses synchronized gradients before clipping and needs no
extra backward pass or gradient collective. Set `algo.gradient_snr=false`
to skip the extra vector sums and reductions.

Parameters move between minibatches, so the measured noise includes optimizer
drift. Compare trends with matching minibatch sizes, epoch counts and worker
counts. Interpret a drop alongside return, entropy, gradient norm and KL.
SNR alone cannot establish that a network has lost plasticity.

### Vector observation normalization

PPO, PPO SymAug, Shared PPO and GenPO use exponentially weighted vector
moments by default (`algo.observation_decay=0.9999`). The first rollout uses raw inputs.
Actor and critic keep the same statistics from collection through the last
optimization epoch. Each then incorporates the real decision observations
once, excluding mirrored copies and bootstrap states. Workers pool sums,
squared sums and counts at this boundary. No vector statistics need to
synchronize at individual environment steps.

The change of input scale still occurs outside PPO clipping and the reported
optimizer KL. Each rollout retains `observation_decay ** update_every` of
prior statistics. With 32 steps per rollout the default gives a half-life
of about 217 updates, allowing scaling to adapt as a curriculum advances.
Set `algo.observation_decay=1.0` for cumulative moments that weight every
sample equally. Spatial encoders and return normalization have separate statistics.

### Shared PPO

Select `algo=ppo_shared` for a memoryless actor and critic sharing spatial
encoders and a `shared_hidden=[512,512]` MLP. Each head has a private
256-unit hidden layer. The defaults give both heads the same proprioception,
privileged information, commands and available spatial observations.

The trunk sees the intersection of `policy_obs_keys` and `critic_obs_keys`
in policy order. At least one vector group must be common. Each head receives
its remaining vector groups after the trunk. A shared attention encoder can
only query from common vectors. To withhold privileged observations from
the actor and enable the same mirror loss as PPO SymAug, run

```bash
uv run newrl train task=AS2LocoParkourPerceptive algo=ppo_shared \
  'algo.policy_obs_keys=[proprio,command]' algo.symmetry_coef=1.0 \
  algo.num_minibatches=16 algo.num_epochs=4 algo.clamp_reward=true
```

Use `algo.shared_encoders` for shared spatial groups. Assigning a group in
`policy_encoders` or `critic_encoders` removes it from the shared trunk.
For example, `algo.critic_encoders.depth=cnn` makes depth critic-only.
Assigning the same group to both private mappings builds independent branches.
Private encoders may query all vectors visible to their head. In evaluation
mode the actor can run without critic-only inputs.

Both losses backpropagate through the shared trunk. One optimizer clips
the joint gradient once. Each shuffled minibatch includes paired reflections
for the actor and critic, including their private inputs. All observation statistics stay frozen through
collection and optimization, then update from the rollout. Continuing rows
reuse the following decision's value. Episode endings and the rollout boundary
evaluate their true successors before reset or optimization.

### Spatial observations in PPO

For A2 and Spot, see [gait commands and training](gaits.md).

For the AS2 obstacle curriculum and a tested PPO command, see [AS2 parkour](parkour.md).

PPO and PPO SymAug route vector groups (`algo.policy_obs_keys`,
`algo.critic_obs_keys`) into one normalized vector, as before. Spatial groups
listed in the ordered `algo.policy_encoders` and `algo.critic_encoders`
mappings each get independent per-channel normalization. The default CNN
branches produce 128 features for `extero` and 64 for `depth`, both with
strides 2, 2. Choose the architecture per group, for example
`algo.policy_encoders.extero=cnn 'algo.policy_encoders.extero.channels=[8,16]'`
or `algo.critic_encoders.depth.features=128`. The first stride reads
every cell but keeps a coarser grid, which cuts most of the convolution cost. Set
`'algo.policy_encoders.extero.strides=[1,2]'` (and the same for the critic) to keep full
resolution in the first layer. A mapping can also select
another spatial observation by name, such as `algo.policy_encoders.extero_rgb=cnn`.
PPO and PPO SymAug remain feedforward. Checkpoints must use the mapping schema.
Project presets can register in both the `policy_encoder` and `critic_encoder`
groups. Each encoder receives the normalized grid and the corresponding
normalized vector, including their reflections in the SymAug actor pass. Their features
are concatenated after the vector input of the actor or critic trunk (late
fusion). Listed groups the task does not define are skipped, so blind tasks are
unchanged.

Rollouts store spatial groups once, raw and in their compact dtypes, under
`extero/<group>`. PPO computes decision and successor values with frozen
critic statistics during collection, retaining scalar predictions for GAE.
The update refreshes critic statistics from decision observations and reports
policy gain and explained variance from the final epoch minibatches. Policy-side spatial
statistics stay frozen while acting and during the update, and refresh from the
batch only afterwards, so the first PPO ratio is one for original samples. Critic-side
statistics refresh at the start of the update, like the critic's vector
statistics. PPO SymAug reflects each spatial group's width before normalization for
both heads. For XYZ scans it also negates the lateral coordinates.
GenPO, SAC, Qflex and SuperMimic do not encode spatial groups: listing one in their
`*_obs_keys` raises, and an unlisted `extero` group is simply unused.

Select Gaussian PPO with `algo=ppo` or the GenPO++ flow policy with
`algo=genpo`. GenPO adapts the actor learning rate toward `algo.desired_kl`
using augmented KL. Set `algo.capture_update=true` to capture each CUDA PPO
or PPO SymAug minibatch after warmup. GAE, reward and observation statistics,
and minibatch shuffle stay on the host. For `ppo` and `ppo_symaug`,
`algo.compile_update=true` (default) compiles the forward pass and loss of each
CUDA minibatch, and `algo.amp=bf16` (default; `none` for FP32) runs the actor and
critic trunks in BF16 on CUDA. Their output layers, the loss and the parameters
stay FP32. Collection uses the same precision as the update, so the PPO ratio
starts at one up to rounding.

For left–right symmetric tasks, set `algo.symmetry_augmentation=true` with
SAC, Qflex or the project learners SAC-LQL, SAC-HQL and QF3. The default is
off. Each sampled window is paired with its reflection after any hindsight
relabeling and before normalization. The actor and critic train on both
orientations. Each configured batch of B windows therefore trains on 2B
windows, with unchanged replay capacity and optimizer step count. Prior
windows are paired in the same way. Observation statistics still come from
real collection. This option adds no auxiliary loss.

All actor and critic groups and the action layout must support reflection.
Enable this only when reflection preserves dynamics, reward group totals
and episode endings.

Select online SAC with `algo=sac`. Set `algo.critic=scalar`, `c51` (default),
`classification` or `quantile` to choose the critic loss.
`quantile` predicts `algo.num_atoms` return quantiles with the plain quantile
loss and needs no value support; its loss compares all pairs, so use about 32.

SAC maintains an ensemble with
one value head per reward group, plus a final head for the soft entropy bonus.
Task heads learn their reward groups only. The entropy head earns no reward and
accumulates the bootstrapped bonus `-alpha * log pi * entropy_scale`. The actor
and Qflex's action ascent maximize the soft value: every task head converted to
one unit (`Q * D * (1 - gamma)`, optionally normalized; see below), so each
reward group keeps its true weight, plus the entropy head.
For SAC, Qflex, LQL and HQL, `critic/value_mean` averages the predicted task
Q of recorded online actions. `critic/prior_value_mean` does the same for
demonstrations, including partial trajectories. Online transitions collected
after a prior reset still count as online. Both means average over critics
and valid positions, and each appears only when its source is sampled.
The difference between these means includes differences in visited states.
`prior/online_advantage` compares policy actions on prior states with
recorded returns and is omitted when the sampled batch has no complete
prior returns. Check `prior/return_complete_fraction` for coverage.
`prior/action_advantage` subtracts the critic estimate of the recorded
action at the same state. `prior/bootstrapped_advantage` compares against
recorded returns extended at incomplete boundaries with a discounted
target-critic estimate using a sample from the target actor. Positive
values favor the policy. Both alternatives can inherit critic error.

Both means, `critic/value_terminated`, prior advantages, `nstep_bias`
and the `explore/*` gains cover task heads only. The entropy head is logged as
`critic/entropy_value_mean` in the critic's own units; the bonus is not a
reward, so no reward scale applies. Replay stores raw rewards. The critic
learns them divided by a per-group divisor `D`, logged as `reward/scale`:

- By default, `D = 1 / (1 - gamma)`, the effective-horizon scaling. Values are
  discounted averages of raw reward per step.
- With `algo.normalize_reward=true` (scalar critic only), `D` is the SuperMimic
  return-std normalizer, with the MDP's positive term bounds as the max-return
  safeguard.

Logged values (`critic/value_mean`, `critic/value_terminated`, prior
advantages, `nstep_bias`) are `Q * D * (1 - gamma)` in both modes, comparable
across runs and with Qflex.

#### Colored exploration noise

SAC and Qflex sample `a = mean + std * epsilon` with i.i.d. `epsilon` by
default. `algo.noise=pink` replaces it with temporally correlated noise, after
"Pink Noise Is All You Need" (Eberhard et al., ICLR 2023): each world and
action dimension plays a unit-variance `1 / f^beta` signal, so the marginal is
still the policy's Gaussian and only the temporal structure of the replayed
trajectories changes. The Bellman targets and entropy terms are untouched.
Qflex applies it to its Gaussian samples `a0`, before the flow or ascent.

| Field | Default | Meaning |
| --- | --- | --- |
| `algo.noise.beta` | `(1.0, 1.0)` | Spectral exponent range: 0 white, 1 pink, 2 brown. Drawn uniformly per world |
| `algo.noise.scale` | `(1.0, 1.0)` | Multiplier on the policy std, drawn log-uniformly per world. Not 1 means std is no longer the marginal |
| `algo.noise.chunk_steps` | 256 | Control steps per generated chunk, which bounds the longest correlation |

Equal range ends give every world the same value; a wider range gives each
world its own `beta` and `scale`, redrawn whenever its chunk is regenerated.
Worlds are staggered, so the draws are spread over time, and the signal
continues across episode boundaries. Example:
`newrl train task=AS2WLocoFlat algo=sac algo.noise=pink 'algo.noise.beta=[0.5,1.5]'`.

The noise state is `num_envs * action_dim * chunk_steps` floats in the learner,
allocated when it is built for `num_envs` worlds. It is not checkpointed, not
replayed, and runs inside the compiled `act`; stochastic `act` must be called
with that world count, once per environment step. SAC's n-step returns are not
off-policy corrected, so correlated noise can bias them more than i.i.d. noise;
compare `algo.n_steps=1` when tuning.

The actor's own units decide what `alpha` means. SAC's improvement step
projects the policy onto `exp(Q / alpha)`: where `Q` is locally quadratic with
curvature `H`, that projection has variance `alpha / H`. Both are in reward
units, so rescaling the rewards moves the exploration noise unless `alpha`
follows. `algo.normalize_policy_value=true` (default) divides the actor's task
values by `S`, the running std of the discounted total raw return, logged as
`actor/value_scale`. The actor then maximizes soft returns of `r / S` and
`alpha` is dimensionless, like PPO's entropy coefficient on normalized
advantages, so a value tuned on one task carries to another with different
reward magnitudes. `S` ignores the policy's own noise on purpose: dividing by
the advantage scale, about `sigma^2 H`, would cancel the curvature and leave
`sigma` without a fixed point. `S` starts at one and settles over the first
episodes, so `alpha` moves early in a run. Set
`algo.normalize_policy_value=false` to keep the actor in raw reward per step
times `1 - gamma`.

Categorical critics (`c51`, `classification`) keep `algo.num_atoms` uniformly
spaced atoms per head. Every reward term declares `bounds`: the weighted extremes
of one payment and when it may be paid. From these a reward group's discounted
return, zero included for termination, has bounds at the learner's `gamma`
(`RewardGroup.discounted_bounds`). Task heads anchor the finite ends of that
interval. See [reward payment bounds](#reward-payment-bounds). An infinite lower bound, and both ends of the
entropy head, adapt to the scalar Bellman targets of each critic update: an end
moves toward the `algo.support_quantile` (or `1 - support_quantile`) target at
`algo.support_expand_rate` when that widens the support and at
`algo.support_shrink_rate` when it narrows it, so rare outliers are ignored and
atoms move slowly. Terminal targets are never outliers: an adaptive end never
crosses zero, and it widens at once to cover every target that does not
bootstrap (a window ending in termination), then narrows at the slow rate.
Terminations are often far rarer than the quantile; without this an adaptive
end drifts past zero and every terminal target is clipped onto it, so the
critic gives states that end the episode a living value. Adaptive ends start
`algo.support_initial_span` from the opposite end, or at zero when that is
farther. Supports extend `algo.support_margin` core widths beyond each end.
`critic/value_terminated` reads 0 in a batch without terminated rows.
`critic/clip_low/<head>` and `critic/clip_high/<head>` log the target
probability mass that projection moved onto each end, and `critic/support_clip`
their sum for the worst head. An anchored end that clips means a wrong
declaration; adaptive ends clip about `algo.support_quantile`.
`critic/atoms/<head>` is the number of atoms the head's values effectively
occupy. Near one, the support is too wide to tell states apart.
`critic/support_low/<head>` and `critic/support_high/<head>` are the current
ends. Replay stores
`algo.buffer_steps` control steps per world and samples windows of
`algo.n_steps` transitions.
With `n_steps > 1`, the last critic update of each iteration logs the off-policy
gap of the replayed n-step targets on online rows:

- `critic/action_mismatch_z`: the replayed actions at t+1..t+n−1 measured in
  current-actor standard deviations, `|(a − mean)/std| / sqrt(action_dim)`. It is
  about 1 for fresh data and grows as replay ages. Unlike a raw L2 distance, it
  does not count the exploration noise as drift.
- `critic/nstep_bias` and `critic/nstep_bias_abs`: the mean and mean magnitude
  of `sum_k gamma^k * A(s_k, a_k)`. `A` is the critic's advantage of each
  replayed action over a fresh actor sample, in value-logging units. This
  estimates how far the replayed target is from the current policy's n-step
  target. It is about 0 for fresh data, even though the actions are noisy.

Qflex logs the same diagnostics. Its guided behavior makes `nstep_bias` positive
by design.
`algo.target_q_aggregation` (default `min`) reduces the critic ensemble in
Bellman targets; `algo.policy_q_aggregation` (default `mean`) reduces it in the
actor objective and prior diagnostics. Each accepts `min` or `mean`. With C51,
`min` projects the distribution of the critic with the smallest mean, and `mean`
projects the equal-weight mixture of the critics' distributions.
`algo.policy_q_source` selects the critic the actor loss differentiates:
`online` (default) uses the live critic, and `target` uses its Polyak-averaged
target (`algo.tau_critic`). The target is smoother but lags the online critic.
Qflex applies it to the Gaussian actor's loss only. Its action ascent and logged
diagnostics keep the online critic.

`algo.action_grad_clip=3` caps each sample's critic gradient in the actor's action
at three times the batch median norm. SAC, FlashSAC and the LQL and HQL variants in
`newrl-algos` support it, and it is off by default. A few states can produce
gradients tens of times the median, and more action samples do not average them
away. Entropy and bound penalties are not clipped.

`algo.critic_agreement=true` multiplies each sample's critic gradient by the cosine
similarity of the critics' gradients (the mean over pairs), and drops it when they
oppose each other. It requires `algo.policy_q_aggregation=mean`. It applies before
the clip. The presets `sac_agree_clip` and `flash_sac_agree_clip` set both options:

```sh
newrl train task=G1LocoFlat algo=sac_agree_clip
newrl train +exp=newrl-algos:jump_turn_flash_sac_agree_clip
```

`algo.actor_epochs=4` takes four actor steps on each sampled batch, reusing its
policy noise. By default each step differentiates the critic again at the moved
actions. With `algo.actor_target_step=0.03` the critic is evaluated once, and the
later steps regress the sampled actions onto targets an RMS distance of 0.03 along
its gradient, in action units. The pull toward the targets limits how far the steps
follow one critic estimate. The first step equals the plain update for any step
size, so a target step requires more than one epoch, and `actor_epochs` alone is the
control for it. The temperature still updates once per batch. With targets,
`actor/loss` contains the regression error instead of the negated value, so do not
compare it across the two losses. `actor/action_shift` logs the RMS movement of the
sampled actions before the last step. The same learners support both options:

```sh
newrl train task=G1LocoFlat algo=sac_agree_clip algo.actor_epochs=4 algo.actor_target_step=0.03
```

The temperature `alpha` tracks a target entropy of a Gaussian with std
`algo.target_entropy_sigma` per dimension. `algo.entropy_strategy` selects how it
adapts:

- `adam` (default): SAC v2's dual loss on `log alpha`, optimized by Adam with
  `algo.alpha_lr`. Its gradient is proportional to `alpha`, so Adam's
  normalization turns each update into a step of about `alpha_lr` in `log alpha`,
  whatever the entropy gap. Correcting a poor `algo.alpha_init` takes about
  `|log(alpha*/alpha_init)| / alpha_lr` actor updates.
- `log_proportional`: after each actor update,
  `log alpha -= algo.alpha_gain * (H - H_target) / action_dim`, using the
  Gaussian's exact entropy. Steps are proportional to the per-dimension entropy
  gap and independent of `alpha`'s scale, with no optimizer state. The default
  gain of 0.01 closes a gap of 2 nats per dimension at 0.02 nats per update.

Both log `actor/entropy_gap`, the per-dimension gap. A useful reference for
`alpha_init`: the temperature settles near `alpha* = 2c/sqrt(action_dim)`, where
`c` is the critic's noise cost `Q(mean) - E Q(sample)` at the target std, in
critic units. On G1LocoFlat it was about 3e-6, but that measurement predates the scale
fix above, which made critic values about 100× larger. Expect `alpha*` near 3e-4 now.

Set `algo.muon=true` to use Muon for hidden weight matrices in both the actor
and critic, with AdamW for input/output weights, biases, and normalization.
Set `algo.capture_update=true` to capture the CUDA critic and actor optimizer
updates after warmup, `algo.compile_update=true` (default) to compile the
forward/loss kernels inside each update, and `algo.amp=bf16` (default; set
`none` for FP32 throughout) for BF16 actor/critic matmuls with FP32 losses and
C51 targets. Replay sampling and prior diagnostics run outside the captured
graphs. `ppo` and `ppo_symaug` have the same three switches for their minibatches.

Select Q-guided flow exploration with `algo=qflex`:

```sh
newrl train task=AS2WLocoFlat algo=qflex
```

Qflex is NewRL's SAC with Q-guided exploration added. The critic, Gaussian
actor, temperature, target networks, n-step replay, reward and observation
normalization, value logging, Muon, residual networks, capture options and prior
data are SAC's, with the same option names and defaults, except that Qflex's
networks default to `mlp`. Gaussian samples `a0` are improved toward higher Q:

1. Take `algo.ascent_steps` (default 10) gradient-ascent steps on the online
   critic's actor objective, giving `a*`.
2. Each step moves `algo.ascent_step_size * g / rms(|g|)` (default 0.1) in
   action units. The RMS gradient norm is taken over the batch, so the step does
   not depend on reward scale, while states with steeper Q still move further.
   Total displacement per sample is capped at `algo.max_displacement`
   (default 1.0, L2 norm).

`algo.exploration` selects how the improvement reaches the environment:

| Mode | Acting (stochastic) | Acting (deterministic) | Training addition |
| --- | --- | --- | --- |
| `gaussian` | `a0` | Gaussian mean | none; exactly SAC |
| `flow` (default) | Euler transport of `a0` by the flow, `algo.flow_steps` steps (default 10) | flow transport of the mean | flow matching from `a0` to `a*` |
| `ascent` | `a*`, computed while acting | Gaussian mean | none |

- **`flow`:** the flow head starts at zero, so an untrained flow executes the
  Gaussian unchanged. Configure it with `algo.flow_architecture` and
  `algo.flow_hidden`.
- **`ascent`:** uses the critic and its observation groups while acting, but
  deterministic playback needs neither. While acting, the RMS normalization is
  taken over the worlds stepped together.
- **All modes:** Bellman targets keep SAC's target-actor Gaussian.
  `algo.entropy=false` removes the entropy bonus and temperature update, as in
  the reference Qflex. Otherwise `algo.entropy_strategy` works as in SAC.
  `algo.capture_update=true` captures the critic, actor, temperature and flow
  updates.

Every actor update logs the following, in SAC's value units (raw reward times
`1 - gamma`), on the actor-loss sample `a0`:

- `explore/noise_cost`: `Q(mean) - Q(a0)`, the value the Gaussian noise gives
  up. This is logged in every mode, including `gaussian`, so SAC runs with
  different entropy targets can be matched on it.
- `explore/ascent_gain` and `explore/ascent_displacement` (`flow` and
  `ascent`): `Q(a*) - Q(a0)` and the L2 distance from `a0` to `a*`.
- `explore/flow_gain` and `explore/flow_displacement` (`flow`): the same for the
  flow's own transport of `a0`, plus `flow/loss` and `flow/grad_norm`.

Q varies little with a single control step's action, so these gains are small
next to `critic/value_mean`. Compare them with `explore/noise_cost` instead.
With prior data, `prior/online_advantage` evaluates the action the mode would
execute. Multi-GPU training is not supported.

The flow-exploration idea is adapted from LNSGroup/Qflex; see
[its license](../third_party/Qflex-LICENSE) and the
[port notes](algorithms/qflex.md) for the differences from the reference.

SAC's actor and critic default to AA's SAC-style residual networks
(`algo.actor_architecture=residual`, `algo.critic_architecture=residual`): an
input projection, pre-norm residual blocks with two SiLU linear layers each,
and a final norm before the output head. `swiglu` replaces each block with PPO's
SwiGLU block, `x + down(silu(gate) * value)`, whose inner width is two thirds of
the trunk's so that both blocks have the same size. `mlp` selects plain LayerNorm
MLPs, which are smaller and faster to update at equal widths.

`actor_hidden` and `critic_hidden` select the block width and count: the default
actor `[384,384]` means two blocks of width 384, and the critic uses `[512,512]`.
Each tuple must contain equal widths unless its architecture is `mlp`.
`algo.residual_norm` selects `rms` (default, AA's RMSNorm) or `layer` (LayerNorm).
Muon and CUDA graph capture work with every architecture. The shared `ResidualMLP`
and `build_body` modules in `algos/common/modules.py` also serve Qflex, which
defaults to `mlp`.

Collect prior data from a checkpoint and mix it into SAC replay with:

```sh
python scripts/rollout.py checkpoint=/path/to/checkpoint.pt output=prior.pt steps=1000
newrl train task=AS2WLocoFlat algo=sac algo.prior_data=prior.pt
```

The prior archive contains chronological transitions for each world, oldest
first, as a `[world, time]` TensorDict. `ReplayBuffer.save` writes it and
`ReplayBuffer.from_rollout` reads it, and a JSON sidecar beside the archive
records its worlds, steps, action width, reward groups and field shapes for a
reader who has the file but not the run. A compact field (see `CompactField`)
is stored as its frame table, one row per refresh, with the per-step indices
into it, so an archive of camera data is as small as the buffer was and
loading never materializes a grid per step. The archive carries its own
layout, so `from_rollout` takes no layout option. Set
`algo.prior_fraction` and `algo.prior_fraction_seed` to select a reproducible
subset of worlds, and `algo.prior_data_ratio` to set their fraction in each
training minibatch. SAC computes discounted returns to each recorded episode
ending. Returns at the end of an unfinished archive are marked incomplete and
excluded from the prior advantage statistics. A truncated episode's recorded
return ends at the truncation without an estimated continuation value.

For multi-GPU training with PPO, Shared PPO, PPO SymAug, or GenPO, use one torchrun worker per GPU:

```sh
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc-per-node=4 \
    -m newrl.cli train task=G1LocoFlat algo=ppo task.num_envs=4096
```

`task.num_envs` is per GPU. The workers collect independent rollouts,
merge running normalization statistics once per rollout, and average
gradients before clipping each minibatch. Advantage normalization is local
to each worker. GenPO adapts its actor learning rate using the average
augmented KL across workers. Rank zero logs global environment frames and saves the
shared policy and optimizer. Memory profiling reports rank zero's GPU.

An experimental torchrunx launcher is available separately:

```sh
uv sync --extra torchrunx
python scripts/train_torchrunx.py 'gpu_ids=[0,1]' task=AnymalLocoFlat algo=genpo
python scripts/train_torchrunx.py gpu_ids=all task=AnymalLocoFlat algo=ppo
```

GPU indices are relative to `CUDA_VISIBLE_DEVICES`. The launcher delegates
to the built-in trainer. Use `TORCHRUNX_LOG_DIR` to select a worker log
directory (default `outputs_train/torchrunx`).

## Compilation, profiling, and symmetry

Training compiles `policy.act` by default. Set `compile_policy=false` to
run the policy eagerly. With `algo.profile=true`, PPO logs one `update` stage
per minibatch so timing stays outside the captured graph.

Set `memory_profile_iters=3` to log GPU memory on the first iteration and
three iterations after the first two warmup iterations. Set
`memory_profile_warmup` to change when that window starts. The report shows
buffer inventories, PyTorch rollout and update peaks, and total GPU memory
at phase boundaries. Total GPU readings include other processes on the device.
When sampling ends, training writes a chart to
`<newrl-root>/outputs_train/<task>/profiles/<UTC-start>-<run-id>/gpu_memory.svg`.

Use `ppo_symaug`, `ppo_shared` or `genpo` for left–right augmentation.
Each requires reflection rules for all actor and critic observations and actions.
The learner shuffles real transitions, then appends the corresponding reflections
to each minibatch. Both halves train the actor and critic with the same advantages
and returns. GenPO also reflects the flow history. Real environment frame counts
and the number of optimizer steps stay unchanged.

The reflected action keeps the original behavior log probability because a
signed permutation preserves density under the transformed behavior policy.
The current policy can assign a different probability to the reflected sample
even before the first update. The reported approximate KL includes that difference.

`algo.symmetry_coef` defaults to `0.1` and weights the optional equivariance loss.
Set it to zero to retain augmentation alone. The loss reuses the paired actor
predictions. Plain `ppo` uses only the collected samples.

## Playback by local run ID

Use `newrl play checkpoint=run:<run-id>` from the training workspace for the
latest numbered checkpoint or append `:250` to pin update 250. The run ID is
the first eight characters of the Trackio run name. A direct file path also
works. Checkpoints stay in the local output directory. For a remote trainer,
use [SSH playback attachment](viewer.md).

## G1 motion tracking

```sh
newrl train task=G1LAFAN1Tracking algo=ppo
newrl play task=G1LAFAN1Tracking
```

The tracking task lazily downloads the official G1-retargeted LAFAN1 CSVs from
[LAFAN1_Retargeting_Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)
into `.cache/lafan1` under the NewRL checkout. It retains the upstream README
and license beside the CSVs. The first run resamples the 30 Hz motions to the
task control rate (50 Hz by default), computes body poses with the cooked G1
model, and caches poses and finite-difference velocities. No mjlab installation
is required. Processing and downloads happen when the environment is built,
not when task presets are imported.

Set `LAFAN1_DATASET=/path/to/g1` to use a local directory of official CSVs,
one CSV file, or a processed NewRL NPZ. `task.mdp.dataset=/path/to/data` takes
precedence over the environment variable. Processed caches are keyed by CSV
content, model XML, frame rate, and processing version.

Resets sample a clip and a nonfinal frame, including joint and root velocities.
Reference state and per-world reset RNG are checkpointed; clip ends truncate
without crossing into another motion. The actor receives proprioception, root
velocity/height, and ten future root/joint targets. Rewards track body and root
poses and world-frame link velocities, with action-rate and soft joint-limit
penalties. Body pose rewards align reference XY/yaw to the current pelvis;
root pose rewards retain the global reference. Rewards use the decision-time
reference; endings and observations use the advanced reference. Reward weights
apply directly without timestep scaling. Algorithms or trainers own any reward
scaling, for example by the effective horizon.

Physical reset targets can supply `joint_vel` and `root_twist` alongside
`joint_pos` and `root_pose`. Omitted velocities default to zero. `root_twist`
contains world-frame COM linear velocity followed by angular velocity, matching
Newton's free-root DOFs. The tracking task converts link-origin motion
velocities to this convention before resetting.

## SuperMimic

Train the explicit generalized-coordinate world-model baseline with:

```sh
newrl train task=G1LAFAN1Tracking algo=supermimic
newrl play checkpoint=outputs_train/G1LAFAN1Tracking/checkpoints/RUN/checkpoint_001000.pt
```

Select coordinates with `algo.representation=generalized` (default) or
`algo.representation=maximal`. Both support
`algo.representation.integration=direct` (default) and
`algo.representation.integration=velocity`. Velocity integration predicts
pose corrections on top of motion integrated from the old and new velocities.
Maximal coordinates predict body and joint states independently, which removes
forward kinematics from imagination and allows the two predictions to disagree.

Tasks whose terms read passive objects, contact sensors or actuator torque list
them in the representation, since imagination must predict every field the
MDP reads. `algo.representation.objects=[box]` adds each single-body free
object's pose and twist, predicted relative to the robot root.
`algo.representation.sensor_fields` adds `(sensor, field)` readings: `force_w`
and `impact_force_w` (root frame, asinh scale `contact_force_scale`), the flags
`loaded` and `first_contact`, and the air and contact times.
`joint_torque=true`
adds the robot's actuator torque (asinh scale `torque_scale`). Sensor readings
and torques are predicted as next values, not integrated. These fields join the
outputs `prepare_task()` requests. Residual actions allow passive objects beside
the single tracked robot, and joints without an action channel, such as hand
joints that a linkage (mimic) constraint moves.

The learner collects noisy actor actions into a compact real-transition replay,
fits autoregressive physical dynamics and analytic reward consistency, then
improves a deterministic actor by differentiating through imagined transitions.
Independent value heads regress detached lambda returns. The shared MDP computes
observations, rewards, reference progression, and episode endings in both real
and imagined transitions. Real terminal successors enter replay before resets;
model-training windows stop contributing after their first episode boundary.

`algo.warmup_steps`, `buffer_steps`, `wm_window`, `wm_updates`, and `wm_batch`
control real replay and model fitting. `update_every` controls real collection
between updates; `horizon` and `imagination_batch` control imagined updates.
The imagination batch defaults to 2,048 starts with a 32-step horizon.
Imagination starts must have enough reference frames remaining. Tracking uses
differentiable fall survival for policy gradients while real environments retain
hard termination thresholds; time limits retain value bootstrap.

Observation, action, and return statistics update only from real collection.
Replay and imagination read frozen statistics. Reward normalization is enabled
by default: actor/critic rewards use the standard deviation of real discounted
returns with the reference implementation's maximum-return safeguard.
`algo.normalize_reward=false` uses raw rewards. Environment rewards remain
unscaled by timestep; model fitting also uses raw rewards.

A few imagined trajectories can produce action gradients many times larger than
the rest and dominate the actor update. `algo.action_grad_clip=3` caps each
sample's action gradient at three times the batch median, separately at every
imagined step and before the parameter gradients are formed. It is off by default.

`algo.actor_target_step=0.03` replaces the single gradient step on the imagined
return with regression onto gradient-improved actions, as in PODS and NablaPO.
Each imagined action moves along its return gradient, scaled so that the batch
RMS change is this step in physical command units (radians for position targets).
The actor then fits those targets for `algo.actor_epochs` passes of
`algo.actor_minibatches` minibatches. World-model and critic training do not
change. Combine it with `algo.action_grad_clip=3`: without a clip, one extreme
gradient can set the step scale and shrink every other sample's step.

```sh
newrl train task=G1LAFAN1Tracking algo=supermimic algo.action_grad_clip=3 algo.actor_target_step=0.03
```

The default dynamics inputs include root-frame positions of the 14 G1 tracking
bodies, in addition to invariant generalized-coordinate features and actions.
`algo.wm_observations` configures these physical observation terms independently
of the actor and critic. They are recomputed from predicted physical states
during imagination, with gradients through FK.

The optimizer defaults follow the reference explicit/simple learner: Muon for hidden matrices
and zero-decay Adam for boundary matrices, biases and normalization parameters
(`algo.optim=muon_adam`, `algo.critic_optim=muon_adam`), BF16 hidden computation
with FP32 heads/state integration (`algo.amp=bf16`), and compiled dynamics/FK.
`compile_policy` compiles collection. CUDA learner updates warm up for three
calls before capture/replay; disable these with `algo.capture_wm_update=false`
and `algo.capture_policy_critic_update=false`. `algo.compile_world_model=false`
disables model compilation; `algo.amp=none` selects FP32 throughout.
The CPU path uses eager FP32 computation without capture.

Real environment transitions use `task.compile_mdp=true` by default.
SuperMimic uses `algo.compile_mdp=true` to compile transitions for its filtered
imagination MDP on CUDA. Each owner keeps its compiled callable separately
from the MDP's eager `step` method. Set either option to `false` for eager
evaluation on that path.

Checkpoints contain the prepared task, model parameters, normalizers, all three
optimizers, and learner counters. They support ordinary playback, including a
different world count. Replay, live simulator state, and RNG streams are not
saved, so these checkpoints do not provide exact training continuation.

This version requires plane terrain and one free-root robot tree. Nonuniform
terrain and randomized physics need explicit dynamics context before they can
be modeled correctly. Latent models and learned reward-head variants from the
reference implementation are outside this baseline.

MDP evaluation uses `compute_observation`, `compute_reward`,
`compute_termination`, and `compute_truncation`. These read supplied physical
and task state without mutation; ending methods return named boolean flags.
Action-dependent rewards require an `action` entry in the supplied task state.
`MDP.step(successor_physical_state, mdp_state, action)` performs the transition:
rewards use decision-time goals/history, then task memory advances, and endings
and observations use successor memory. Tasks customize `_advance_task_state`.

SuperMimic's representation interfaces are available from
`newrl.algos.supermimic`:

```python
from newrl.algos.supermimic import SuperMimicConfig
from dataclasses import replace
from newrl.tasks.motion_tracking.configs import G1LAFAN1Tracking
from newrl.core.env import StatefulEnvironment

algo = SuperMimicConfig()
env = StatefulEnvironment(algo.prepare_task(replace(G1LAFAN1Tracking(), num_envs=4)))
learner = algo.build(env)
transition = env.reset()
state = learner.representation.encode(transition["physical_state"])
physical = learner.representation.decode(state)
memory = env.mdp.restore_replay_state(transition["mdp_state"])
```

The representation selects physical outputs independently of actor/critic
observation groups. Generalized coordinates store compact root and joint state
and reconstruct bodies with differentiable Torch FK using Newton scene metadata.
That path supports one free-root tree with fixed, revolute, and prismatic
descendants. Maximal coordinates also store nonroot body poses and twists.
Both decoders expose world-frame COM twists and projected gravity to the MDP.
Tasks declare compact `replay_fields` and rebuild derived state with
`restore_replay_state`, without advancing reference time or sampling RNG.
Custom tasks must include all persistent task/term history in this contract.
The trainer accepts an optional algorithm `prepare_task` hook and saves the
prepared task in checkpoints. Imagination binds only the actor/critic observation
groups, so unused real-environment diagnostics do not impose extra representation
requirements. Every evaluated term must declare its physical dependencies;
unsupported fields fail during learner construction.

For a version-pinned comparison of Qflex's paper, official code, and this port,
see [Qflex implementation differences](algorithms/qflex.md).
