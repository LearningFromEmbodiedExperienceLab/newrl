# Parkour with A2, AS2, Spot and AS2W

Choose a robot prefix (`A2`, `AS2`, `Spot` or `AS2W`) and append `LocoParkour`,
`LocoParkourDiverse`, `LocoParkourRoutes` or `LocoParkourPerceptive`.
Each combination builds a separate task and policy. Course geometry and
difficulty are shared, so the same overhang demands more crouching from Spot.
Spot uses filtered leg position targets. AS2W adds four wheel velocity targets
and omits the foot slip cost because a loaded wheel can roll. All AS2W
parkour presets deduct 1.0 per hip, thigh or base in loaded ground contact
each control step. Wall and ceiling contacts are excluded from this penalty.
The perceptive
presets use the same scan and depth resolutions with nominal scan heights of
0.44 m for A2, 0.32 m for AS2, 0.52 m for Spot and 0.40 m for AS2W. The A2 and Spot cameras sit 0.45 m
forward of the base origin.

Routes and Perceptive use the shared static box BVH with the MuJoCo solver.
Set `task.collision=mujoco` to restore native MuJoCo detection. Parkour and
ParkourDiverse retain their original detector. Playback uses the saved
configuration unless you select a task explicitly.

For Steel experiments on A2 Routes or Perceptive, start with
`task.solver=steel task.solver.articulation_constraint_max=512`.
The 256-row limit overflowed during A2 Perceptive policy evaluation.
Keep the capacity guard enabled and validate the contact gap separately.
Reducing it shortens the distance over which Steel can anticipate contact.

A2 uses the [Unitree MJCF](https://github.com/unitreerobotics/unitree_ros/tree/37e8cf528f1e2bded0cd615b63b7b66b6881b3cc/robots/a2_description).
The simulation uses 12 position targets scaled by 0.4 rad, stiffness 160,
and damping 4 for hips and thighs and 5 for calves. These gains and the
initial stance are simulation choices. The model uses the vendor effort
and velocity limits. The cooker separates each foot from its calf for
contact sensing and converts cylinders to capsules.

For a short run on all thirteen courses, substitute the desired robot name below.

```sh
uv run newrl train task=SpotLocoParkourPerceptive task.num_envs=2048 \
  task.terrain.seed=42 seed=42 algo=ppo_shared algo.entropy_coef=0.005 \
  algo.symmetry_coef=1.0 algo.num_epochs=2 algo.num_minibatches=16 \
  algo.clamp_reward=true iterations=300 checkpoint_interval=100 \
  logger.enabled=false memory_profile_iters=0 status=false
uv run python scripts/evaluate_parkour.py "$CKPT" --seed 511 --trials 16
```

Set `CKPT` to a saved checkpoint before evaluation. Use `newrl play
checkpoint="$CKPT"` and select **Task settings** to inspect a course and level.

The recorded results on this page used the MuJoCo solver and height-map CNN strides 1, 2.
The Parkour, Diverse and Routes tasks of A2, AS2 and Spot now default to the
[`steel_light` solver](simulation.md), and the CNN to strides 2, 2. To reproduce the older
setup add `task.solver=mujoco 'algo.policy_encoders.extero.strides=[1,2]'` and the same
strides for the critic. The evaluation script uses the solver saved with the checkpoint.

## AS2 baseline

Train a simulation policy from scratch with a 21 × 15 height map, a validity
channel, proprioception, contacts and privileged simulator readings. The actor
sees the commanded speed and a heading correction. It receives no course label,
difficulty or finish distance. The forward commands and asymmetric tracking
reward draw on [Proof-Loco](https://github.com/syw-robotics/proof-loco).

```sh
uv run newrl train task=AS2LocoParkour algo=ppo iterations=750 \
  algo.clamp_reward=true algo.num_epochs=4 'algo.policy_encoders.extero.channels=[8,16]' 'algo.critic_encoders.extero.channels=[8,16]' \
  algo.entropy_coef=0.005 episode_log_interval=25 rollout_profile_interval=0 \
  memory_profile_iters=0 checkpoint_interval=250 logger.enabled=false status=false
```

With 4,096 worlds and 32 steps per update this collects 98,304,000 transitions.
The training log prints each checkpoint path. Use the saved policy for playback
and evaluation. Set `CKPT` to the checkpoint you want to inspect.

```sh
CKPT=outputs_train/AS2LocoParkour/checkpoints/c674cbfe/parkour_cnn.pt
uv run newrl play checkpoint="$CKPT" task=AS2LocoParkour \
  task.mdp.fixed_level=7 task.mdp.fixed_course=stones num_envs=1
uv run python scripts/evaluate_parkour.py "$CKPT" --seed 301 --trials 128
```

Choose `stairs`, `gaps` or `stones`. Omit the course override and use
`num_envs=3` for one world per family. To watch the curriculum, omit the
level override too. To run headless, add `viewer=none steps=450`.

## Courses and objectives

Each course has a run-up, an obstacle section and a flat landing. The robot
starts facing world +X with small pose noise. It gets a constant forward speed
between 0.7 and 1.2 m/s for the nine-second episode. The tracking reward caps
the forward overspeed error at 0.1 m/s to allow takeoff acceleration. Lateral
speed still costs reward. Forward speed below 0.1 m/s incurs a penalty of 0.8.
PPO floors the summed reward at zero with the command above.

| Course | Level 0 | Level 7 |
| --- | --- | --- |
| Four steps up and four down | 3 cm risers | 20 cm risers |
| Two gaps | 4 cm wide | 50 cm wide |
| Four rows of stones | 2 cm gaps, level tops | 22 cm gaps, up to ±7 cm height variation |

Crossing the 5 m line upright truncates the episode and promotes that world.
A tilt beyond 60 degrees, a base below 19 cm, backing up past −1 m, or leaving
the lane by more than 0.9 m from its center terminates the episode. A failure
or timeout demotes the world. Mastering the last level sends the world to a
random level of the same family. Changes happen on explicit reset. Monitor
`train/truncation/finish`, `train/termination/course_failure`,
`train/truncation/timeout` and `train/metric_active/level`.

## Evaluation

The script balances all 24 course and difficulty combinations and counts
only the first episode in each world. A seed changes the terrain layout and
reset draws. Trials on the same tile share geometry. The stall diagnostic
flags any episode that goes one second without gaining 10 cm from its last
progress marker, even if the robot recovers. Speed error compares the mean
forward speed of each successful crossing with its command.

For the selected checkpoint, seeds 301 through 310 with 128 trials per tile
gave the following deterministic results.

| Course | Finishes | Failures | Timeouts | Trials with a stall |
| --- | ---: | ---: | ---: | ---: |
| Stairs | 10,240 | 0 | 0 | 0 |
| Gaps | 10,240 | 0 | 0 | 0 |
| Stones | 10,194 | 44 | 2 | 3 |

The weakest individual stone tile scored 88.3%. With `--flat-scan` on seed
301, replacing the measured scan with a constant flat surface and valid rays
gave zero finishes in 3,072 trials. This tests sensitivity to the observation
change. It does not measure the performance of a separately trained blind
policy. The results cover straight, simulated courses with accurate sensors.

## Direction commands and off-center starts

Use `AS2LocoParkourDiverse` to train with the same obstacles and 21 × 15
scan on a 3 m wide lane with the finish at 8 m. The extra length extends the
landing. Stone positions retain their original spread. The lateral failure
boundary is ±1.4 m. Spawns vary by ±0.6 m laterally, ±0.1 m longitudinally
and ±30° in yaw. Each episode lasts up to 750 steps (15 s).

The actor receives speed and the two components of world +X in its yaw
frame. Speed is uniform from 0.7 to 1.2 m/s. The tracking reward adds
1.5 times signed X speed divided by commanded speed (ratio limited to ±1),
0.5 times exp(−4 times squared planar speed error), and 0.2 times the cosine
of heading error. Positive speed error is capped at 0.1 m/s. The stall cost
rises linearly from zero at 25% of commanded progress to 0.8 at zero or
negative progress. It uses the preceding exponentially filtered X velocity
(0.6 s time constant, initialized to command speed). Other costs and survival
match the original task.

Use the training command at the top with `task=AS2LocoParkourDiverse`.
For stronger speed tracking substitute
`'task=AS2LocoParkourDiverse(overspeed_cap=2.0)'`.

```sh
CKPT=outputs_train/AS2LocoParkourDiverse/checkpoints/56e749d7/checkpoint_000500.pt
uv run newrl play checkpoint="$CKPT" num_envs=3
for seed in 401 402 403 404 405; do
  uv run python scripts/evaluate_parkour.py "$CKPT" --seed "$seed" --trials 128
done
```

At update 500 the default finished 15,203 of 15,360 trials including
837 of 851 starts at least 0.4 m off center facing outward by at least 20°.
Mean absolute forward speed error on finishes was about 0.072 m/s.
The stronger speed penalty (run `ee082938`) achieved 15,107 finishes and
0.017 m/s error. Each setting had one training run. The default finished
only 57.8% of the hardest stone trials on seed 401. These straight courses
test recovery from spawn offsets. They do not require routing around barriers.

## Steering around barriers

`AS2LocoParkourRoutes` and `AS2LocoParkourPerceptive` share thirteen 12 m tracks
at eight levels. Each has a 6.5 m obstacle section between two staggered
90 cm barriers. The time limit and command duration are both 1,200 steps
(24 seconds). Commands, rewards and spawn distribution follow the previous
route settings. The actor receives no waypoint or barrier metadata.
The Routes scan covers 3 m across and along the heading, with 31 × 31
samples centered 0.8 m ahead.

- `stairs` climbs eight irregular risers and descends eight. Risers reach
  17 cm and the 15 treads together cover the entire obstacle section.
- `gaps` has five gaps up to 40 cm and four alternating offset landings.
- `stones` has twelve rows with missing edge stones and a middle foothold.
- `bridge` climbs, turns twice and descends. Its deck narrows from 1 m to
  52 cm. Level zero is flat. At level seven the central span rises 32–50 cm
  above the banks.
- `overhang` has a 5.5–5.9 m roof with 50–37 cm clearance. Routes uses
  55 cm roof thickness.
- `platform_gap` has a 6–30 cm step onto a full-width platform, a 10–65 cm
  gap and a raised landing of equal height before the descent.
- `corridor` has three angled passages with two turns, 1.05 m walls and
  clear width decreasing from 1.45 m to 90 cm. There is no outside path.
- `precision_stones` has four winding rows of 26 isolated, 6 cm thick footholds.
  The rows split into two pairs twice, coming together halfway so the robot
  can switch routes. Each branch bends independently by 6.4–64 cm depending
  on seed and difficulty. Centers are nominally 25 cm apart along the course
  and 26 cm across within each pair. Level zero starts with level 23.8 cm
  square tops and ±0.3 cm XY jitter. As difficulty rises the tops shrink
  to 8.2 cm, jitter grows to ±3 cm and height variation reaches ±5 cm.
  Select it with `task.mdp.fixed_course=precision_stones`.
- `irregular_stones` varies pillar position, size, yaw and height across
  17 rows. Some outside pillars disappear at higher levels.
- `pallet_climb` ascends paired pillars onto two slatted decks and back
  down. The highest deck rises from 17.5 cm to 75 cm.
- `obstacle_platforms` alternates four landings with gaps up to 35.5 cm.
  Each landing has a faceted post that counts as wall contact.
- `debris` scatters 30 independently tilted slabs over a recessed floor.
- `medley` links beams, stairs, paired pillars, a ramp and uneven sleepers.

The new courses use static boxes for both collision and sensing. To inspect
a course without a checkpoint, run the following and switch courses and
levels in the viewer.

```sh
uv run newrl play task=AS2LocoParkourPerceptive task.mdp.fixed_course=medley task.mdp.fixed_level=7 num_envs=1
```

For single-route training, set `task.terrain.single_route=true`. This keeps
the same pair through both bends. Even terrain seeds select the negative
branch and odd seeds select the positive branch before the usual level and
mirror reflections. The retained pads match their two-route counterparts.

```sh
newrl train 'task=AS2LocoParkourPerceptive(foothold_weight=1.0,speed_floor=0.55,stance_weight=20.0)' \
  task.terrain.single_route=true task.mdp.fixed_course=precision_stones \
  task.terrain.seed=42 seed=42 task.num_envs=4096 algo=ppo_shared \
  algo.entropy_coef=0.005 algo.symmetry_coef=1 algo.num_epochs=2 \
  algo.num_minibatches=16 algo.clamp_reward=true iterations=1000 checkpoint_interval=250
```

The optional stance reward penalizes squared lateral separation beyond 36 cm
for each left-right foot pair in the yaw frame. It applies throughout the
episode, including swing. At weight 20, a pair 46 cm apart costs 0.2 per
step. The default weight is zero.

For a preview without a policy run `uv run newrl play task=AS2LocoParkourRoutes
task.mdp.fixed_level=7 num_envs=8`. Add `task.mdp.fixed_course=bridge` or
`task.mdp.fixed_course=overhang` and use one world to isolate a track.
Each family and level has one layout per seed.

To run an integration check from the NewRL root, use the Python
environment with the `newrl-algos` project installed. The preset also supports
the core CNN with the default encoder settings.

```sh
BIN=../newrl-projects/newrl-algos/.venv/bin
"$BIN/newrl" train 'task=AS2LocoParkourRoutes(foot_positions=true)' \
  task.num_envs=1024 algo=ppo algo.policy_encoders.extero=newrl-algos:foot_attention \
  algo.critic_encoders.extero=newrl-algos:attention algo.clamp_reward=true \
  algo.num_epochs=4 algo.entropy_coef=0.005 iterations=150 checkpoint_interval=150 \
  memory_profile_iters=0 rollout_profile_interval=0 logger.enabled=false status=false
# Set CKPT to the checkpoint path printed by training.
"$BIN/python" scripts/evaluate_parkour.py "$CKPT" --seed 601 --trials 32
"$BIN/python" scripts/evaluate_parkour.py "$CKPT" --seed 601 --trials 32 --mirror
```

Use the new checkpoint path printed by training for a fresh run. The mirror
option reflects the geometry across each lane's centerline while keeping
the same initial pose draws. The evaluator checks the base center in each
opening during traversal. It does not measure limb clearance or contact.

## Memoryless AS2 perception

`AS2LocoParkourPerceptive` uses the thirteen Routes tracks. It samples roof
thickness independently of clearance from 40 to 75 cm per overhang tile.
`AS2LocoParkourRoutes` retains its original sensor and contact rules.

- `extero` contains yaw-frame XYZ hits and validity (4 × 25 × 21). Rays
  originate at the base and point at an 8 cm grid 32 cm below the body,
  centered 40 cm ahead. The scan reaches 2.5 m along each ray.
- `depth` contains forward depth in meters and validity (2 × 24 × 32). The
  centered camera sits 33 cm forward and 4 cm up, pitches down 5°, and has
  90° vertical FOV and a 3 m limit. Both sensors update every step.
- Perceptive presets accept `camera_backend=optix` to trace the forward depth
  camera through the static terrain mesh with the hardware OptiX pipeline.
  The camera excludes the robot and movable objects. The terrain scan still uses Warp.
  Run with `scripts/optix.sh -m newrl.cli` for the CUDA 12 Warp build and its separate kernel cache.
- The default inputs contain one frame. The task includes foot positions
  for foot-query experiments. PPO and PPO SymAug concatenate independently
  normalized features with their vector inputs.
- A base strike against a wall or roof costs 0.5 per loaded step per group.
  Either contact alone allows recovery. Base support contact, world Z below
  −0.15 m, tilt and course bounds count as failure. Feet and calves sense
  supporting shapes only. `train/metric_active/base_ground`, `base_wall` and
  `base_ceiling` measure loaded frame fractions at a 1 N threshold.
  Classification is per shape, so vertical faces of stair boxes count as
  support. PPO reward flooring can reduce the effective penalty.

## Dual-sensor training

Run from the NewRL root with the companion project installed. Each GPU trains
one memoryless PPO with 4,096 worlds and 32 steps per update. Sixteen
minibatches keep each optimizer step at 8,192 samples, the same size as
eight minibatches with half as many worlds. Each run collects 196,608,000
transitions. Both actors use a depth CNN and both critics use two CNNs.
Only the actor's perspective scan encoder changes.

```bash
set -euo pipefail
BIN=../newrl-projects/newrl-algos/.venv/bin
export CUDA_VISIBLE_DEVICES="${GPU:-0}" OMP_NUM_THREADS=3
seed=${SEED:-42}
extra=()
if [[ ${ACTOR:-cnn} == foot ]]; then
  extra=(algo.policy_encoders.extero=newrl-algos:foot_attention 'algo.policy_encoders.extero.strides=[1,2]')
fi
mkdir -p outputs_train
logs=$(mktemp -d -p outputs_train as2-dual-XXXXXX)
"$BIN/newrl" train 'task=AS2LocoParkourPerceptive(scan=perspective,depth=true)' \
  task.num_envs=4096 task.terrain.seed="$seed" seed="$seed" algo=ppo \
  algo.num_minibatches=16 algo.clamp_reward=true algo.num_epochs=4 algo.entropy_coef=0.005 \
  iterations=1500 checkpoint_interval=250 logger.enabled=false status=false \
  memory_profile_iters=0 rollout_profile_interval=0 episode_log_interval=25 \
  "${extra[@]}" >"$logs/train.log" 2>&1
ckpt=$(awk '/Saved checkpoint/ {path=$3} END {print path}' "$logs/train.log")
test -f "$ckpt"
for layout in 911 912 913; do
  for mode in normal mirror; do
    flags=()
    if [[ $mode == mirror ]]; then flags=(--mirror); fi
    "$BIN/python" scripts/evaluate_parkour.py "$ckpt" --seed "$layout" --trials 32 \
      "${flags[@]}" --report "$logs/$layout-$mode.json"
  done
done
```

Set `ACTOR=foot` to try foot attention. Match `SEED` across actors.
Use layout 901 in both directions for intermediate checks at 250, 500
and 1,000 updates. Reserve layouts 911–913 and their mirrors for the
1,500-update evaluation. Each final policy gets 19,968 trials across thirteen
courses and eight levels. The 32 starts on each tile share geometry.

Reports store per-episode arrays indexed by trial, level and course.
Count a clean crossing when `finish` is true and both `base_wall` and
`base_ceiling` are false. These flags record any loaded step in the episode.
Check `both` separately for passage through both openings. A stall means
one second without 10 cm of forward progress, even if the robot recovers.

### Historical results on the shorter five-course layout

These measurements predate the 12 m tracks and the two additional families.

For a faster policy to train with good clearance, use the CNN actor and
`task=AS2LocoParkourPerceptive(scan=perspective,depth=true,collision_weight=2.0)`.
Keep the other settings above. The preset still defaults to 0.5.

At 1,500 updates on seeds 42–44, the default CNN finished 99.27% of
trials and cleared 96.80% cleanly. Foot attention finished 99.14% and
cleared 98.24% cleanly. The stronger contact cost with CNNs on seeds 42
and 43 achieved 99.49% finishes and 98.65% clean crossings. It reduced
speed accuracy slightly compared with the default CNN. Its two seeds
differed by 1.52 percentage points in clean crossings. The comparison
does not establish a consistent advantage over attention.

We selected the stronger-cost CNN from seed 43 by clean crossing rate.
On fresh layouts 921–923 and their mirrors it finished 99.35% of 7,680
trials, with 99.30% clean crossings and 0.023 m/s mean absolute forward
speed error among finishers. Clean overhang crossings on levels 6–7
remained the main limitation at 92.71%.

## Seven-course attention experiments

Use the companion project environment for the attention presets. This
command trains the two-head scan encoder with one post-retrieval block.
The depth branch remains an independent CNN.

```bash
BIN=../newrl-projects/newrl-algos/.venv/bin
"$BIN/newrl" train 'task=AS2LocoParkourPerceptive(scan=perspective,depth=true,collision_weight=2.0)' \
  task.num_envs=4096 task.terrain.seed=44 seed=44 algo=ppo_shared \
  algo.symmetry_coef=1 algo.num_minibatches=16 algo.num_epochs=4 \
  algo.clamp_reward=true algo.entropy_coef=0.005 iterations=500 checkpoint_interval=250 \
  logger.enabled=false status=false memory_profile_iters=0 rollout_profile_interval=0 \
  episode_log_interval=25 algo.shared_encoders.extero=newrl-algos:foot_attention \
  'algo.shared_encoders.extero.strides=[1,2]' algo.shared_encoders.extero.num_heads=2 \
  algo.shared_encoders.extero.latent_blocks=1
```

The CNN baseline omits all four encoder options. The simple foot readout
uses one head and zero latent blocks. The latent variant normalizes the
queries before retrieval, adds a query residual and runs pre-norm
self-attention and a feedforward layer on the six queries. Spatial
self-attention (`num_blocks`) stays off.

For the screen, train with seed 43 for both policy and terrain. Evaluate
update 250 on layout 901 and update 500 on 901–903. For confirmation,
use training seeds 42–44 and test update 500 on layouts 911–913. Use
`scripts/evaluate_parkour.py` with `--trials 16` for each layout both
with and without `--mirror`. Varying the training seed also changes the
training geometry. Each policy sees 5,376 confirmation trials.

On the confirmation layouts, the CNN averaged 99.00% finishes and 96.58%
clean crossings across three seeds. Two-head scan attention with one latent
block averaged 98.22% finishes and 97.69% clean crossings. Its largest
advantage was clean overhang traversal (96.57% versus 82.99%). The CNN
was stronger on stones (94.57% versus 89.63%) and won on overall clean
rate for two of three seeds. Simple one-head foot attention cleared 96.80%
cleanly. Joint attention at width 32 cleared 91.75%. These are fixed-budget
results at 500 updates. The latent comparison changes query normalization
and the residual path as well as self-attention.

The retired joint scan-depth encoder struggled especially on overhangs.
In the seed 43 screen, doubling its width and repeating retrieval in
separate experiments both reduced clean crossings further. The retained
architectures encode the two sensors independently.
