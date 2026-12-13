# AS2 parkour

Train a simulation policy from scratch with a 21 × 15 height map, a validity
channel, proprioception, contacts and privileged simulator readings. The actor
sees the commanded speed and a heading correction. It receives no course label,
difficulty or finish distance. The forward commands and asymmetric tracking
reward draw on [Proof-Loco](https://github.com/syw-robotics/proof-loco).

```sh
uv run newrl train task=AS2LocoParkour algo=ppo iterations=750 \
  algo.clamp_reward=true algo.num_epochs=4 'algo.policy_encoder.channels=[8,16]' 'algo.critic_encoder.channels=[8,16]' \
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
`train/truncation/timeout` and `train/metrics/level`.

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

`AS2LocoParkourRoutes` is a separate experiment. It keeps the commands, rewards,
reset distribution and episode length of `AS2LocoParkourDiverse`. The scan
covers 3 m across and 3 m along the robot's heading, with 31 × 31 samples
centered 0.8 m ahead. The actor receives no waypoint or barrier metadata.

Each course has two 90 cm barriers extending from opposite edges. Levels 6
and 7 of the default eight levels require changing sides. Between the barriers
the stairs vary in height and tread depth, the gaps have an offset landing,
and the stones have missing edge footholds and a continuous sequence of
middle stones. Two further courses complete the five-family grid of 40 tiles.

- `bridge` crosses a 2.5 m void on two angled spans. The deck narrows from
  1 m to 52 cm. Its centerline bends 20 cm off axis at level 0 and 66–76 cm
  at level 7. Mirroring reverses the bend.
- `overhang` keeps a flat floor under a full-width roof. Clearance falls from
  50 cm to 37 cm while roof length grows from 1 m to 1.75 m. The downward
  scan sees the top. Subtracting the fixed 55 cm thickness gives the underside
  height relative to the body. No separate clearance input is provided.

For a preview without a policy run `uv run newrl play task=AS2LocoParkourRoutes
task.mdp.fixed_level=7 num_envs=5`. Add `task.mdp.fixed_course=bridge` or
`task.mdp.fixed_course=overhang` and use one world to isolate a track.
Each family and level has one layout per seed.

To run an integration check from the NewRL root, use the Python
environment with the `newrl-algos` project installed. The preset also supports
the core CNN with the default encoder settings.

```sh
BIN=../newrl-projects/newrl-algos/.venv/bin
"$BIN/newrl" train 'task=AS2LocoParkourRoutes(foot_positions=true)' \
  task.num_envs=1024 algo=ppo algo.policy_encoder=newrl-algos:foot_attention \
  algo.critic_encoder=newrl-algos:attention algo.clamp_reward=true \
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
