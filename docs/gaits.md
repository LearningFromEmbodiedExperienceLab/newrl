# Clock-conditioned quadruped locomotion

Run from the NewRL root. Replace A2 with Spot for the other robot.

```sh
.venv/bin/newrl train task=A2LocoGait algo=ppo_shared seed=43 \
  task.num_envs=4096 iterations=750 checkpoint_interval=250 logger.group=gaits
```

Use `task.mdp.fixed_gait=trot` for the control. Other choices are
`walk`, `pace` and `bound`. The default samples uniformly at reset and
picks one of the other three every 160 steps. There is no curriculum.

The command concatenates a twist with four sines, four cosines, cadence
and stance fraction. Legs are ordered FL, FR, rear left, rear right.
Each foot starts stance at phase zero. The MDP keeps the global clock
running and interpolates the shortest signed offset changes, cadence
and stance fraction with a cubic smoothstep for the first 50 steps
after each change. A2 uses 1.4, 1.9, 1.9 and 2.1 Hz for walk, trot, pace
and bound. Spot uses 85% of these rates. Stance fractions are 72%, 55%,
55% and 44% respectively. Forward commands start at 0.35 m/s. The default maxima in
`task.mdp.forward_limits` are 1.1, 2.2, 1.8 and 2.6 m/s in the same gait
order. The command keeps its sampled percentile as the maximum blends
between gaits. Independent twist resampling can still change the command
during a transition. Lateral and yaw limits are ±0.25 m/s and ±0.55 rad/s.
Above 1.1 m/s both shrink by a factor of 1.1 divided by forward speed.

Set `task.mdp.vx=[0.35,1.1]` to train with the same speed distribution for
every gait. Equal endpoints override the sampler for fixed-speed evaluation.

The phase reward averages across feet. Contact agreement is worth up
to 3, with lower mismatch costs within 0.06 cycles of either boundary.
Foot height tracking is worth up to 1, targeting a 3 cm foot origin in
stance and a sinusoidal 10 cm lift in swing. The task keeps twist tracking,
slip, regularization and robot-specific collision endings. It reduces
vertical velocity and roll/pitch rate costs to allow bounding.

## Playback and evaluation

Set MIXED and TROT to the corresponding checkpoint paths.

```sh
.venv/bin/newrl play checkpoint="$MIXED" num_envs=4
.venv/bin/newrl play checkpoint="$MIXED" num_envs=4 task=A2LocoGait task.mdp.fixed_gait=pace
.venv/bin/python scripts/evaluate_gaits.py "$MIXED" --output mixed.json
.venv/bin/python scripts/evaluate_gaits.py "$MIXED" --force-trot --output forced.json
.venv/bin/python scripts/evaluate_gaits.py "$TROT" --probe "$MIXED" --output common.json
.venv/bin/python scripts/evaluate_gaits.py "$MIXED" --sample-twists --output varied.json
```

The default evaluation uses deterministic actions at 0.8 m/s straight
ahead, no pushes and 512 worlds for 480 steps. It omits the first 50
steps, scores both 50-step transitions separately from the pooled steady
windows, and stops scoring each world at its first ending. The sampled
variant uses the training twist distribution. Agreement is the fraction
of foot decisions where measured load matches the requested stance.
Pair scores count equal load states including both feet airborne.
XY error is the mean planar velocity error norm in the yaw frame.
Action delta is the mean per-step RMS change of the raw network actions.

Effective rank uses the exponential of entropy of normalized singular
values after centering up to 8,192 steady samples. PC90 counts principal
components covering 90% of variance. The probe runs both models with
their own normalization on identical observations from the control.
It measures representation on a common input distribution. Use the
forced rollout to measure closed-loop performance on trot commands.
