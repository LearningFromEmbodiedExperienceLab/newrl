# Maneuver tasks for trajectory-optimization priors

`ManeuverMDP` scores executed behavior from simulator state and task memory. It
has no trajectory reference or imitation reward. Its nominal `ManeuverGoal`
specifies a world-frame XY landing displacement, a signed rotation about a
body-local axis, a horizon, and success tolerances. Positive rotation follows
the right-hand rule. The template accumulates successive quaternion changes,
so a complete turn is distinguishable from zero rotation. This assumes each
rotation between consecutive control steps is less than pi radians.

The decision state includes the initial root position, previous orientation,
flight and stability counts, peak height, first touchdown position and
accumulated rotation. The MDP stores these per world in `mdp_state`, resets
only selected worlds, and includes them in `replay_fields`. Observations expose
this memory and the goal. A terminal reward is given at the configured horizon
if the robot has completed the minimum flight, reached the required height,
touched down near the target, achieved the rotation and remained supported and
upright near the target for the specified number of steps. This is a sparse
outcome reward and does not penalize falls earlier in the episode. Tasks may
add their own termination and reward terms when appropriate.

Built-in tasks are `AS2Maneuver`, `AS2ForwardJump`, `AS2Backflip`,
`G1Maneuver`, `G1JumpTurn`, `G1JumpTurnFull`, `G1JumpTurn90`, `G1JumpTurn270`,
`G1JumpForward`, `G1JumpForwardRange`, `G1Jump`, `G1FrontFlip` and
`G1RightFlip`. For another flip, construct a fresh configuration with a goal, for example

```python
from math import tau
from newrl.tasks.maneuver.configs import AS2Maneuver
from newrl.tasks.maneuver.mdp import ManeuverGoal

config = AS2Maneuver(goal=ManeuverGoal(rotation_axis=(0., 1., 0.), rotation=tau))
```

The goal is shared by the MDP, observation and reward terms. Supply it to the
factory rather than replacing only `config.mdp.goal` afterward. AS2 starts from the standard NewRL pose. G1 starts from the stationary
AnyMotion example stance. Both use small joint perturbations and zero base
velocity. Initial airborne motion is ignored until ground contact has occurred.

Record a native transition and its decision-time simulator and MDP checkpoint
at every step. The task must be the same during prior generation and online
training. Use the stationary prior generator in newrl-mpc. For JumpTurn,
shoot at the nominal half-turn and retain the commanded angle and the first
qualified touchdown angle in every checkpoint.

## G1 jumps with a commanded spot and turn

`G1Jump` draws both commands at each reset: a landing displacement relative to
the start, 0 to 1.2 m ahead, and an accumulated yaw of 0 to 360 degrees.
Success needs a touchdown within the landing radius of the spot and within the
rotation tolerance of the turn, then two seconds standing where it landed.
`G1JumpTurnFull` is the turn alone and `G1JumpForwardRange` (0.5 to 1.2 m)
the distance alone.

`task.mdp.displacement_x_range`, `displacement_y_range` and `rotation_range`
set the commands; equal bounds pin one. An axis without a range keeps the
goal's displacement. Replay hindsight relabels a sampled turn or a sampled
displacement, not both.

No demonstration combines the two commands. newrl-mpc's
`scripts/maneuver/pool_jumps.py` converts the turn-in-place and straight-jump
archives to this task and pools them.

```bash
newrl train +exp=newrl-algos:jump_sac
newrl eval checkpoint=run:<run-id> ema=true \
    by=maneuver_target_displacement,maneuver_target_rotation bins=5
```

## G1 flips

`G1FrontFlip` turns +360 degrees about the pelvis pitch axis and `G1RightFlip`
+360 degrees about its roll axis. Like the jump turns, an episode has 93 steps
for the maneuver and 100 steps (two seconds) of recovery. Two rules are specific
to the flips.

- Ground contact by any body other than the feet ends the episode. Flight only
  means unloaded feet, so without this rule rolling over the ground or pushing
  off with the hands would count.
- `ManeuverGoal.heading_tolerance` (0.35 rad) limits the world yaw on every
  recovery step. The accumulated rotation is measured about another axis and
  does not constrain the heading.

## Decomposed reward presets

Append `Sparse` or `Shaped` to any built-in task name. Both variants keep
the original terminal success group (`task`, +10) and add five separate SAC
value heads. Monitor full success with `task` alone. The following weights are
initial choices for comparing objectives.

| Component | Weight | Sparse terminal test | Shaped potential before weighting |
|---|---:|---|---|
| Flight | 1 | At least six consecutive airborne steps after ground contact | Longest flight / minimum duration, capped at one |
| Height | 1 | Qualified flight and reset-relative peak gain at least 6.5 cm | Peak airborne rise above last support before first landing / minimum height, capped at one |
| Rotation | 2 | Qualified flight and final signed angle within tolerance | After qualified flight, positive part of one minus absolute angle error divided by the larger of target magnitude and tolerance |
| Touchdown | 2 | First qualified landing within radius | After landing, one divided by one plus squared distance in landing radii |
| Recovery | 2 | The goal's `stable_steps` consecutive supported, upright steps near the goal through the horizon | Current consecutive recovery steps / required steps, capped at one |

**Sparse** pays zero on every nonterminal transition. Each passing test pays
its weight once on the last transition. A full success pays 18. Partial credit
changes the objective and can favor reliable partial solutions.

**Shaped** pays each weighted potential difference `gamma * Phi(next) - Phi(now)`
with terminal potential zero. At matching discount the shaping return from a
fixed start is independent of the actions, including after a prior reset.
Keep SAC gamma at 0.99 for the supplied archives. The shaped command adds last
support height and peak rise to the original 31 features. Success still uses
the original reset-relative height so success rates remain comparable.

## JumpTurn hindsight replay

Each fresh G1JumpTurn reset samples a positive yaw command uniformly between
90 and 180 degrees. All three presets use this distribution. Override
`task.mdp.rotation_range` in radians, for example
`'task.mdp.rotation_range=[3.141592653589793,3.141592653589793]'` for a
fixed half-turn with HER disabled. Prior resets restore the archived command.
Use the migration command in newrl-mpc for older half-turn archives.

Run from the NewRL checkout with a matching archive.

```bash
task=G1JumpTurnSparse
.venv/bin/newrl train task="$task" algo=sac \
    algo.prior_data="$PWD/../jump-priors/native-recovery/complete/$task.pt" \
    algo.prior_data_ratio=0.4 algo.prior_reset_probability=0.5 \
    algo.her_ratio=0.5 task.num_envs=2048 iterations=2000
```

SAC attempts relabeling independently on each sampled online actor or critic
window. The default probability is zero. A window needs a continuous suffix
through the horizon, qualified flight, sufficient peak height and touchdown.
Project the first touchdown angle into the command interval and reject a
projection larger than the rotation tolerance. Apply the same goal to both
command observations on every valid step. Only the task and rotation rewards
depend on this goal. Terminal scoring still uses the final accumulated angle,
landing position and recovery. Shaping uses both endpoint potentials and a
zero terminal potential. Replay storage, prior rows and rollout metrics stay
unchanged.

The critic diagnostics `her/attempted`, `her/eligible` and `her/relabeled`
use all sampled online windows as the denominator. Eligible samples can
project back to their existing command. `her/success` measures full terminal
success among changed windows, returning zero when none changed.
The empirical observation normalizer now floors variance at 0.01 by default,
limiting gain to 10 even for constant features. This changes how old policy
checkpoints process low-variance features. Reward scaling is unchanged.
