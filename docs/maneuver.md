# Maneuver tasks for trajectory-optimization priors

`ManeuverMDP` scores executed behavior from simulator state and task memory. It
has no trajectory reference or imitation reward. Its fixed `ManeuverGoal`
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

Built-in examples are `AS2Maneuver`, `AS2ForwardJump`, `G1Maneuver`, and
`G1JumpTurn`. For a flip, construct a fresh configuration with a goal, for example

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
training. Matching priors for the four built-in presets live in
`../jump-priors/native`. Run `jump-priors/collect_native.py` to optimize
controls against the task outcome and recollect a checkpointed archive. Each
archive currently contains 32 successful rollouts of one action sequence.

## Decomposed reward presets

Append `Sparse` or `Shaped` to any of the four task names. Both variants keep
the original terminal success group (`task`, +10) and add five separate SAC
value heads. Monitor full success with `task` alone. The following weights are
initial choices for comparing objectives.

| Component | Weight | Sparse terminal test | Shaped potential before weighting |
|---|---:|---|---|
| Flight | 1 | At least six consecutive airborne steps after ground contact | Longest flight / minimum duration, capped at one |
| Height | 1 | Qualified flight and reset-relative peak gain at least 6.5 cm | Peak airborne rise above last support before first landing / minimum height, capped at one |
| Rotation | 2 | Qualified flight and final signed angle within tolerance | After qualified flight, positive part of one minus absolute angle error divided by the larger of target magnitude and tolerance |
| Touchdown | 2 | First qualified landing within radius | After landing, one divided by one plus squared distance in landing radii |
| Recovery | 2 | Ten consecutive supported, upright steps near the goal through the horizon | Current consecutive recovery steps / required steps, capped at one |

**Sparse** pays zero on every nonterminal transition. Each passing test pays
its weight once on the last transition. A full success pays 18. Partial credit
changes the objective and can favor reliable partial solutions.

**Shaped** pays each weighted potential difference `gamma * Phi(next) - Phi(now)`
with terminal potential zero. At matching discount the shaping return from a
fixed start is independent of the actions, including after a prior reset.
Keep SAC gamma at 0.99 for the supplied archives. The shaped command adds last
support height and peak rise to the original 31 features. Success still uses
the original reset-relative height so success rates remain comparable.

From the workspace root, regenerate all eight variants from the four native
archives with `newrl-projects/newrl-algos/.venv/bin/python jump-priors/relabel_native.py`.
This reuses recorded actions, poses, contacts and simulator checkpoints.
SAC computes returns when loading the matching archive. For example, run

```bash
cd newrl
task=G1JumpTurnSparse
../newrl-projects/newrl-algos/.venv/bin/newrl train \
    task="$task" algo=sac algo.gamma=0.99 \
    algo.prior_data="$PWD/../jump-priors/native/$task.pt" \
    algo.prior_data_ratio=0.4 algo.prior_reset_probability=0.5 \
    task.num_envs=512 iterations=2000 logger.mode=disabled
```
