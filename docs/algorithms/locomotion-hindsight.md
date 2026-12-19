# Locomotion hindsight replay

Use SAC with a velocity tracking or parkour source. Select one auxiliary goal
type per run. The task controls the observation layout and lookahead K
(default 10 control steps). SAC controls the fraction of online samples on
which to try relabeling (default zero).

```bash
.venv/bin/newrl train task=AS2LocoFlat algo=sac \
  task.mdp.hindsight=trajectory task.mdp.hindsight_steps=10 \
  algo.her_ratio=0.5 task.num_envs=2048

.venv/bin/newrl train task=AS2LocoParkourDiverse algo=sac \
  task.mdp.hindsight=twist task.mdp.hindsight_steps=10 \
  algo.her_ratio=0.5 task.num_envs=2048
```

Each sampled actor or critic window gets one selection draw. The buffer
checks step continuity, episode boundaries and the live write position.
A missing suffix leaves the original window intact. The last required
transition can be terminal. A partial episode is sufficient. The auxiliary
`motion` group holds root XY, heading and local twist, and stays outside
the default policy and critic inputs. Keep `command` in both inputs.

| Goal | Transitions needed for n steps | Command |
| --- | --- | --- |
| trajectory | n + K | K triples of forward, left and relative yaw |
| twist | max(n, K) | Average of the first K successor twists |

The rolling path starts one step ahead and is expressed in each decision's
yaw frame. The successor advances the path by one and changes its origin.
XY and wrapped yaw tracking use exponential scores with scales 0.05 m and
0.1 rad and weights 2 and 1.2. Replaying an exact path earns full credit
for its first waypoint. Test command following on independently supplied
paths to measure generalization.

Twist components are forward and lateral velocity in each sample's yaw
frame and angular velocity about world Z. The same averaged command applies
through the bootstrap state. Each step scores its own measured twist using
the standard locomotion tracking terms. Set K to 1 for instantaneous goals.

The source keeps its terrain, actions, other reward groups, terminations and
timeouts. The tracking group is summed into one SAC head. For a different
number of target terms, the total occupies the first column with zeros
elsewhere. This assumes a single source command and that all command-dependent
rewards live in tracking. Compound arm commands and office navigation are
outside this interface.

## Inference

Rollouts use native commands. Cross-command runs append a mode flag and
target slots to the native command. Native rollouts zero those slots. For
a target, zero the native part and set the flag to one. Twist-to-twist
runs reuse the original three components. Use a matching task configuration
when restoring a checkpoint or recording priors. Archived demonstrations
are never relabeled.

Supply a batch of desired twists or flattened relative paths before each
policy call. Recompute the relative path from the planned world poses each
step. Use a separate input copy to keep the environment output intact.

```python
her = env.mdp.make_hindsight()
inputs = carry.clone()
command = inputs["observation", "command"]
inputs["observation", "command"] = her.command(command, desired)
action = learner.act(inputs, deterministic=True)["action"]
```

Monitor `her/attempted`, `her/eligible` and `her/relabeled` over online critic
windows. Rollout statistics continue to describe the source task.
