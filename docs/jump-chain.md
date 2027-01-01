# G1JumpChain: consecutive jumps from single-jump demonstrations

An off-policy learner with a replayed prior (RLPD) learns a random number of
jumps on a fixed rhythm. The demonstrations are single jumps only: they are
relabeled as both a final and a continuing jump. Jump payments are sparse, one
per touchdown.

## Task

Each slot holds one jump. The policy sees the current target, one lookahead and
a continue flag, but neither the jump count nor the episode clock.

- At reset and at each handoff the next slot continues with probability 0.5
  (`task.mdp.continuation_probability`). `'task=G1JumpChain(jumps=3)'` fixes the
  count, and `task.mdp.sequence=[[1,0,0],[0,0,1.57]]` scripts the commands as
  (forward metres, lateral metres, yaw radians).
- Both feet must leave the ground within 15 cm of where they last landed, fly for
  at least 10 control steps, and touch down within 2 steps of each other. Ground
  contact by any other body ends the episode.
- A continuing slot hands off after 100 steps at 50 Hz with no physical reset.
  The next target is relative to the actual touchdown position and heading. A
  slot with no qualified landing ends the episode. The last slot lasts 193 steps
  and needs 100 stable ones.
- Every qualified touchdown pays at once:
  `150 * exp(-(foot error / 15 cm)^2 - (turn error / 0.35 rad)^2)`, with the
  squared foot error averaged over both feet. Under 10 cm of pelvis rise pays
  nothing. The last jump pays the same amount again if it ends in full recovery.
- `newrl eval` reports the strict result: every jump with each foot within 15 cm
  of its target, turn within 0.35 rad and 10 cm of rise, then the full recovery.
  Rewards do not decide success. `jump_hits` counts the accurate jumps.

The 37 command columns, zero-based, in the frame of the previous landing:

| Columns | Contents |
|---|---|
| 0–4 | Target XY, requested turn, remaining XY |
| 5–7 | Sine and cosine of relative yaw, height above standing |
| 8–13 | Accumulated turn, peak rise, current air steps, qualified takeoff, ever grounded, landed |
| 14–17 | Pelvis touchdown error XY, touchdown turn, stable steps / 100 |
| 18 | Elapsed steps / active slot length |
| 19–22 | Next XY and turn, continue flag (all zero when stopping) |
| 23–28 | Left and right foot touchdown error XY, whether each has touched since the last flight |
| 29–36 | How far each foot's latest contact, then its takeoff, is from its last landing |

Code: `tasks/maneuver/chain.py` (task), `algos/common/relabel.py` (replaying an
archive under another task), `scripts/jump_chain_prior.py` (this task's commands).

## Reproduce on another machine

### 1. Check out

Clone side by side in one workspace folder:

| Folder | Repository and ref |
|---|---|
| `newrl` | `LearningFromEmbodiedExperienceLab/newrl`, branch `spot_arm` |
| `newton` | `newton-physics/newton`, tag `v1.9.0` |
| `newrl-projects/newrl-algos` | `btx0424/newrl-algos`, `main` |
| `newrl-projects/newrl-mpc` | `btx0424/newrl-mpc`, `main` (only to rebuild demonstrations) |

```sh
git -C newton checkout v1.9.0
cd newrl-projects/newrl-algos && uv sync
```

Training needs one CUDA GPU.

### 2. Get the demonstrations

`jump-priors/native-recovery/general/G1Jump.pt` in the workspace folder holds 124
single jumps of 193 steps: turns of 90, 180 and 270 degrees in place and 1 m
forward jumps. It is 78 MB and not in Git. Copy it from a machine that has it,
with its `.json` sidecar, and check it:

```sh
sha256sum jump-priors/native-recovery/general/G1Jump.pt
# 781903b4a681404cf45412dae8becbb8b677ac4e78b9ef243686150fd226f993
```

It was pooled from a full-turn archive and a forward-jump archive:

```sh
# From newrl-mpc. Inputs: the pooled turns and the G1JumpForward archive.
../newrl-algos/.venv/bin/python scripts/maneuver/pool_jumps.py G1Jump OUT.pt TURNS.pt FORWARD.pt
```

The newrl-mpc README describes collecting both inputs. Rebuilding them from
scratch has not been checked: the turn archive used here had joint positions
added afterwards by a script that is not in any repository.

### 3. Relabel, train, evaluate

From the `newrl` folder:

```sh
bin=../newrl-projects/newrl-algos/.venv/bin
priors=$PWD/../jump-priors/native-recovery/general
"$bin/python" scripts/jump_chain_prior.py "$priors/G1Jump.pt" "$priors/G1JumpChain.pt"
"$bin/newrl" train +exp=newrl-algos:jump_sac task=G1JumpChain task.num_envs=2048 \
    algo.prior_data="$priors/G1JumpChain.pt" iterations=20000 checkpoint_interval=2500 seed=3
"$bin/newrl" eval checkpoint=run:<run-id> 'task=G1JumpChain(jumps=3)' num_envs=2048 \
    iterations=20000 ema=true video=success:2,fail:1
```

The converter refuses to overwrite a file. It prints how many demonstrations pass
the strict check in each role and stops if fewer than half do; with the file
above, 105 of 124 pass. The run ID is printed when training starts. Keep prior
resets enabled, and terminate a run that shows no meaningful learning for a long
time.

## Relabeling for another task

`replay_segment` takes a checkpointed rollout with physical states, a target
environment and a function that returns the starting task state, and
`join_segments` concatenates the results. The target's own `MDP.step` updates task
memory and rebuilds the requested observation groups. It needs every physical
field that those observations and the rewards read.
