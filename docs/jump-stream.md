# G1JumpStream

`G1Jump` remains the original single-jump preset. The new preset has a different
command layout; use a fresh policy. Both actor and critic see one current jump,
one lookahead and a continue flag. Neither sees the episode clock, jump index or
sequence length. Displacements use the actual pelvis position and heading at
the previous touchdown. Turns are signed, unwrapped radians.

- `task=G1JumpStream`: sample another jump with probability 0.5 at reset and
  each handoff. Set `task.mdp.continuation_probability` in [0, 1) to change it.
- `'task=G1JumpStream(jumps=1)'`: original command sampling, rewards and
  recovery, with the stream observation. Use any positive count for fixed N.
- `task=G1JumpStream 'task.mdp.sequence=[[1,0,0],[0,0,1.57]]'`: a fixed
  sequence of (forward metres, lateral metres, yaw radians), instead of a count.
  Use scripted commands for evaluation, not prior resets.

A qualified flight ends on first foot contact. On a continuing jump, an accurate
touchdown with sufficient height pays 150. A miss pays zero but also promotes
the lookahead. The successor retains motion, contact and controller history;
only local maneuver progress resets. Each jump has a 193-step deadline.
The last jump uses the original settle rewards and pays 150 at the deadline
only if it meets the full G1Jump recovery criterion. Falls still terminate.
`newrl eval` with the default task group requires every payment, including the
final recovery. The training success metric instead scores individual attempts.

## Single-jump data

Run from the newrl directory with the newrl-algos project environment:

```sh
bin=../newrl-projects/newrl-algos/.venv/bin
priors=$PWD/../jump-priors/native-recovery/general
"$bin/python" scripts/jump_stream_prior.py "$priors/G1Jump.pt" "$priors/G1JumpStream.pt"
"$bin/newrl" train +exp=newrl-algos:jump_sac task=G1JumpStream task.num_envs=2048 algo.prior_data="$priors/G1JumpStream.pt"
```

Convert once; the script refuses to overwrite an existing archive. It rewrites
both observation endpoints and adds checkpoint memory for STOP. As in G1Jump,
training recomputes rewards from recorded physics. Online prior resets before
touchdown use the new world's sampled lookahead. Recovery checkpoints stay STOP.
No demonstrations are spliced, truncated or relabeled as continuations.

## Fixed rhythm: G1JumpRhythm

`'task=G1JumpRhythm(jumps=3,slot_steps=100)'` uses a 50 Hz clock. A and B have
100 steps each; C has 193. The next goal is visible throughout A and B. At first
contact following at least six airborne steps, freeze the touchdown position,
heading, accumulated turn and maximum pelvis rise. Hold the current command until
the slot ends. At handoff the next XY target is relative to that actual contact
position and heading, not the recovered stance. Subsequent drift and turn already
count toward the new goal. The new vertical reference is pelvis height at the slot
boundary. There is no physical reset, minimum dwell, or prescribed takeoff instant.

For every jump, require 15 cm rise by touchdown and at least 10 airborne control
steps, XY miss at most 15 cm and
unwrapped turn error at most 0.35 rad. Pay 150 only on the slot's last step.
Missing the target advances unpaid; no qualified landing ends the episode at
the deadline. The last slot additionally requires 100 stable steps and a final
turn within tolerance. Only it pays dense settling rewards. Survival and action
and joint costs continue throughout. Evaluation requires all three payments.

The 23 command columns, zero-based, are shared by actor and critic:

| Columns | Contents |
|---|---|
| 0–4 | Local target XY, requested turn, remaining local XY |
| 5–7 | Sine/cosine of relative yaw, height relative to slot start |
| 8–13 | Accumulated turn, peak rise, current air steps, qualified takeoff, ever grounded, landed |
| 14–17 | Local touchdown error XY, touchdown turn, stable steps / 100 |
| 18 | Elapsed steps / active slot length |
| 19–22 | Next local XY and turn, continue flag (all zero for STOP) |

At reset and promotion, forward displacement is uniform over 0–1.2 m, lateral
displacement zero, turn uniform over 0–2π. The index and global clock are hidden.

Create a separate archive for each length and rhythm. The command below uses the
same bin and priors variables as above:

```sh
"$bin/python" scripts/jump_rhythm_prior.py "$priors/G1Jump.pt" "$priors/G1JumpRhythm3.pt" --jumps 3 --slot-steps 100
"$bin/newrl" train +exp=newrl-algos:jump_sac 'task=G1JumpRhythm(jumps=3)' task.num_envs=2048 algo.prior_data="$priors/G1JumpRhythm3.pt" iterations=20000
```

Each world stores a full STOP demonstration followed by independent prefixes
in reverse slot order. Each prefix has a new lookahead, starts at episode step
zero and ends with the actual boundary successor, not a terminal flag. Replay
uses step discontinuities to stop multi-step windows and bootstrap that successor.
Rewards are recomputed at load. Of prior resets, 20% explicitly sample the
demonstration's step-100 checkpoint and the rest draw uniformly. A step-100
checkpoint in the STOP segment is promoted to the next slot on online reset.
The reset sampler does not change the offline replay distribution.

## Two-foot landings: G1JumpRhythmTwoFoot

The clock, handoff and payments match `G1JumpRhythm`. Only the landing differs:

- Both feet must touch within 2 steps of each other, after at least 10 airborne
  steps. Each foot's first touch is kept until the next qualified flight, so
  tapping both feet again does not repair a one-foot landing. The task memory,
  the payments and the settling rewards share this rule (`ManeuverGoal.foot_gap_steps`).
- Each ankle must touch down within 15 cm of its own target. The targets surround
  the commanded pelvis position, at the centre of the demonstrated touchdowns.
- The pelvis must rise 10 cm. The demonstrations rise 10 to 26 cm.
- Ground contact by any other body ends the episode.

Six columns follow the 23 above. Columns 23–26 are the left and right foot's local
touchdown error, zero before landing. Columns 27–28 say whether each foot has
touched since the last qualified flight.

Build its archive with `--two-foot`. The converter runs the live task on a GPU,
prints how many demonstrations earn the task reward in each slot, and refuses to
write the archive if fewer than half do.

```sh
"$bin/python" scripts/jump_rhythm_prior.py "$priors/G1Jump.pt" "$priors/G1JumpRhythm3-two-foot-v3.pt" --two-foot
```

## Random length, graded touchdowns: G1JumpChain

Same landing rules and clock as `G1JumpRhythmTwoFoot`, with these changes:

- The number of jumps is random. At reset and each handoff the next slot continues with
  probability 0.5 (`task.mdp.continuation_probability`). `'task=G1JumpChain(jumps=3)'` fixes it,
  for evaluation. The count is never observed, and a random count leaves nothing hidden:
  the continue flag gives all there is to know about what remains.
- Every qualified touchdown pays at once, whether the jump continues or stops:
  `150 * exp(-(foot error / 15 cm)^2 - (turn error / 0.35 rad)^2)`, with the squared foot error
  averaged over both feet. Under 10 cm of rise pays nothing. The last jump pays the same amount
  again at its deadline if it ends in 100 stable steps. The command still switches at step 100.
- No payment, touchdown, recovery or settling, unless both feet left the ground within 15 cm of
  where they last landed (`ManeuverGoal.takeoff_radius`). The next target is visible right after
  a landing, so the robot could otherwise walk to it and hop.
- Rise is measured from standing height in every slot. `G1JumpRhythm*` measure it from the pelvis
  height at the handoff, where standing up from a crouch counts as rise.

Eight columns follow the 29: how far each foot's latest ground contact (29-32) and its takeoff
(33-36, zero before a qualified flight) are from where that foot last landed, in the local frame.

`newrl eval` reports the strict result: every jump inside the `G1JumpRhythmTwoFoot` foot, turn and
rise tolerances, none reached by walking, then the full recovery. Unlike `G1JumpRhythmTwoFoot`, it
does not check where the pelvis is at touchdown. Rewards do not decide success. `jump_hits` counts the accurate jumps.

One archive serves every length: each demonstration appears once as STOP and once as a
continuing 100-step prefix. Both earn the same touchdown payment.

```sh
"$bin/python" scripts/jump_rhythm_prior.py "$priors/G1Jump.pt" "$priors/G1JumpChain-v2.pt" --chain
"$bin/newrl" train +exp=newrl-algos:jump_sac task=G1JumpChain task.num_envs=2048 algo.prior_data="$priors/G1JumpChain-v2.pt" iterations=20000
```
