# Qflex: paper, official implementation, and NewRL port

Last reviewed: 2026-11-30. This is a comparison of observed behavior, not a
claim of numerical or learning-performance equivalence. Update this note when
changing the port, its defaults, or the reference revision.

## Sources and scope

- **Paper:** [arXiv:2601.19707v1](https://arxiv.org/html/2601.19707v1), especially
  Algorithm 1, §5.2, §6, and Appendix B.1. Section references below refer to this
  version. “Unspecified” means the cited algorithm/implementation description
  does not settle that detail, not that the choice is prohibited.
- **Official repository:** [LNSGroup/Qflex, commit
  `a028cfa`](https://github.com/LNSGroup/Qflex/tree/a028cfa76525a62bfb90d76c6f1535f697121383).
  The inspected checkout was clean. Only the `--alg qflex` execution path is
  treated as authoritative; unused helpers and other algorithms are not Qflex
  features.
- **NewRL:** [qflex.py](../../src/newrl/algos/qflex.py), initially reviewed at commit
  `911001fedd780e4e16ece061fd6bac60fca5d165`; the current defaults below include
  the subsequent alignment to three hidden layers and unbounded action mode.
  See [tests](../../tests/test_qflex.py) and [training usage](../training.md).

Official source references:

- [Update](https://github.com/LNSGroup/Qflex/blob/a028cfa76525a62bfb90d76c6f1535f697121383/relax/algorithm/flow_exp.py): `FlowExp`.
- [Policy](https://github.com/LNSGroup/Qflex/blob/a028cfa76525a62bfb90d76c6f1535f697121383/relax/network/flow.py): `FlowNet`, `create_flow_net`.
- [Normalization/networks](https://github.com/LNSGroup/Qflex/blob/a028cfa76525a62bfb90d76c6f1535f697121383/relax/network/blocks.py): `BatchRenorm`, `PolicyNetBN`, `mlp_with_bn*`.
- [Integrator](https://github.com/LNSGroup/Qflex/blob/a028cfa76525a62bfb90d76c6f1535f697121383/relax/utils/flow_matching.py): `simple_euler`, `FlowMatching`.
- [Entry point](https://github.com/LNSGroup/Qflex/blob/a028cfa76525a62bfb90d76c6f1535f697121383/scripts/train.py),
  [trainer](https://github.com/LNSGroup/Qflex/blob/a028cfa76525a62bfb90d76c6f1535f697121383/relax/trainer/off_policy.py),
  [environment wrapper](https://github.com/LNSGroup/Qflex/blob/a028cfa76525a62bfb90d76c6f1535f697121383/relax/env/__init__.py), and
  [experience schema](https://github.com/LNSGroup/Qflex/blob/a028cfa76525a62bfb90d76c6f1535f697121383/relax/utils/experience.py).

## Action modes

The default is now `algo.action_mode=unbounded`, an intentional departure from
the official action handling. NewRL action scales are target-conversion scales,
not declared action limits. For example, restricting AS2W/M20S to `[-1,1]`
restricts nominal position offsets to ±0.4 rad and wheel targets to ±10 rad/s,
whereas our PPO policies can command beyond those values.

| Setting | `unbounded` (default) | `official` |
| --- | --- | --- |
| Reference samples, including Bellman targets | `mean + std * noise` | `tanh(mean + std * noise)` |
| Applied action | No clipping | Clip to `[-1,1]` |
| Per-ascent-step displacement cap | `algo.max_action_update_norm`, default 2.0 | `2*sqrt(action_dim)` |
| Warmup | Zero-mean Gaussian, `algo.warmup_std`, default 1.0 | Uniform `[-1,1]` |

The norm cap is measured across all action channels in policy-action units; it
limits each gradient-ascent displacement, not action magnitude. The value 2.0
is an initial numerical guard, not a tuned exploration scale or task limit.
Both modes retain the official per-coordinate Euler velocity cap `[-N,N]`.
That cap limits each integration increment to ±1; it does not bound the final
action when the initializer is unbounded. Learned Gaussian log-std limits remain
`[-20,2]`; `warmup_std` applies only to initial random collection.

Use `algo.action_mode=official` for the original bounded action path. Its
`max_action_update_norm` and `warmup_std` settings are ignored. This switch does
not eliminate the other port differences below. The mode is part of the learner
configuration saved with checkpoints; restore that config for playback.

## Algorithm comparison

| Detail | Paper | Official execution path | NewRL port / status |
| --- | --- | --- | --- |
| Bellman action | Generic policy expectation, Eq. 5. | Sample the reference Gaussian at successor observations, not the flow. | Same. One-step return, no entropy term. |
| Critic target | No target Q-network, §5.2. | Bellman targets use online critics on concatenated current/successor batches. Separate parameter snapshots still serve Gaussian improvement and action ascent. | Same distinction; `critic_target` is a policy-improvement snapshot, not a Bellman target network. |
| Update ordering | Critic, Gaussian, flow; Algorithm 1. | Improve Gaussian/flow using previous-update critic parameters and newly updated critic statistics. Copy parameters at update end; default `tau=1`. | Preserved. Configurable `tau<1` changes this behavior to smoothed snapshots. |
| Flow fitting states | Current state notation, Algorithm 1. | Construct endpoints and fit flow at replay `next_obs`; Gaussian loss uses `obs`. | Preserved, including asymmetric policy/critic observation selection. |
| Source actions | Learned Gaussian, §5.2. | Sample `tanh(mean + std * noise)`; clamp log standard deviation to `[-20, 2]`. | Unsquashed Gaussian by default, including Bellman and flow initializer samples. Log-std limits retained. `action_mode=official` restores tanh. |
| Action ascent | Diameter-capped displacement, Eq. 14. | Step size `min(eta, 2*sqrt(action_dim)/(gradient_norm + 1e-6))`; no projection. | Default uses configurable `max_action_update_norm=2.0` in place of the diameter; official mode retains the diameter. Neither projects endpoints. |
| Flow fitting | Straight interpolation, Eqs. 15–17. | Detached endpoint; uniform interpolation time; squared displacement regression averaged across samples and action coordinates. | Preserved. No second-order differentiation through ascent. |
| Sampling | Twenty Euler steps, §6. | Evaluate times `1/N,...,1`, clipping velocity components to `[-N,N]`; no action projection during integration. | Preserved, including the right-endpoint time grid. |
| Normalization | Critic batch normalization, §5.2. | Batch **renormalization**, also in reference and flow networks, at inputs and after hidden activations. | Same placement and correction formula; initialization differs below. |
| Entropy | No target entropy, Table 2. | No entropy bonus or temperature update despite unused temperature fields/helpers. | Unused machinery omitted. |
| Reward representation | Scalar Q/reward, Eqs. 5–6. | Two scalar critics. | One output per reward group in each critic; extension, not equivalent in general. |

### Important interpretations

The displacement cap limits how far an ascent step travels; it does **not**
constrain its endpoint to the action box. For example, an action of `0.9` and
an outward step of `0.2` reaches `1.1`. We preserve this behavior rather than
interpreting the cap as projection. The finite-step learned implementation
should not be treated as having an unconditional monotonic-improvement guarantee.

For multiple reward groups, NewRL improves actions using
`sum_g min_i Q[i,g]`. This differs from `min_i sum_g Q[i,g]`, and from training
two critics directly on summed rewards. Critic loss averages over groups and
samples, then sums over the two critics; policy improvement sums group values.
Use a single reward group when isolating other port differences.

The official `log_alpha`, entropy configuration, unused ascent-noise array,
and likelihood helpers are not evidence that the active algorithm performs
maximum-entropy RL or Langevin exploration. NewRL does neither.

## Runtime and data differences

| Detail | Official repository | NewRL |
| --- | --- | --- |
| Applied action | `RelaxWrapper.step` clips to `[-1,1]`, then rescales if the environment uses different bounds. | Unbounded by default; official mode clips to `[-1,1]`. MDP action mappings and scales are unchanged. No extra Gym bounds rescaling. |
| Replay action | Trainer stores the proposed action; wrapper clipping operates on a new array. Proposed and applied normalized actions can differ. | Stores the action actually passed to `env.step`: unchanged in unbounded mode, clipped in official mode. |
| Episode endings | `Experience.done` is assigned **terminated**, not terminated-or-truncated. | Bootstraps through truncation, masks on `terminated`; retains separate `done` for collection/reset. Same bootstrap semantics. |
| Flow activation | `exp_prob=0` initially, then `1` after the first update. | `updates>0` selects flow; Gaussian warmup by default, uniform in official mode. No learned exploration-mixture probability. |
| Deterministic evaluation | `FlowNet.get_deterministic_action` integrates a fixed-key random sample. The separate `FlowExp.get_deterministic_action` method contains `jnp.random.key` and calls the stochastic function; these paths must not be conflated. | Zero latent noise, then flow integration after training begins. Batch-independent for identical observations/statistics. Intentional change. |
| Nonfinite inputs | Update replaces NaN/Inf observations, actions, and rewards with zero. | No such replacement. Invalid inputs can propagate to losses. |
| RNG | JAX keys, including reused reference key within an update. | Torch RNG; one fresh Gaussian noise tensor reused across the three update stages and fresh uniform flow times. No cross-framework seed equivalence. |
| Initialization | Haiku linear defaults and dummy-input normalization initialization. | Torch `nn.Linear` defaults; initial normalization mean 0, variance 1, EMA accumulators/count 0. Numerical trajectories differ immediately. |
| Normalization state | Haiku explicitly returns state; only selected returned states are retained. | Explicit `update_stats` arguments. Frozen statistics for sampling and action ascent; updated statistics for the three fitting stages. |
| Prior data | No prior loading in the inspected Qflex trainer path. | Shared replay supports archives, world subsets, and online/prior mixing. Prepared prior returns do not enter Qflex losses. |
| Acceleration | JAX JIT. | Torch eager or three optional CUDA graphs; replay sampling and random-input generation remain outside capture. |
| Diagnostics | Includes sampled-flow superiority, reference entropy, gradient statistics, and endpoint improvement. | Currently losses, endpoint Q gain/displacement, and replay occupancy. `flow/q_gain` measures ascent endpoints, **not** sampled learned-flow superiority. |

## Defaults and experiment comparability

Paper settings in this table come from [§6 and Appendix B.1](https://arxiv.org/html/2601.19707v1#A2).
Official defaults come from the entry point and `FlowExp`/trainer constructors,
not inferred from benchmark outcomes.

| Setting | Paper | Official defaults | NewRL defaults |
| --- | --- | --- | --- |
| Hidden layers | 3 | 3 | 3; `hidden=(256,256,256)` |
| Hidden width | 256; 1024 for MS-Human-700 | 256; README overrides for MS-Human-700 | 256 |
| Discount / batch / learning rate | 0.99 / 256 / 3e-4 | Same | Same |
| Optimizer | Adam | Adam, betas `(0.5,0.999)` for all three trained components | Same betas; no weight decay |
| Ascent steps / step size | 20 / 0.01 | Same | Same |
| Euler steps | 20 | 20 | 20 |
| Normalization decay / epsilon | 0.99 / 1e-5 | Same; renorm correction starts after ten calls | Same constants; different initialization |
| Replay capacity | 1,000,000 | 1,000,000 transitions | `2000 * num_envs` transitions |
| Random warmup | Unspecified here | Fill at least 30,000 transitions | 200 vector steps, i.e. `200 * num_envs` transitions |
| Update schedule | One update per parallel sampling step | Same | Default same; `update_every * utd_ratio` full updates after `update_every` vector steps |

Network depth now matches the reference: three hidden layers in the Gaussian,
critics, and flow. The initial port used two layers; that mismatch is resolved.
Changing world count also changes replay capacity, warmup volume,
and transitions collected per update. Match these quantities explicitly before
comparing sample efficiency. The existing NewRL tasks and reward definitions are
not the reference benchmark tasks.

The main benchmark environment counts in [Appendix B.1, Table 1](https://arxiv.org/html/2601.19707v1#A2.T1) are:

| Benchmark | Parallel environments |
| --- | ---: |
| Unitree H1 | 70 |
| SMPL Humanoid | 80 |
| MyoHand | 80 |
| MyoLeg | 80 |
| Ostrich | 80 |
| MS-Human-700 | 224 |

These are experiment settings, not the official CLI's default of 8 environments.
Appendix C's FlowRL comparison uses a single environment as a separate setting.

## Validation and follow-up

Verified during the initial port: normalization and frozen-state behavior,
unbounded action ascent, Euler velocity clipping and final action clipping,
terminal targets, update ordering, checkpoint continuation, prior mixing,
environment rollout/playback, and eager/captured parity across normalization
warmup. The full suite passed 176 tests; a short CLI run captured/replayed all
three updates. These checks do not establish JAX/Torch numerical equivalence or
paper-result reproduction. Multi-GPU normalization/capture remains unvalidated.

The unbounded-mode revision passed all nine Qflex tests, including both modes'
reference samples and warmup distributions, unbounded execution, independent
ascent norm limiting, checkpoint continuation, an environment/prior smoke test,
and eager/captured parity in both modes. The broader 176-test result above is
from the initial port, not a rerun for this revision.

Priority follow-ups:

1. Compare on a shared task with matched observations, action mapping, rewards,
   warmup, replay capacity, and update budget.
2. Add sampled-flow superiority and out-of-bounds rates for proposed actions and
   ascent endpoints; endpoint Q gain alone does not validate flow sampling.
3. If differences matter, isolate replay-action clipping, initialization,
   deterministic evaluation, and grouped-Q aggregation one at a time.
4. Compare unbounded and official modes, including action magnitudes per
   component, before tuning warmup standard deviation or ascent displacement cap.

The unbounded mode is a deliberate task adaptation, not a claim of improved
performance or a paper reproduction. Keep it distinguished in experiment logs.
