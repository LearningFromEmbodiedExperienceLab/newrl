# Qflex: reference algorithm and the NewRL SAC-based variant

Last reviewed: 2026-11-30. Update this note when changing the learner, its
defaults, or the reference revision. It compares behavior; it does not claim
numerical or learning-performance equivalence with the paper.

## Sources

- **Paper:** [arXiv:2601.19707v1](https://arxiv.org/html/2601.19707v1), especially
  Algorithm 1, §5.2, §6 and Appendix B.1.
- **Official repository:** [LNSGroup/Qflex, commit
  `a028cfa`](https://github.com/LNSGroup/Qflex/tree/a028cfa76525a62bfb90d76c6f1535f697121383),
  `--alg qflex` path: [update](https://github.com/LNSGroup/Qflex/blob/a028cfa76525a62bfb90d76c6f1535f697121383/relax/algorithm/flow_exp.py)
  and [policy](https://github.com/LNSGroup/Qflex/blob/a028cfa76525a62bfb90d76c6f1535f697121383/relax/network/flow.py).
- **NewRL:** [qflex.py](../../src/newrl/algos/qflex.py),
  [tests](../../tests/test_qflex.py), and [training usage](../training.md).

## Why NewRL builds Qflex on SAC

A first port followed the official implementation closely. It used twin scalar
critics with batch renormalization and no Bellman target network, a reference
Gaussian with no entropy, Adam with β₁=0.5, and a bounded action box. It did not
learn on G1LocoFlat, and it differed from the validated SAC in too many ways at
once to isolate the cause. Failures seen along the way:

- Unbounded actions ran away, so the simulator produced NaNs.
- With normalized rewards, the gradient ascent stopped moving actions.
- The reference Gaussian's entropy collapsed.

The current learner is a copy of NewRL SAC with only Qflex's central idea added:
Q-gradient action improvement. `algo.exploration` selects whether that
improvement is distilled into a flow (`flow`, as in the reference), applied
directly while acting (`ascent`), or omitted (`gaussian`, which reproduces SAC
exactly; a test verifies this on identical weights and batches).

The `ascent` mode tests whether the flow is needed at all. During training the
critic and its privileged observations are available, so direct ascent is exact
and has no lagging target. The flow only approximates the ascent map that keeps
changing as the critic and the Gaussian move. On a G1 checkpoint the flow
recovered about half of the direct ascent's gain.

## Algorithm

1. **Critic:** SAC's C51 ensemble with target networks, n-step returns, per-group
   return-std reward normalization (critic rewards are `r / std`; see the scale
   note in [training](../training.md)), and an entropy-regularized
   Bellman target from the target-actor Gaussian.
2. **Gaussian actor:** SAC's actor loss, temperature and soft mean bound.
3. **Ascent target:** start from the actor-loss sample `a0` and take
   `ascent_steps` steps of `ascent_step_size * g / rms_batch(|g|)` on the online
   critic's actor objective. The objective is the ensemble aggregation set by
   `policy_q_aggregation`, summed over groups. Each sample's total displacement
   is projected onto an L2 ball of radius `max_displacement`.
4. **Flow matching:** regress `v(s, a0 + t(a* - a0), t)` onto `a* - a0` with
   `t ~ U(0, 1)`.
5. **Acting:** in `flow` mode, Gaussian sample (or mean when deterministic),
   then `flow_steps` left-endpoint Euler steps. The zero-initialized flow head
   makes the untrained flow the identity. In `ascent` mode, step 3 applied to
   the sample; deterministic acting uses the mean.

## Differences from the reference

| Detail | Official Qflex | NewRL |
| --- | --- | --- |
| Critic | Twin scalar critics, batch renormalization, no Bellman target network | SAC's C51 ensemble (or scalar or classification), target networks, n-step returns |
| Base Gaussian | Tanh-squashed, trained to maximize Q with no entropy | SAC's unsquashed Gaussian with entropy and a learned temperature (`entropy=false` drops both) |
| Bellman action | Reference Gaussian at the successor | Target-actor Gaussian at the n-step successor, plus SAC's target smoothing |
| States for the flow and ascent | Replay `next_obs` | Replay decision states, the actor update's batch |
| Ascent step | `min(eta, 2*sqrt(d)/(|g|+1e-6)) * g`; scales with Q | `eta * g / rms_batch(|g|)`; independent of reward scale; L2 cap on total displacement |
| Ascent critic | Previous-update parameter snapshot | Online critic with parameters held out |
| Euler grid | Right endpoints `1/N..1`, velocity clipped to `[-N, N]` | Left endpoints `0..(N-1)/N`, no velocity clipping |
| Action bounds | Clip to `[-1, 1]` | None; SAC's soft mean bound, and flow displacement is limited by the ascent cap |
| Rewards and inputs | Raw rewards, `reward_scale` multiplier | SAC's normalization (`r / std` in the critic) and value logging (raw reward times `1 - gamma`) |
| Optimizer | Adam, betas `(0.5, 0.999)`, lr 3e-4 | SAC's AdamW or Muon, lr 5e-4, gradient clipping |
| Defaults | 20 ascent and 20 Euler steps | 10 and 10; step size 0.1, displacement cap 1.0 |
| Executed action | Flow transport | `exploration`: flow transport, direct ascent, or the Gaussian sample |
| Diagnostics | Flow superiority, entropy, gradient statistics | SAC's metrics plus `explore/noise_cost`, `explore/ascent_gain`, `explore/flow_gain` and their displacements |

`explore/flow_gain` measures the learned flow's own improvement over the Gaussian
sample it transports. `explore/ascent_gain` measures the ascent targets. Both are
best read against `explore/noise_cost`, the value the Gaussian noise gives up.

## Validation

Unit tests cover:

- exact SAC parity with `exploration=gaussian`;
- ascent-mode acting, including compilation with `fullgraph=True`;
- the identity of the untrained flow, and the Euler grid;
- scale-free ascent and the displacement projection;
- the flow-matching loss, and learning a constant improvement direction;
- disabled entropy;
- checkpoint continuation and eager/captured parity;
- an environment, prior-data and playback smoke test.

Learning performance on NewRL tasks has not yet been compared with SAC.
Multi-GPU training is not supported.
