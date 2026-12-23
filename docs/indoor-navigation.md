# Guided Spot navigation in Aster Hall

Use the [mansion bundle](../tools/mansion/README.md) under benchmark-results/mansion. Build the browser viewer with `npm --prefix viewer run build`. The green point marks the goal and blue marks a waypoint about 1 m ahead. Under Task settings choose Long to watch the most demanding routes.

```sh
# Set CKPT to the checkpoint printed by training.
newrl play checkpoint="$CKPT" num_envs=1 viewer=browser
```

The graph planner knows the map and robot position. It samples 64 start nodes with at least 0.63 m measured clearance and up to eight destinations per origin per band. Dijkstra costs penalize narrow areas. The 2.5–4.5, 5–9 and 10–17 bands refer to weighted costs. Success promotes a world with occasional short-route revisits. Failures and timeouts demote it. The robot starts facing approximately along the route with yaw noise up to 0.48 rad. The controller receives desired speed (0.7–1.05 m/s) and local direction, proprioception, a 25 × 21 perspective scan with validity and a 32 × 24 depth camera matching perceptive parkour. RGB is for visualization only.

The policy controls twelve joint targets. Travel rewards projected velocity along the waypoint direction, velocity matching and alignment. Spot gait terms cover slip, air time, duty cycle, timing variance, clearance and landing speed. Regularization includes energy, joint motion, action rate, body stability, leg posture and calf contact. Excess tilt or base/upper-leg contact ends the trial. Success means entering the 0.5 m radius before the 24 s deadline without a simultaneous failure. No stopping or dwelling is required.

## Train and evaluate

```sh
newrl train task=SpotNavigateIndoor task.num_envs=2048 seed=42 algo=ppo_shared \
  algo.entropy_coef=0.005 algo.symmetry_coef=1.0 algo.num_epochs=2 algo.num_minibatches=16 \
  algo.clamp_reward=true iterations=600 checkpoint_interval=100 logger.enabled=false \
  memory_profile_iters=0 status=false
python scripts/evaluate_indoor.py "$CKPT" --report eval.json
python scripts/evaluate_indoor.py "$CKPT" --blind --report masked.json
```

Set CKPT to the path printed by a new run. Evaluation uses route seed 511 versus 123 for training, on the same floor. It scores the first episode in each of 256 worlds per band. Repeated draws are possible. The room-change diagnostic uses Aster Hall's boundaries.

| Band | Arrivals | Changed room or gallery | Mean path traveled | Both spatial inputs zeroed |
|---|---:|---:|---:|---:|
| Short | 256 | 26 | 2.89 m | 212 |
| Medium | 256 | 115 | 6.29 m | 216 |
| Long | 256 | 223 | 12.51 m | 213 |

The original evaluation used the earlier penalty-only PPO Shared learner. Its saved evaluation includes 233 distinct route indices per band. Masked arrivals varied from 638 to 641 across two runs. Zeroing both inputs is an out-of-distribution test, and the planner still supplies directions. These scores measure guided locomotion on this floor. Map-free navigation, new buildings and dynamic obstacles remain untested.
