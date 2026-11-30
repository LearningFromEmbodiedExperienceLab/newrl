# G1 Weave robot tracking

`task=G1WeaveRobotTracking` reuses the observations, rewards, termination,
truncation and reference sampling of `G1LAFAN1Tracking`. Only the robot and
reference source change. No object is spawned; object and contact arrays in the
motion archive are not loaded.

The G1 Inspire USD is bundled at `src/newrl/assets/robots/`, and the reference
archive and metadata are bundled at `data/weave/`. Its source task rewards,
observations, randomization and object settings are not imported.

```sh
newrl train task=G1WeaveRobotTracking algo=supermimic
newrl play task=G1WeaveRobotTracking viewer=none steps=5 task.num_envs=4
```

`task.mdp.dataset` can select another archive; its `meta.yaml` must be alongside
it. The archive frame rate must match the environment control rate (50 Hz by
default). Clip boundaries come from `motion_lengths`. Source wxyz quaternions
are converted to xyzw. Joint and body ordering is matched by name. Asset-only
fixed links are reconstructed with robot forward kinematics; missing articulated
bodies are rejected.

The Inspire asset exposes 53 scalar joints, including passive finger joints.
The existing NewRL action/state interface includes all 53; passive fingers have
zero PD gains. Observation widths therefore change with the robot, even though
the observation terms are identical. The imported asset supplies finger coupling.
Tracking rewards retain the original body selection, without adding fingertip or
object rewards. Motions that relied on object support may be harder to reproduce
without that object.

To run the real-data integration test (including one small SuperMimic update):

```sh
NEWRL_TEST_WEAVE=1 \
  python -m unittest discover -s tests -p test_weave.py -v
```
