# Code map

How NewRL fits together and where to change things. [AGENTS.md](../AGENTS.md) holds
the rules and contracts; this page helps you find the code. Paths are relative to
`src/newrl/` unless they start with another top-level directory.

## A training run

```text
newrl train task=T algo=A
  cli.py                  picks a project environment if T or A is namespaced
  commands/train.py       TrainConfig, the loop, checkpoints, logging
    utils/config.py       turns presets and overrides into dataclasses
    core/env.py           StatefulEnvironment(task)
    cfg.algo.build(env)   the learner

each iteration
  learner.collect(env, carry)          algos/rollout.py: collect_rollout
    learner.act → env.step_ → learner.record → reset finished worlds
  learner.train_op()                   the algorithm's own file
  metrics → monitor run files and Trackio, checkpoint every checkpoint_interval
```

Off-policy learners collect through `OffPolicyExperience` in
`algos/common/experience.py`, which calls `collect_rollout` and owns the replay.
A learner with a `warmup` method fills its replay before the first iteration.
For online starts sampled from prior checkpoints, an optional task method
`prepare_prior_reset(prior, fresh)` can supply fresh commands before restoration.
It does not modify the transitions used for offline replay.

One environment step, in `core/env.py`:

```text
step_ → _step
  _physics_step     clamp the action, write targets, run the substeps, read the scene
    _simulate       per substep: action, collision, perturbations, mechanisms, solver, contact sensors
  mdp.step          rewards and metrics → advance counters, history and task state
                    → terminations and truncations → observations
```

Rewards see decision-time goals and history, so a velocity command that changes this
step is scored at its old value. Endings and observations see the
successor state. The environment never resets itself; the collector does.

## Who owns what

| Part | Where |
| --- | --- |
| Contracts for environments, scenes, learners, sensors and terms | `core/` |
| Physics state, step, reset, checkpoints | `core/env.py` |
| Model building, entities, reading physical fields | `core/scene.py` |
| MDP lifecycle and term interfaces | `core/mdp/base.py`, `core/mdp/terms.py` |
| Reusable observations, rewards, actions, endings, metrics | `mdp/` |
| Task presets, task MDPs and task-specific terms | `tasks/<family>/` |
| Velocity commands, pose noise, spawns | `tasks/locomotion/mdp.py` (`VelocityMDP`) |
| [Consecutive jumps](jump-chain.md): touchdown handoff, graded payments, whole-chain evaluation | `tasks/maneuver/chain.py` (`JumpChainMDP`), `scripts/jump_chain_prior.py`; `commands/evaluate.py` calls `MDP.episode_success` before resetting worlds. The task's optional `prior_reset_rows` picks which checkpoints online resets start from. |
| Replaying a recorded archive under another task to relabel it | `algos/common/relabel.py` |
| Robots, terrains, sensors | `assets/robots/`, `terrains/`, `sensors/` |
| Solver backends (MuJoCo Warp, Steel) | `solver_adapters.py`, `steel.py` |
| Collision backends | `collision.py`, `terrain_collision.py`, `terrain_grid.py`, `box_bvh.py` |
| Learners | `algos/<name>.py`, `algos/supermimic/` |
| Parts shared by learners | `algos/common/` |
| Run and checkpoint lookup, resuming, code versions | `utils/checkpoints.py`, `utils/resume.py`, `utils/code_version.py` |
| Playback | `commands/play*.py`, `visualizations/` |
| Experiment monitor and dashboard | `monitor/` |
| Scoring checkpoints and recording episodes | `commands/evaluate.py`, `visualizations/recording.py` |
| Browser viewer frontend (JavaScript) | `viewer/`, built into `visualizations/browser_assets/` |

`PPO`, `PPOShared`, `PPOSymAug`, `GenPO`, `SAC`, `Qflex` and `SuperMimic` are
separate implementations. `FlashSAC` is the exception: it subclasses `SAC`, so a
change to `algos/sac.py` also changes FlashSAC. Qflex shares only the parts in
`algos/common/`.

Research learners and tasks live in separate project repositories that import
NewRL. They can break when a module here moves, so search them too before renaming.

## Where to add things

| To add | Do this |
| --- | --- |
| Reward, observation or metric term | A dataclass in `mdp/`, or beside the task if only that task uses it. Declare `physical_fields`, and `bounds` for rewards. |
| Task | A config factory in `tasks/`, registered with `cs.store(name, factory, group="task", factory=True)`. Import a new module from `tasks/presets.py`. |
| Task state or commands | Subclass the nearest MDP and extend `initial_state`, `prepare_reset`, `finalize_reset`, `_advance_task_state` and `replay_fields` as needed. |
| Learner | One file in `algos/` with a config (`algo_id`, `build(env)`), registered in group `algo` and imported in `algos/__init__.py`. The contract is in `core/learners.py`. |
| Learner option, or a new default | A field on the config dataclass at the top of that learner's file, such as `PPOConfig` in `algos/ppo.py`. Validate it in `__post_init__`. |
| Robot, terrain or solver | A preset in group `robot`, `terrain` or `solver`. See [robots](robots.md) and [simulation](simulation.md). |
| Experiment that does not belong in core | A [project](projects.md). |

Two optional config hooks change a run before the environment is built:
`for_task(task)` fills in task-dependent learner settings, and `prepare_task(task)`
edits the task. Observation groups that the learner does not declare are dropped.

## What catches people out

**Captured GPU work.** There are three separate layers, each with its own switch:

- Physics substeps: a Warp CUDA graph, `task.graph_capture`.
- `mdp.step` and `learner.act`: `torch.compile` with `fullgraph=True`, so no
  data-dependent Python branches, `.item()` or prints. Switches:
  `task.compile_mdp` and `compile_policy`.
- Learner updates: `CapturedUpdate` in `algos/common/capture.py` runs a few normal
  updates, then records one and replays it. Switch: usually `algo.capture_update`;
  SuperMimic has one per update.

Python inside a captured update does not run on replay. Input shapes and dtypes,
parameter and optimizer storage, and plain-number optimizer settings must stay
fixed, and `CapturedUpdate` raises when they change. Pass anything that varies as
an input tensor. SAC draws its noise outside the capture for this reason. Call
`reset()` on the capture after loading optimizer state.

To debug a learner update, turn off `algo.capture_update`, and `algo.compile_update`
where the learner has it. Then compare against the captured version.

**State.** Anything that decides future behaviour must be in `mdp_state` or the
simulator checkpoint, or resets, replay and branching go wrong. List task memory
in `replay_fields`. Learner state that crosses steps goes in the carry.

**Replay is not checkpointed.** `resume=` starts a new run that restores the learner
and refills replay with the loaded policy, so it branches from the parent run
instead of continuing it exactly.

**Endings.** `terminated` stops value bootstrapping. `done` also includes truncation,
and only ends the trace.

**Actions.** The environment clamps actions. Replay stores the policy's own action,
and rewards see the executed one.

**Rewards are not scaled by `dt`.**

## Where output goes

- `outputs_train/<task>/checkpoints/<time>-<run id>/`: checkpoints, plus `code/`
  with the commit and uncommitted changes. Refer to them as
  `checkpoint=run:<run id>[:<iteration>]`.
- `outputs_train/<task>/profiles/`: GPU memory charts.
- Monitor run files in the checkpoint directory: `run.json`, `metrics.jsonl`,
  `heartbeat.json`, `notes.json`. See [training](training.md#monitor).
- Trackio: metrics. See [training](training.md#trackio).

## Tests

Tests are `unittest` files in `tests/`, mostly one per feature, and many need a GPU.
Good starting points:

| Changed | Run |
| --- | --- |
| Environment, resets, replay of state | `test_environment`, `test_branch_rollouts` |
| MDP, rewards, observations | `test_mdp_features`, `test_reward_bounds`, `test_observation_history` |
| Off-policy learners | `test_sac`, `test_qflex`, `test_experience`, `test_replay_compact`, `test_prior` |
| On-policy learners | `test_ppo`, `test_ppo_shared`, `test_genpo` |
| SuperMimic | `test_supermimic`, `test_supermimic_learning`, `test_tracking_environment` |
| Config, checkpoints, resuming | `test_config`, `test_checkpoints`, `test_resume` |
| Collision and terrain | `test_terrain_collision`, `test_terrain_generation`, `test_terrain_grid`, `test_box_bvh` |

## Reading further

[Training](training.md) · [Simulation](simulation.md) · [Viewer](viewer.md) ·
[Projects](projects.md) · [Robots](robots.md)
