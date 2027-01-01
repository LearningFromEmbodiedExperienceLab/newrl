# NewRL

NewRL is a GPU-batched robot learning codebase built on Newton and PyTorch.
It provides locomotion and motion tracking tasks, PPO and GenPO++ learners,
and tools for inspecting, recording, and branching rollouts.

## Installation

Use Python 3.13, [uv](https://docs.astral.sh/uv/), and a CUDA-capable NVIDIA GPU.
Clone NewRL and Newton as sibling checkouts, then create the NewRL environment.
The project points to `../newton` for its editable Newton dependency and pins
version 1.9.0, so check out that tag before syncing.

```sh
git clone https://github.com/LearningFromEmbodiedExperienceLab/newrl.git
git clone --branch v1.9.0 https://github.com/newton-physics/newton.git
cd newrl
uv sync
```

For Viser, use `uv sync --extra viser`. The custom browser viewer also needs
Node.js 22.12 or newer to build its local frontend:

```sh
npm --prefix viewer ci
npm --prefix viewer run build
```

To install zsh completion, from the checkout run
`source scripts/install_zsh_completion.sh` (enables this shell and later ones).
The installer collects presets from each installed project in its own environment.
Tab reads a local cache. Project installation, updates and removal refresh it
automatically. See [zsh completion](docs/projects.md#zsh-completion).

## Basic usage

```sh
# Inspect a task
uv run newrl play task=AnymalLocoFlat

# Train a policy
uv run newrl train task=AnymalLocoFlat algo=ppo task.num_envs=4096

# Use an installed sibling project's algorithm from this checkout
uv run newrl train task=AnymalLocoFlat algo=newrl-algos:ppo_symaug

# Play a checkpoint in the custom viewer
uv run newrl play checkpoint=path/to/policy.pt num_envs=1

# Rewind and branch a stochastic rollout in one world
uv run newrl play-timeline checkpoint=path/to/policy.pt deterministic=false

# Score a run over 512 worlds and record two failed episodes
uv run newrl eval checkpoint=run:<run-id> video=fail:2
```

Namespaced tasks and algorithms automatically select their installed project
environment. Relative paths stay anchored in the directory you launched from.
Training checkpoints and profiles are stored under `newrl/outputs_train` in
UTC timestamped run directories, regardless of the launch directory.
See the [project guide](docs/projects.md#run-project-presets) for checkpoint
playback and combining projects.

Playback opens the custom viewer with the 1 m grid enabled. Open the URL it
prints. Use `viewer=none steps=100` for a short headless run, `viewer=gl`
for Newton GL, `viewer=viser` for Viser, or `viewer.port=0` to request a free port.

## Procedural scenes

The [navigation fixtures](https://github.com/LearningFromEmbodiedExperienceLab/newrl-scenes) include 18 layouts in six families. Try `newrl scene fetch office_02@2 --visual` for the split-level office. The scene repository also documents local Cycles bakes for textured layouts.

Use the [scene reproduction skill](skills/reproduce-scenes/SKILL.md) to rebuild
the five static interiors or install their versioned release archives. Set
`NEWRL_SCENE_SOURCE` to a folder or HTTP(S) mirror containing the ZIPs.
The default is the [public GitHub release](https://github.com/LearningFromEmbodiedExperienceLab/newrl-scenes/releases/tag/v1). Installed files
live in `~/.cache/newrl/scenes` unless you set `NEWRL_SCENE_CACHE`.

```sh
newrl scene list
newrl scene fetch aster_hall@1
newrl play task=SpotNavigateIndoor viewer=none num_envs=2 steps=3
newrl scene fetch courtyard@1 --visual --validation
newrl play 'task=SpotLocoIndoor(directory=scene:courtyard@1)' viewer=browser num_envs=1
```

Aster Hall supports the Spot navigation curriculum. Use SpotLocoIndoor to
inspect any of the five interiors. Local builds accept a directory path in
place of the versioned selector. Office is built directly by SpotLocoOffice.

## Features

- **Tasks and terrain.** Quadruped and wheeled locomotion, G1 motion tracking,
  procedural terrain, reconstructed meshes, contact sensors, and RGB or depth
  cameras. [Simulation and task design](docs/simulation.md)
- **Training.** PPO, PPO SymAug, GenPO++, and SuperMimic. The built-in trainer
  supports checkpoints, local Trackio logging, and multi-GPU training for on-policy
  learners. [Training reference](docs/training.md)
- **Visualization.** Robot follow, free camera controls, Gaussian splats,
  camera images, markers, video recording, and a timeline for rewinding and
  branching. [Viewer guide](docs/viewer.md)
- **Research projects.** Install separately managed projects with their own
  dependencies and namespaced presets. [Project guide](docs/projects.md) ·
  [Robot contribution guide](docs/robots.md)
- **Simulation APIs.** Stateful and stateless environments support explicit
  resets and checkpoints. [Design overview](design.md) ·
  [Benchmark guide](benchmarks/README.md)

## Troubleshooting

- **The browser viewer assets are missing.** Run the two npm commands under
  Installation from the source checkout.
- **Chrome cannot use WebGPU or picks the integrated GPU.** Check
  `chrome://gpu`. See the [NVIDIA offload flags](docs/viewer.md#chrome-webgpu-troubleshooting),
  or append `?renderer=webgl` to the viewer URL to use WebGL2.
- **A Gaussian camera task takes a long time to start.** The first simulator
  image can compile gsplat's CUDA extension. For a static scene preview with a
  policy that has no camera inputs, use `discard_unused_obs=true`.
  [Gaussian camera setup](docs/viewer.md#gaussian-camera-sensors)
- **Completion is missing a command or preset.** Rerun
  `source scripts/install_zsh_completion.sh` from the NewRL checkout after
  editing registrations or creating a project environment manually. Check the
  installer output for skipped projects.

## Citation

If you use NewRL in research, cite the software and record the Git revision
used for your experiments.

```bibtex
@misc{newrl,
  title = {NewRL},
  howpublished = {\url{https://github.com/LearningFromEmbodiedExperienceLab/newrl}},
  note = {Research software}
}
```
