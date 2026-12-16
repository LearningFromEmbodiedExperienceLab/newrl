# Research projects

## Create and manage projects

Install NewRL in your current environment to expose the `newrl` command.
From an existing NewRL development environment, refresh the entry point
with `uv pip install --no-deps -e .`.

```sh
newrl project create foo_project
newrl project install https://github.com/team/foo_project.git
newrl project install git@github.com:team/foo_project.git
newrl project list
newrl project update --all
newrl project update foo_project
newrl project remove foo_project
```

With an editable NewRL checkout, this creates the project under the
`newrl-projects/` directory beside the checkout. With an installed package,
the default is `newrl-projects/` under the current directory. Use `--dir`
to choose the parent directory.

`project install` clones the repository, creates its own Python 3.13 `.venv`,
and installs the project with `uv pip install -e .`. The repository must declare
a `newrl.projects` entry point.
If environment setup fails, the checkout is retained so its dependency sources
can be adjusted before retrying setup.
`project list` shows project checkouts under the selected parent.
`project remove` prompts before deleting a checkout, including its environment,
assets, and uncommitted work. Pass `--yes` to confirm in scripts.
All project commands accept `--dir` to select their parent directory.

Follow the generated README to create the project's own environment and
install the package. Each project chooses its dependency sources and indexes
and can use `uv pip install` without a lockfile.

## Run project presets

Run `train`, `play` and `play-timeline` from the NewRL checkout. The launcher
recognizes project namespaces in `task=`, `algo=` and `task.robots.<entity>=`,
including factory calls. No project activation or directory change is needed.

```sh
uv run newrl train task=AnymalLocoFlat algo=newrl-algos:ppo_symaug
uv run newrl play 'task=newrl-atec:LYM1LocoFlat(history=2)' num_envs=1
```

If the active environment provides all requested namespaces, NewRL uses it.
Otherwise it matches the `newrl.projects` entry points declared by local
checkouts and checks their installed `.venv` metadata before launching.
Only the selected environment loads plugins. NewRL keeps the caller's working
directory for relative checkpoints, downloads and training outputs. It does
not install or synchronize packages at launch.

For checkpoint-only playback, multiple matching environments, or a checkout
outside the default parent, put `--project` before the overrides. Use a
directory name from `newrl project list` or a path to the checkout.

```sh
uv run newrl play --project newrl-algos checkpoint=path/to/policy.pt
uv run newrl play-timeline --project ../other/foo_project checkpoint=path/to/policy.pt
```

A task and algorithm from different projects must be installed together in
one environment. Select that environment explicitly with `--project` if
needed. The launcher never combines separate environments' import paths.
Custom scripts can still call `newrl.projects.load_projects()` to load the
projects installed in their own interpreter.

## Zsh completion

From the NewRL checkout, run `source scripts/install_zsh_completion.sh`.
The installer queries each local checkout with its own `.venv/bin/python`.
A missing environment or failed registration produces a warning and leaves
other projects available. The generated table lives in
`~/.local/share/newrl/newrl-completion.zsh` unless you set `NEWRL_COMPLETION`.

- Use Tab after `newrl train algo=`, `newrl play task=` or
  `newrl play-timeline --project ` to browse available choices.
- `task.robots.robot=` offers built-in and namespaced robot presets. A
  project's unqualified robots appear after selecting that project by
  name or choosing one of its namespaced tasks or algorithms.
- `newrl project update` and `newrl project remove` complete checkout
  names, including checkouts that still need environment setup.

Once installed, successful `project install`, `project update` and
`project remove` operations in the default project directory rebuild the
table. A partially successful bulk update refreshes it once. Open shells
pick up a replaced table on the next Tab without starting Python. Rerun
the installer after local edits to preset registrations or manual installs.

## Project robots and assets

See the [robot contribution guide](robots.md) for asset preparation, ownership,
factory configuration and validation.

Register an importable, zero-argument robot factory in the project callback.

```python
def register(store, project):
    store.store(f"{project}:MyRobot", my_robot, group="robot")
```

The factory returns a `RobotConfig` with a resolved USD asset path. It can use
files shipped with the project, download from a project-managed store, or
use assetx. Registration and listing are lazy. Checkpoints preserve the
factory's import path, so define it at module scope.

```sh
newrl robots list
newrl play task=AS2WSphereLocoFlat task.robots.robot=my_project:MyRobot
```

Projects using assetx can additionally register a namespaced `Recipe` under
`asset`. Set its name to the registered name and call
`cooked_robot(name, robot_model_dir())` in the factory. Cooked bundles use
namespace subdirectories. List and explicitly rebuild recipes with
`newrl assets list` and `newrl assets rebuild my_project:MyRobot`.
Projects control acquisition of all other assets through their own factories.

## Body forces and mechanism commands

Attach mechanisms to a robot through `RobotConfig.mechanisms` or to a named
object through `EnvironmentConfig.object_mechanisms`. All variants of an object
share the same mechanism configuration. A body-only mechanism can leave
`dofs` unset. In `apply_substep`, add a world-frame force and torque about the
body COM to `state.body_f`. The environment clears forces before perturbations
and mechanisms. Use capture-safe Warp kernels and preserve other contributions.

Expose held tensors in `Mechanism.commands`, include them in `checkpoint_views`
and clear selected rows on reset. An action declares pairs such as
`mechanism_outputs = (("vehicle.motors", "throttle"),)`. During initialization
the layout binds those keys in `self.command_buffers` and rejects duplicate
writers. After action and command processing, `update_control(state)` runs once
per control step outside the captured physics loop. Write into the existing
buffers in place. Optional `visualizations(name)` returns marker and state
sampler pairs for browser playback.

Use `entity.find_sites(pattern)` for names and local indices. During binding,
`entity.bind_sites(scene.model, names)` resolves asset sites in query order.
The bound sites expose world pose, twist at the site origin and a world
Jacobian with articulation-local columns. Pose quaternions are XYZW. Twist and
Jacobian rows are linear first. All variants must agree on site names and order.
