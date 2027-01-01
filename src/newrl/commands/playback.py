"""Task and policy setup shared by the playback commands."""

from dataclasses import dataclass, field, replace

import torch

from newrl.core.learners import LearnerConfig
from newrl.commands import with_used_observations
from newrl.core.configs import EnvironmentConfig
import newrl.tasks.presets  # Register built-in task presets.
from newrl.core.env import StatefulEnvironment
from newrl.tasks.hiking.mdp import HikingMDP
from newrl.sensors.contact import ContactSensorConfig
from newrl.visualizations.configs import validate_playback_speed
from newrl.utils.config import load
from newrl.utils.checkpoints import resolve_checkpoint


@dataclass
class PlaybackConfig:
    task: EnvironmentConfig | None = None
    # Keep the task's timeout, which ends and resets episodes after its own
    # step count. False removes it, so only terminations end an episode.
    timeout: bool = True
    checkpoint: str | None = None
    deterministic: bool = True
    # Act with the Polyak-averaged actor, for learners that keep one.
    ema: bool = False
    algo: LearnerConfig | None = field(default=None, metadata={"preset_group": "algo"})
    discard_unused_obs: bool = False
    randomize_hiking_spawns: bool = False
    status: bool = True
    speed: float = 1.0

    def __post_init__(self) -> None:
        validate_playback_speed(self.speed)


def use_ema_actor(policy) -> None:
    use = getattr(policy, "use_ema_actor", None)
    if use is None:
        raise ValueError("ema=true needs a learner that keeps an averaged actor, such as SAC")
    use()


def build_playback(
    cfg: PlaybackConfig, *, default_worlds: int, num_envs: int | None = None,
    task_visualizations: bool = False, snapshot: dict | None = None,
    physical_fields: tuple[tuple[str, str], ...] = (),
):
    task = cfg.task
    algo = cfg.algo
    weights = None
    checkpoint = snapshot
    if cfg.checkpoint is not None:
        path = resolve_checkpoint(cfg.checkpoint)
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint is not None:
        saved_config = checkpoint["config"]
        version = saved_config.get("version")
        if version is None:
            # Legacy checkpoints tagged the outer config as __main__.TrainConfig.
            saved_config = saved_config["fields"]
        elif version != 1:
            raise ValueError(f"Unsupported checkpoint config version {version!r}")
        if task is None:
            task = replace(load(saved_config["task"]), num_envs=default_worlds)
        algo = load(saved_config["algo"])
        if not isinstance(algo, LearnerConfig):
            raise ValueError(f"Unsupported checkpoint algorithm {type(algo).__name__}")
        if cfg.algo is not None and cfg.algo.algo_id != algo.algo_id:
            raise ValueError(
                f"Checkpoint contains {algo.algo_id}, requested {cfg.algo.algo_id}"
            )
        if cfg.checkpoint and cfg.checkpoint.startswith("run:"):
            print(f"Loaded {path.name} from {cfg.checkpoint}", flush=True)
        weights = checkpoint["policy"]
        del checkpoint
    if task is None:
        raise ValueError("Specify task=<preset> or checkpoint=<path>")
    if num_envs is not None:
        task = replace(task, num_envs=num_envs)
    if (
        isinstance(task.mdp, HikingMDP) and task.mdp.spawn_index is None
        and not cfg.randomize_hiking_spawns
    ):
        task = replace(task, mdp=replace(task.mdp, spawn_index=0))
    prepare_task = getattr(algo, "prepare_task", None)
    if prepare_task is not None:
        task = prepare_task(task)
    if cfg.discard_unused_obs:
        task = with_used_observations(task, algo)

    if task_visualizations:
        # Contact history must be enabled before the solver is constructed.
        contact_fields = tuple(
            (name, field)
            for name, sensor in task.sensors.items()
            if isinstance(sensor, ContactSensorConfig) and sensor.track_contact_pose
            for field in (
                "current_contact_pose_w", "current_contact_pose_valid",
                "last_contact_pose_w", "last_contact_pose_valid",
            )
        )
        task = replace(task, output_physical_fields=tuple(dict.fromkeys(
            (*task.output_physical_fields, *contact_fields)
        )))

    if physical_fields:
        # The scene allocates sensor state for the outputs it is built with.
        task = replace(task, output_physical_fields=tuple(dict.fromkeys(
            (*task.output_physical_fields, *physical_fields)
        )))

    if not cfg.timeout:
        task.mdp.truncations.pop("timeout", None)
    env = StatefulEnvironment(task)
    policy = None
    if algo is not None:
        policy = algo.build(env)
        if weights is not None:
            policy.load_state_dict(weights)
        policy.eval()
    if cfg.ema:
        use_ema_actor(policy)
    return env, policy


