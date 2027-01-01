"""Train a learner on a NewRL environment."""

from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path
import os
import copy
from secrets import token_hex
from time import perf_counter

from setproctitle import setproctitle
import torch
import torch.distributed as dist
from tensordict import TensorDict

from newrl.core.learners import CollectionStats, TrainingConfig, Learner
from newrl.algos.rollout import learner_reset
from newrl.commands import with_used_observations
from newrl.core.configs import EnvironmentConfig
import newrl.tasks.presets  # Register built-in task presets.
from newrl.core.env import StatefulEnvironment
from newrl.projects import load_projects
from newrl.utils.config import ConfigError, dump, main
from newrl.utils.checkpoints import TRAIN_OUTPUT_DIR, resolve_checkpoint
from newrl.utils.code_version import code_versions, save_code_versions
from newrl.utils.logging import RunLogger, TrackioConfig
from newrl.utils.profiling import RolloutProfiler
from newrl.utils.nan_guard import check_metrics_finite, check_module_finite
from newrl.utils.status import StatusBoard, gpu_memory_row, quiet_simulator_logs
from newrl.utils.resume import load_training_checkpoint, restore_learner, resumed_config
from newrl.utils.training_status import TrainingStatus
from newrl.utils.memory import CudaMemoryProfiler, replay_bytes, write_memory_chart
from newrl.utils.distributed import broadcast_module, max_times, rank, training_process, world_size


@dataclass
class TrainConfig:
    task: EnvironmentConfig
    algo: TrainingConfig = field(metadata={"preset_group": "algo"})
    seed: int = 0
    # Total updates. A resumed run counts the updates before its checkpoint.
    iterations: int = 2000
    # Start a new run from a checkpoint path or run:<run-id>[:<iteration>]. The
    # checkpoint supplies the configuration and other overrides apply on top.
    resume: str | None = None
    logger: TrackioConfig = field(default_factory=TrackioConfig)
    checkpoint_interval: int = 250
    preview_interval: int = 0
    episode_log_interval: int = 500
    rollout_profile_interval: int | None = None
    rollout_profile_steps: int = 16
    compile_policy: bool = True
    memory_profile_iters: int = 5
    memory_profile_warmup: int = 2
    discard_unused_obs: bool = True
    nan_guard: bool = True
    # Control steps collection may run ahead of these checks. Zero waits for each one, for debugging.
    # Every check still finishes before the next learner update.
    nan_guard_delay: int = 4
    status: bool = True

    def __post_init__(self) -> None:
        interval = self.rollout_profile_interval
        if interval is not None and (type(interval) is not int or interval < 0):
            raise ValueError("rollout_profile_interval must be a nonnegative integer")
        if type(self.rollout_profile_steps) is not int or self.rollout_profile_steps < 1:
            raise ValueError("rollout_profile_steps must be a positive integer")
        if interval and self.rollout_profile_steps > interval:
            raise ValueError("rollout_profile_steps cannot exceed rollout_profile_interval")
        if type(self.episode_log_interval) is not int or self.episode_log_interval < 1:
            raise ValueError("episode_log_interval must be a positive integer")
        if type(self.preview_interval) is not int or self.preview_interval < 0:
            raise ValueError("preview_interval must be a nonnegative integer")
        if type(self.nan_guard_delay) is not int or self.nan_guard_delay < 0:
            raise ValueError("nan_guard_delay must be a nonnegative integer")
        if self.checkpoint_interval < 0:
            raise ValueError("checkpoint_interval must be non-negative")
        if self.memory_profile_iters < 0 or self.memory_profile_warmup < 0:
            raise ValueError("Memory profiling iteration counts must be non-negative")


def _task_output_dir(task: str) -> Path:
    if task in ("", ".", "..") or Path(task).name != task:
        raise ValueError("task.name must be a single directory name")
    return TRAIN_OUTPUT_DIR / task


def _make_logger(
    cfg: TrainConfig, *, run_id: str | None = None, provenance: dict[str, object] | None = None,
    directory: Path | None = None,
) -> RunLogger:
    if not cfg.logger.enabled:
        return RunLogger(cfg.logger, cfg)

    task = cfg.task.name
    algo = cfg.algo.name
    run_id = token_hex(4) if run_id is None else run_id
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%SZ")
    suffix = cfg.logger.name if cfg.logger.name is not None else f"{task}-{algo}-{timestamp}"
    logger_cfg = replace(
        cfg.logger,
        name=suffix,
        group=cfg.logger.group if cfg.logger.group is not None else task,
    )
    run_config = {
        item.name: getattr(cfg, item.name)
        for item in fields(cfg)
        if item.name not in ("task", "algo")
    }
    robots = sorted({
        factory.__name__.removeprefix("assetx_").removeprefix("newton_")
        for factory in cfg.task.robots.values()
    })
    run_config.update(
        run_id=run_id,
        task=task,
        robot=robots[0] if len(robots) == 1 else robots,
        algo=cfg.algo.algo_id,
        task_config=cfg.task,
        algo_config=cfg.algo,
        logger=logger_cfg,
        world_size=world_size(),
        total_num_envs=cfg.task.num_envs * world_size(),
        **(provenance or {}),
    )
    return RunLogger(logger_cfg, run_config, run_id=run_id, directory=directory)


def _save_checkpoint(
    directory: Path,
    policy: Learner,
    cfg: TrainConfig,
    iteration: int,
    frames: int,
    *, preview: bool = False,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / ("preview.pt" if preview else f"checkpoint_{iteration:06d}.pt")
    temporary = destination.with_suffix(".tmp")
    try:
        torch.save(
            {
                **({"policy": policy.state_dict()} if preview else policy.training_state_dict()),
                "config": {
                    "version": 1,
                    **{item.name: dump(getattr(cfg, item.name)) for item in fields(cfg)},
                },
                "iteration": iteration,
                "env_frames": frames,
            },
            temporary,
        )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


@main(TrainConfig, base=resumed_config)
def train(cfg: TrainConfig) -> None:
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and cfg.algo.algo_id not in ("ppo", "ppo_shared", "ppo_symaug", "genpo"):
        raise ValueError("Distributed training supports ppo, ppo_shared, ppo_symaug, and genpo")
    with training_process():
        _train(cfg)


def _train(cfg: TrainConfig) -> None:
    if cfg.status:
        quiet_simulator_logs()
    title = f"{cfg.task.name}-{cfg.algo.name}-ETA:"
    setproctitle(f"{title}--:--:--")
    run_id = token_hex(4)
    run_name = f"{datetime.now(UTC):%Y%m%d-%H%M%SZ}-{run_id}"
    provenance = {}
    patches = {}
    if rank() == 0:
        provenance["code"], patches = code_versions()
    checkpoint = None
    start = frames = 0
    if cfg.resume is not None:
        path = resolve_checkpoint(cfg.resume).resolve()
        checkpoint = load_training_checkpoint(path)
        start, frames = checkpoint["iteration"], checkpoint["env_frames"]
        if start >= cfg.iterations:
            raise ConfigError(f"{path.name} already completed {start} updates. Set iterations above {start}.")
        # Pin the file, because run:<run-id> follows the latest checkpoint.
        cfg = replace(cfg, resume=str(path))
        provenance.update(parent_run=path.parent.name.rpartition("-")[2], parent_iteration=start)
    # Persist task-dependent learner defaults in logs and checkpoints.
    for_task = getattr(cfg.algo, "for_task", None)
    if for_task is not None:
        cfg = replace(cfg, algo=for_task(cfg.task))
    prepare_task = getattr(cfg.algo, "prepare_task", None)
    if prepare_task is not None:
        # Retain the prepared task in logger/checkpoint config as well as the env.
        cfg = replace(cfg, task=prepare_task(cfg.task))
    if cfg.rollout_profile_interval is None:
        cfg = replace(cfg, rollout_profile_interval=500 if cfg.task.graph_capture else 0)
    run_dir = _task_output_dir(cfg.task.name) / "checkpoints" / run_name
    checkpoint_dir = (
        run_dir
        if cfg.checkpoint_interval or cfg.preview_interval or cfg.logger.enabled
        else None
    )
    torch.manual_seed(cfg.seed)
    cfg.task.mdp.seed = cfg.seed
    task = copy.deepcopy(cfg.task) if world_size() > 1 else cfg.task
    worker_seed = cfg.seed + rank() * 1000003
    task.mdp.seed = worker_seed
    if world_size() > 1:
        task.device = f"cuda:{os.environ['LOCAL_RANK']}"
        if task.randomization is not None:
            task.randomization = replace(task.randomization, seed=(task.randomization.seed + worker_seed) % 2**64)
    primary = rank() == 0
    profiler = None
    memory_metrics = {}
    memory_samples = []
    memory_profile_end = min(
        cfg.iterations, start + cfg.memory_profile_warmup + cfg.memory_profile_iters
    )
    if cfg.memory_profile_iters and primary:
        profiler = CudaMemoryProfiler(torch.device(task.device))
        profiler.begin_phase()
    task = with_used_observations(task, cfg.algo) if cfg.discard_unused_obs else task
    # Let the local leader prepare lazy assets before other workers use the cache.
    local_leader = int(os.environ.get("LOCAL_RANK", "0")) == 0
    if world_size() > 1 and not local_leader:
        dist.barrier()
    env = StatefulEnvironment(task, nan_guard=cfg.nan_guard)
    env.guard_delay = cfg.nan_guard_delay
    if primary:
        print(env.describe(), flush=True)
    if world_size() > 1 and local_leader:
        dist.barrier()
    if profiler is not None:
        memory_metrics.update(profiler.end_phase("env_build"))
    policy = cfg.algo.build(env)
    if checkpoint is not None:
        restore_learner(policy, checkpoint, cfg.algo, env)
        checkpoint = None
        if primary:
            print(f"Resumed {cfg.resume} at update {start} of {cfg.iterations}", flush=True)
    policy.episode_stats.interval = cfg.episode_log_interval
    if world_size() > 1:
        broadcast_module(policy)
    torch.manual_seed(worker_seed)
    if cfg.compile_policy:
        policy.act = torch.compile(policy.act, fullgraph=True)
    carry = learner_reset(policy, env.reset())
    logger = _make_logger(cfg, run_id=run_id, provenance=provenance, directory=checkpoint_dir) if primary else None
    if logger is not None and logger.name is not None:
        title = f"{logger.name}-ETA:"
        setproctitle(f"{title}--:--:--")
    board = StatusBoard() if cfg.status and primary else None
    active = None
    if primary and checkpoint_dir is not None:
        save_code_versions(checkpoint_dir / "code", provenance["code"], patches)
        active = checkpoint_dir / ".preview-enabled"
        request = checkpoint_dir / ".preview-request"
    try:
        if active is not None:
            active.touch()
            print(f"Monitor with newrl play-attach {checkpoint_dir}", flush=True)
        if world_size() > 1:
            dist.barrier()
            if primary:
                message = f"All {world_size()} workers ready. Starting rollout collection."
                if board is None:
                    print(message, flush=True)
                else:
                    board.event(message)
        display = TrainingStatus(
            task.name, cfg.algo.name, task.num_envs * world_size(), cfg.iterations, cfg.episode_log_interval,
        )
        next_refresh = 0.0

        def report_collection(stats: CollectionStats, iteration: int) -> None:
            nonlocal frames
            for offset, values in stats.episode_windows:
                check_metrics_finite(values, "episode statistics")
                display.record_window(frames + offset, values)
                if logger is not None:
                    logger.log({**values, "env_frames": frames + offset}, iteration=iteration)
                if primary and board is None:
                    summary = " ".join(f"{key}={value:.4f}" for key, value in values.items())
                    print(f"env_frames={frames + offset} {summary}", flush=True)
            frames += stats.frames

        # Optional warmup phase
        warmup = getattr(policy, "warmup", None)
        if warmup is not None:
            carry, stats = warmup(env, carry)
            report_collection(stats, start)

        sampler = None
        if primary and cfg.rollout_profile_interval and env.device.type == "cuda":
            sampler = RolloutProfiler(env.device, cfg.rollout_profile_interval, cfg.rollout_profile_steps)
            env.rollout_profiler = sampler
        loop_start = perf_counter()
        for iteration in range(start, cfg.iterations):
            sample_memory = profiler is not None and (
                iteration == start
                or cfg.memory_profile_warmup <= iteration - start
                < cfg.memory_profile_warmup + cfg.memory_profile_iters
            )
            if sample_memory:
                profiler.begin_phase()
            iteration_start = perf_counter()
            carry, stats = policy.collect(env, carry)
            if env.device.type == "cuda":
                torch.cuda.synchronize(env.device)
            rollout_time = perf_counter() - iteration_start
            if sample_memory:
                memory_metrics.update(profiler.end_phase("rollout"))
                memory_metrics.update(profiler.rollout(policy, carry))
                profiler.begin_phase()
            training_start = perf_counter()
            update_metrics = policy.train_op()
            if cfg.nan_guard:
                check_metrics_finite(update_metrics, f"learner update metrics (iteration {iteration})")
                check_module_finite(policy, f"learner state after update (iteration {iteration})")
            metrics = dict(update_metrics)
            training_end = perf_counter()
            if sample_memory:
                memory_metrics.update(profiler.end_phase("update"))
                memory_metrics.update(profiler.environment(env))
                memory_metrics.update(profiler.learner(policy))
                memory_metrics["memory/warmup"] = int(iteration - start < cfg.memory_profile_warmup)
                metrics.update(memory_metrics)
                memory_samples.append(memory_metrics.copy())
                memory_metrics.clear()
            rollout_time, training_time, iteration_time = max_times(
                (rollout_time, training_end - training_start, training_end - iteration_start), env.device
            )
            rollout_frames = stats.frames
            if sampler is not None:
                sample = sampler.read()
                if sample:
                    display.record_profile(frames + stats.frames, sample)
                    metrics.update(sample)
            report_collection(stats, iteration)
            if (replay := replay_bytes(policy)) is not None:
                metrics["performance/replay_mib"] = replay / 2**20
            metrics.update(
                {
                    "performance/rollout_fps": rollout_frames / rollout_time,
                    "performance/rollout_time": rollout_time,
                    "performance/training_time": training_time,
                    "performance/iter_time": iteration_time,
                    "performance/train_steps_per_s": rollout_frames / iteration_time,
                    "env_frames": frames,
                }
            )
            if logger is not None:
                logger.log(metrics, iteration=iteration + 1)
            completed = iteration + 1
            remaining = round(
                (perf_counter() - loop_start) / (completed - start) * (cfg.iterations - completed)
            )
            hours, remainder = divmod(remaining, 3600)
            minutes, seconds = divmod(remainder, 60)
            eta = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
            if logger is not None:
                logger.heartbeat(
                    iteration=completed, env_frames=frames, eta=eta, pid=os.getpid(),
                )
            setproctitle(f"{title}{eta}")
            size = board.size if board is not None else None
            if board is not None and (size is None or training_end >= next_refresh or completed == cfg.iterations):
                next_refresh = training_end + 0.25
                gpu = None
                if env.device.type == "cuda":
                    free, total = torch.cuda.mem_get_info(env.device)
                    gpu = gpu_memory_row(
                        used=total - free,
                        total=total,
                        allocated=torch.cuda.memory_allocated(env.device),
                        reserved=torch.cuda.memory_reserved(env.device),
                        replay=replay,
                    )
                board.update(display.rows(
                    metrics, completed=completed, eta=eta, size=size,
                    trackio_path=None if logger is None else logger.path,
                    gpu=gpu,
                ))
            elif primary and board is None:
                summary = " ".join(f"{key}={value:.4f}" for key, value in metrics.items())
                print(f"iter={iteration} env_frames={frames} {summary}", flush=True)
            if memory_samples and completed == memory_profile_end:
                chart_path = (
                    _task_output_dir(cfg.task.name)
                    / "profiles" / run_name / "gpu_memory.svg"
                )
                write_memory_chart(chart_path, memory_samples)
                message = f"Saved GPU memory chart to {chart_path}"
                if board is None:
                    print(message, flush=True)
                else:
                    board.event(message)
            if active is not None:
                requested = request.exists()
                if requested:
                    request.unlink(missing_ok=True)
                if requested or (cfg.preview_interval and (
                    completed % cfg.preview_interval == 0 or completed == cfg.iterations
                )):
                    _save_checkpoint(checkpoint_dir, policy, cfg, completed, frames, preview=True)
            if primary and cfg.checkpoint_interval and (completed % cfg.checkpoint_interval == 0 or completed == cfg.iterations):
                path = _save_checkpoint(checkpoint_dir, policy, cfg, completed, frames)
                message = f"Saved checkpoint {path}"
                if board is None:
                    print(message, flush=True)
                else:
                    board.event(message)
    except (KeyboardInterrupt, SystemExit):
        if logger is not None:
            logger.finish("stopped")
            logger = None
        raise
    except Exception:
        if logger is not None:
            logger.finish("crashed")
            logger = None
        raise
    finally:
        if active is not None:
            active.unlink(missing_ok=True)
            request.unlink(missing_ok=True)
        if board is not None:
            board.close()
        if logger is not None:
            logger.finish()


def main(argv: list[str] | None = None) -> None:
    load_projects()
    import newrl.experiments  # Register built-in experiment presets.
    train(argv)
