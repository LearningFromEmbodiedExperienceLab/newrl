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

from newrl.algos.interfaces import TrainingConfig, Learner
from newrl.commands import with_used_observations
from newrl.configs import EnvironmentConfig
from newrl.env import StatefulEnvironment
from newrl.mdp.base import RewardGroup
from newrl.projects import load_projects
from newrl.utils.config import dump, main
from newrl.utils.logging import RunLogger, WandbConfig
from newrl.utils.nan_guard import check_metrics_finite, check_module_finite
from newrl.utils.status import StatusBoard, format_count, format_rate, gpu_memory_row, quiet_simulator_logs
from newrl.utils.memory import CudaMemoryProfiler, replay_bytes, write_memory_chart
from newrl.utils.distributed import broadcast_module, max_times, rank, reduce_sum, training_process, world_size

TRAIN_OUTPUT_DIR = Path("outputs_train")


@dataclass
class TrainConfig:
    task: EnvironmentConfig
    algo: TrainingConfig = field(metadata={"preset_group": "algo"})
    seed: int = 0
    iterations: int = 2000
    logger: WandbConfig = field(default_factory=WandbConfig)
    checkpoint_interval: int = 250
    compile_policy: bool = True
    memory_profile_iters: int = 5
    memory_profile_warmup: int = 2
    discard_unused_obs: bool = True
    nan_guard: bool = True
    status: bool = True

    def __post_init__(self) -> None:
        if self.checkpoint_interval < 0:
            raise ValueError("checkpoint_interval must be non-negative")
        if self.memory_profile_iters < 0 or self.memory_profile_warmup < 0:
            raise ValueError("Memory profiling iteration counts must be non-negative")


def _task_output_dir(task: str) -> Path:
    if task in ("", ".", "..") or Path(task).name != task:
        raise ValueError("task.name must be a single directory name")
    return TRAIN_OUTPUT_DIR / task


def _make_logger(cfg: TrainConfig, *, run_id: str | None = None) -> RunLogger:
    if not cfg.logger.enabled or cfg.logger.mode == "disabled":
        return RunLogger(cfg.logger, cfg)

    task = cfg.task.name
    algo = cfg.algo.name
    run_id = token_hex(4) if run_id is None else run_id
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%SZ")
    suffix = cfg.logger.name if cfg.logger.name is not None else f"{task}-{algo}-{timestamp}"
    logger_cfg = replace(
        cfg.logger,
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
        task=task,
        robot=robots[0] if len(robots) == 1 else robots,
        algo=cfg.algo.algo_id,
        task_config=cfg.task,
        algo_config=cfg.algo,
        logger=logger_cfg,
        world_size=world_size(),
        total_num_envs=cfg.task.num_envs * world_size(),
    )
    return RunLogger(
        logger_cfg, run_config, run_id=run_id, directory=_task_output_dir(task),
        name_suffix=suffix,
    )


def _save_checkpoint(
    directory: Path,
    policy: Learner,
    cfg: TrainConfig,
    iteration: int,
    frames: int,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"checkpoint_{iteration:06d}.pt"
    temporary = destination.with_suffix(".tmp")
    try:
        torch.save(
            {
                **policy.training_state_dict(),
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


class EpisodeStats:
    """Carry episode returns across rollouts and report causes for completed episodes."""

    def __init__(self, reward_groups: dict[str, RewardGroup]) -> None:
        self.reward_groups = reward_groups
        self.returns: torch.Tensor | None = None
        self.completed_episodes = 0

    def update(self, batch: TensorDict) -> dict[str, float | int]:
        groups, done = batch["next", "reward"], batch["next", "done"]
        names = tuple(groups.keys())
        group_totals = [groups[name].sum(dim=-1, keepdim=True) for name in names]
        reward = (
            torch.cat(group_totals, dim=-1)
            if group_totals
            else done.new_zeros((*batch.batch_size, 0), dtype=torch.float32)
        )
        if self.returns is None:
            self.returns = reward.new_zeros((batch.batch_size[0], len(names)))
        completed_returns = torch.zeros_like(reward)
        for step in range(batch.batch_size[1]):
            self.returns.add_(reward[:, step])
            completed_returns[:, step] = self.returns
            self.returns.masked_fill_(done[:, step], 0)

        completed = int(reduce_sum(done.sum()))
        self.completed_episodes += completed
        metrics = {
            "train/episodes": self.completed_episodes,
            "train/reward_mean": float(reduce_sum(reward.sum()) / (batch.numel() * world_size())),
        }
        if completed:
            # The batch carries the step count from before the action.
            lengths = batch["mdp_state", "episode_step"][done] + 1
            returns = completed_returns[done.squeeze(-1)]
            metrics.update(
                {
                    "train/episode_len": float(reduce_sum(lengths.float().sum()) / completed),
                    "train/return": float(reduce_sum(returns.sum()) / completed),
                    "train/termination_rate": float(
                        reduce_sum(batch["next", "terminated"][done].float().sum()) / completed
                    ),
                }
            )
            for name, mean in zip(names, (reduce_sum(returns.sum(dim=0)) / completed).tolist(), strict=True):
                metrics[f"train/return/{name}"] = mean
            for kind in ("termination", "truncation"):
                terms = batch.get(("next", f"{kind}_terms"))
                if terms is not None:
                    for name, flags in terms.items():
                        count = int(reduce_sum((flags & done).sum()))
                        metrics[f"train/{kind}/{name}"] = count / completed
        for name in names:
            means = (reduce_sum(groups[name].sum(dim=(0, 1))) / (batch.numel() * world_size())).tolist()
            for term, mean in zip(self.reward_groups[name].keys, means, strict=True):
                metrics[f"train/reward_terms/{name}/{term}"] = mean
        return metrics


@main(TrainConfig)
def train(cfg: TrainConfig) -> None:
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and cfg.algo.algo_id not in ("ppo", "ppo_symaug", "genpo"):
        raise ValueError("Distributed training supports ppo, ppo_symaug, and genpo")
    with training_process():
        _train(cfg)


def _status_rows(
    cfg: TrainConfig,
    env: StatefulEnvironment,
    metrics: dict,
    *,
    iteration: int,
    frames: int,
    eta: str,
    wandb_path: str | None = None,
    gpu: str | None = None,
) -> list[str]:
    if "train/return" in metrics:
        score = f"return {metrics['train/return']:.2f}"
    else:
        score = f"reward {metrics['train/reward_mean']:.3f}"
    ranked = []
    for group, reward_group in env.mdp.rewards.items():
        for name, term in reward_group.terms:
            weight = getattr(term, "weight", None)
            key = f"train/reward_terms/{group}/{name}"
            if weight is None or key not in metrics:
                continue
            ranked.append((abs(float(weight)), name, metrics[key]))
    ranked.sort(reverse=True)
    terms = "   ".join(f"{name} {value:.2f}" for _, name, value in ranked[:3])
    rows = [
        f"{cfg.task.name}   iter {iteration + 1}/{cfg.iterations}   ETA {eta}",
        (
            f"rollout {format_rate(metrics['performance/rollout_fps'])}"
            f"   update {metrics['performance/training_time'] * 1000:.0f} ms"
            f"   frames {format_count(frames)}"
        ),
        f"{score}   {terms}".rstrip(),
    ]
    if gpu:
        rows.append(gpu)
    if wandb_path:
        rows.append(f"wandb  {wandb_path}")
    return rows


def _train(cfg: TrainConfig) -> None:
    if cfg.status:
        quiet_simulator_logs()
    title = f"{cfg.task.name}-{cfg.algo.name}-ETA:"
    setproctitle(f"{title}--:--:--")
    run_id = token_hex(4)
    prepare_task = getattr(cfg.algo, "prepare_task", None)
    if prepare_task is not None:
        # Retain the prepared task in logger/checkpoint config as well as the env.
        cfg = replace(cfg, task=prepare_task(cfg.task))
    checkpoint_dir = (
        _task_output_dir(cfg.task.name) / "checkpoints" / run_id
        if cfg.checkpoint_interval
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
        cfg.iterations, cfg.memory_profile_warmup + cfg.memory_profile_iters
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
    if primary:
        print(env.describe(), flush=True)
    if world_size() > 1 and local_leader:
        dist.barrier()
    if profiler is not None:
        memory_metrics.update(profiler.end_phase("env_build"))
    policy = cfg.algo.build(env)
    if world_size() > 1:
        broadcast_module(policy)
    torch.manual_seed(worker_seed)
    if cfg.compile_policy:
        policy.act = torch.compile(policy.act, fullgraph=True)
    carry = env.reset()
    episode_stats = EpisodeStats(env.mdp.rewards)
    logger = _make_logger(cfg, run_id=run_id) if primary else None
    if logger is not None and logger.name is not None:
        title = f"{logger.name}-ETA:"
        setproctitle(f"{title}--:--:--")
    board = StatusBoard() if cfg.status and primary else None
    try:
        if world_size() > 1:
            dist.barrier()
            if primary:
                message = f"All {world_size()} workers ready. Starting rollout collection."
                if board is None:
                    print(message, flush=True)
                else:
                    board.event(message)
        frames = 0

        # Optional warmup phase
        warmup = getattr(policy, "warmup", None)
        if warmup is not None:
            batch, carry = warmup(env, carry)
            frames += batch.numel() * world_size()
            episode_stats.update(batch)

        loop_start = perf_counter()
        for iteration in range(cfg.iterations):
            sample_memory = profiler is not None and (
                iteration == 0
                or cfg.memory_profile_warmup <= iteration
                < cfg.memory_profile_warmup + cfg.memory_profile_iters
            )
            if sample_memory:
                profiler.begin_phase()
            iteration_start = perf_counter()
            batch, carry = policy.collect(env, cfg.algo.update_every, carry)
            if env.device.type == "cuda":
                torch.cuda.synchronize(env.device)
            rollout_time = perf_counter() - iteration_start
            if sample_memory:
                memory_metrics.update(profiler.end_phase("rollout"))
                memory_metrics.update(profiler.rollout(batch, carry))
            metrics = episode_stats.update(batch)
            if sample_memory:
                profiler.begin_phase()
            training_start = perf_counter()
            update_metrics = policy.train_op(batch)
            if cfg.nan_guard:
                check_metrics_finite(update_metrics, f"learner update metrics (iteration {iteration})")
                check_module_finite(policy, f"learner state after update (iteration {iteration})")
            metrics.update(update_metrics)
            training_end = perf_counter()
            if sample_memory:
                memory_metrics.update(profiler.end_phase("update"))
                memory_metrics.update(profiler.environment(env))
                memory_metrics.update(profiler.learner(policy))
                memory_metrics["memory/warmup"] = int(iteration < cfg.memory_profile_warmup)
                metrics.update(memory_metrics)
                memory_samples.append(memory_metrics.copy())
                memory_metrics.clear()
            rollout_time, training_time, iteration_time = max_times(
                (rollout_time, training_end - training_start, training_end - iteration_start), env.device
            )
            rollout_frames = batch.numel() * world_size()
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
            frames += rollout_frames
            if logger is not None:
                logger.log(metrics, step=iteration)
            completed = iteration + 1
            remaining = round(
                (perf_counter() - loop_start) / completed * (cfg.iterations - completed)
            )
            hours, remainder = divmod(remaining, 3600)
            minutes, seconds = divmod(remainder, 60)
            eta = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
            setproctitle(f"{title}{eta}")
            if primary and board is not None:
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
                board.update(_status_rows(
                    cfg, env, metrics, iteration=iteration, frames=frames, eta=eta,
                    wandb_path=None if logger is None else logger.path,
                    gpu=gpu,
                ))
            elif primary:
                summary = " ".join(f"{key}={value:.4f}" for key, value in metrics.items())
                print(f"iter={iteration} env_frames={frames} {summary}", flush=True)
            if memory_samples and completed == memory_profile_end:
                chart_path = (
                    _task_output_dir(cfg.task.name)
                    / "profiles" / run_id / "gpu_memory.svg"
                )
                write_memory_chart(chart_path, memory_samples)
                message = f"Saved GPU memory chart to {chart_path}"
                if board is None:
                    print(message, flush=True)
                else:
                    board.event(message)
            if logger is not None and checkpoint_dir is not None and (completed % cfg.checkpoint_interval == 0 or completed == cfg.iterations):
                path = _save_checkpoint(checkpoint_dir, policy, cfg, completed, frames)
                logger.save_checkpoint(path)
                message = f"Saved checkpoint {path}"
                if board is None:
                    print(message, flush=True)
                else:
                    board.event(message)
    finally:
        if board is not None:
            board.close()
        if logger is not None:
            logger.finish()


def main(argv: list[str] | None = None) -> None:
    load_projects()
    train(argv)
