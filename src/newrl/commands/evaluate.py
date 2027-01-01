"""Score checkpoints over one episode per world and record chosen episodes.

Every world runs its first episode. Body poses are kept while it runs, so the
videos show the episodes that were scored rather than a second rollout.
"""

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import torch
import warp as wp

from newrl.algos.rollout import learner_reset
from newrl.commands.playback import PlaybackConfig, build_playback, use_ema_actor
from newrl.projects import load_projects
from newrl.utils.checkpoints import TRAIN_OUTPUT_DIR, resolve_checkpoint
from newrl.utils.config import ConfigError, load, main as config_main
from newrl.utils.logging import TrackioConfig, run_name
from newrl.visualizations.configs import Mp4ViewerConfig

_KINDS = ("first", "success", "fail", "best", "worst", "world")


@dataclass
class EvalConfig(PlaybackConfig):
    num_envs: int = 512
    seed: int = 101
    # Saved iterations of checkpoint=run:<id> to score, such as "2500,10000".
    iterations: str | int | None = None
    # Reward group used by the task's episode success rule.
    success_group: str = "task"
    # MDP state fields drawn at reset, such as commands, to report results by.
    # Comma separated; several fields form a grid. A vector field uses its first value.
    by: str | None = None
    bins: int = 8
    # MDP state fields to average at the end of the episodes, comma separated.
    fields: str | None = None
    # Episodes to record: comma-separated kind:count with kinds first, success,
    # fail, best and worst, or world:<index>. For example "fail:2,success:2".
    video: str | None = None
    viewer: Mp4ViewerConfig = field(default_factory=Mp4ViewerConfig)
    # Results and videos go here, one directory per checkpoint.
    output: str | None = None
    # Add the scores and videos to the checkpoint's Trackio run.
    log: bool = False
    max_steps: int = 10000

    def __post_init__(self) -> None:
        super().__post_init__()
        if min(self.num_envs, self.bins, self.max_steps) < 1:
            raise ValueError("num_envs, bins and max_steps must be positive")
        video_requests(self.video)


def video_requests(spec: str | None) -> list[tuple[str, int]]:
    requests = []
    for item in filter(None, (spec or "").split(",")):
        kind, _, number = item.strip().partition(":")
        if kind not in _KINDS or not re.fullmatch(r"[0-9]+", number or "1"):
            raise ValueError(f"video items are kind:count with kind in {', '.join(_KINDS)}, got {item!r}")
        requests.append((kind, int(number or 1)))
    return requests


def select_worlds(
    requests: list[tuple[str, int]], success: torch.Tensor | None, returns: torch.Tensor,
    order: torch.Tensor | None = None,
) -> list[tuple[str, int]]:
    """Choose (kind, world) clips. ``order`` spreads successes and failures over its values."""
    chosen = []
    for kind, number in requests:
        if kind == "world":
            if number >= returns.numel():
                raise ValueError(f"world:{number} is out of range")
            worlds = [number]
        elif kind == "first":
            worlds = list(range(min(number, returns.numel())))
        elif kind in ("best", "worst"):
            worlds = returns.argsort(descending=kind == "best", stable=True)[:number].tolist()
        else:
            if success is None:
                raise ValueError(f"video={kind} needs a success reward group")
            ids = (success if kind == "success" else ~success).nonzero(as_tuple=True)[0]
            if order is not None:
                ids = ids[order[ids].argsort(stable=True)]
            count = min(number, ids.numel())
            # The middle of each of ``count`` equal shares of the candidates.
            worlds = [int(ids[(2 * i + 1) * ids.numel() // (2 * count)]) for i in range(count)]
        chosen.extend((kind, world) for world in worlds)
    return chosen


def _binned(values: torch.Tensor, bins: int, success, returns, fields: dict | None = None) -> list[dict]:
    """Report each occupied cell of a grid over the columns of ``values`` [worlds, commands]."""
    low, high = values.amin(0), values.amax(0)
    width = (high - low) / bins
    index = torch.where(width > 0, (values - low) / width, 0).long().clamp(0, bins - 1)
    rows = []
    for cell in index.unique(dim=0):
        selected = (index == cell).all(-1)
        row = {"low": (low + cell * width).tolist(),
               "high": torch.where(width > 0, low + (cell + 1) * width, high).tolist(),
               "worlds": int(selected.sum()), "return": float(returns[selected].mean())}
        if success is not None:
            row["success_rate"] = float(success[selected].float().mean())
        if fields:
            row["fields"] = {name: value[selected].mean(0).tolist() for name, value in fields.items()}
        rows.append(row)
    return rows


@torch.no_grad()
def rollout(env, policy, cfg: EvalConfig):
    """Run the first episode of every world. Return the report and what rendering needs."""
    names = [name for name in (cfg.fields or "").split(",") if name]
    by = [name for name in (cfg.by or "").split(",") if name]
    for name in (*names, *by):
        if name not in env.mdp.replay_fields:
            raise ValueError(f"Unknown MDP state field {name!r}. Available: {', '.join(env.mdp.replay_fields)}")
    torch.manual_seed(cfg.seed)
    carry = learner_reset(policy, env.reset())
    n, device = env.num_envs, env.device
    alive = torch.ones(n, dtype=torch.bool, device=device)
    success = torch.zeros_like(alive) if cfg.success_group in env.mdp.rewards else None
    length = torch.zeros(n, dtype=torch.long, device=device)
    command = torch.stack([env.mdp_state[name][:, 0].float() for name in by], 1) if by else None
    sums, endings, final = {}, {}, {}
    poses, goals = [], []

    def keep() -> None:
        if cfg.video:
            poses.append(wp.to_torch(env.state.body_q).cpu().clone())
            points = env.mdp.goal_points(env.mdp_state)
            goals.append(None if points is None else points.cpu().clone())

    keep()
    steps = 0
    while bool(alive.any()):
        if steps == cfg.max_steps:
            raise ValueError(f"{int(alive.sum())} episodes did not end within max_steps={cfg.max_steps}")
        step = env.step_(policy.act(carry.clone(), deterministic=cfg.deterministic))
        transition = step["next"]
        steps += 1
        keep()
        done = transition["done"][:, 0]
        for group, value in transition["reward"].items():
            sums.setdefault(group, torch.zeros_like(value))
            sums[group] += value * alive[:, None]
        length += alive
        ended = done & alive
        if success is not None:
            total = sums[cfg.success_group].sum(-1)
            passed = env.mdp.episode_success(cfg.success_group, total, env.mdp_state)
            success |= ended & passed
        for kind in ("termination_terms", "truncation_terms"):
            for name, flag in transition.get(kind, {}).items():
                endings.setdefault(name, torch.zeros(n, dtype=torch.bool, device=device))
                endings[name] |= flag.reshape(n) & ended
        for name in names:
            value = env.mdp_state[name].float()
            final.setdefault(name, torch.zeros_like(value))
            final[name] = torch.where(ended[:, None], value, final[name])
        alive &= ~done
        carry = transition.select(*carry.keys())
        if done.any():
            ids = done.nonzero(as_tuple=True)[0]
            carry[ids] = learner_reset(policy, env.reset(ids)).select(*carry.keys())[ids]

    returns = sum(value.sum(-1) for value in sums.values()).cpu()
    success = success.cpu() if success is not None else None
    report = {
        "worlds": n, "seed": cfg.seed,
        "success_rate": None if success is None else float(success.float().mean()),
        "return": float(returns.mean()),
        "length": float(length.float().mean()),
        "endings": {name: float(flag.float().mean()) for name, flag in endings.items()},
        "rewards": {
            f"{group}/{term}": float(sums[group][:, i].mean())
            for group, value in sums.items()
            for i, term in enumerate(env.mdp.rewards[group].keys)
        },
        "fields": {name: value.mean(0).tolist() for name, value in final.items()},
    }
    command = None if command is None else command.cpu()
    if command is not None:
        ends = {name: value.cpu() for name, value in final.items()}
        report["by"] = {"fields": by, "bins": _binned(command, cfg.bins, success, returns, ends)}
    episodes = dict(poses=poses, goals=goals, length=length.cpu(), returns=returns,
                    success=success, command=command)
    return report, episodes


def record(env, cfg: EvalConfig, episodes: dict, renderer, directory: Path) -> list[dict]:
    """Render the selected worlds, each up to the end of its first episode."""
    success, returns, command = episodes["success"], episodes["returns"], episodes["command"]
    by = [name for name in (cfg.by or "").split(",") if name]
    order = None if command is None else command[:, 0]
    chosen = select_worlds(video_requests(cfg.video), success, returns, order)
    state = env.model.state()
    videos, seen = [], {}
    for kind, world in chosen:
        seen[kind] = seen.get(kind, 0) + 1
        path = directory / f"{kind}{seen[kind]}-world{world}.mp4"
        renderer.set_visible_worlds([world], reflow=False)
        renderer.start(path, world=world)
        for index in range(int(episodes["length"][world]) + 1):
            wp.to_torch(state.body_q).copy_(episodes["poses"][index])
            goal = episodes["goals"][index]
            renderer.set_goal(None if goal is None else goal[world])
            renderer.begin_frame(index * env.control_dt)
            renderer.log_state(state)
            renderer.end_frame()
        renderer.stop()
        entry = {"kind": kind, "world": world, "path": str(path), "return": float(returns[world])}
        if success is not None:
            entry["success"] = bool(success[world])
        if command is not None:
            entry.update(zip(by, command[world].tolist(), strict=True))
        videos.append(entry)
    return videos


def _checkpoints(cfg: EvalConfig) -> list[Path]:
    if cfg.iterations is None:
        return [resolve_checkpoint(cfg.checkpoint)]
    if not re.fullmatch(r"run:[\w-]+", cfg.checkpoint):
        raise ConfigError("iterations= needs checkpoint=run:<id> without an iteration")
    return [resolve_checkpoint(f"{cfg.checkpoint}:{int(step)}") for step in str(cfg.iterations).split(",")]


def _trackio_run(checkpoint: dict, path: Path):
    """Reopen the training run that saved ``path``."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import trackio

    logger = load(checkpoint["config"]["logger"])
    if not isinstance(logger, TrackioConfig) or not logger.enabled:
        raise ValueError(f"{path} was not logged to Trackio")
    run_id = path.parent.name.rpartition("-")[2]
    return trackio.init(project=logger.project, name=run_name(logger, run_id), group=logger.group,
                        resume="must", auto_log_gpu=False, auto_log_cpu=False, capture_console=False)


def _log(run, report: dict) -> None:
    import trackio

    prefix = "eval_ema" if report["actor"] == "ema" else "eval"
    row = {"iteration": report["iteration"], "env_frames": report["env_frames"],
           f"{prefix}/return": report["return"], f"{prefix}/length": report["length"]}
    if report["success_rate"] is not None:
        row[f"{prefix}/success_rate"] = report["success_rate"]
    for video in report.get("videos", []):
        name = Path(video["path"]).stem.rpartition("-")[0]
        caption = f"iteration {report['iteration']}, " + ", ".join(
            f"{key}={value:.3g}" if isinstance(value, float) else f"{key}={value}"
            for key, value in video.items() if key not in ("path", "kind")
        )
        row[f"{prefix}_video/{name}"] = trackio.Video(video["path"], caption=caption)
    run.log(row)


@config_main(EvalConfig)
def evaluate(cfg: EvalConfig) -> None:
    if cfg.checkpoint is None:
        raise ConfigError("Evaluation needs checkpoint=<path> or checkpoint=run:<id>")
    paths = _checkpoints(cfg)
    env = policy = renderer = None
    try:
        for path in paths:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if env is None:
                cfg.task = cfg.task or load(checkpoint["config"]["task"])
                cfg.task.mdp.seed = cfg.seed
                cfg.checkpoint = str(path)
                env, policy = build_playback(cfg, default_worlds=cfg.num_envs, num_envs=cfg.num_envs)
                if cfg.video:
                    renderer = cfg.viewer.renderer(env)
                    renderer.set_model(env.model)
                    renderer.set_world_offsets((0.0, 0.0, 0.0))
            else:
                policy.load_state_dict(checkpoint["policy"])
                policy.eval()
                if cfg.ema:
                    use_ema_actor(policy)
                # Each checkpoint sees the same resets as if it were scored alone.
                env.mdp_state = None
            actor = "ema" if cfg.ema else "live"
            report, episodes = rollout(env, policy, cfg)
            report = {"checkpoint": str(path), "iteration": checkpoint["iteration"],
                      "env_frames": checkpoint["env_frames"], "actor": actor, **report}
            directory = (
                Path(cfg.output) if cfg.output else
                TRAIN_OUTPUT_DIR / env.config.name / "evaluations" / path.parent.name
            ) / f"{checkpoint['iteration']:06d}-{actor}"
            directory.mkdir(parents=True, exist_ok=True)
            if renderer is not None:
                report["videos"] = record(env, cfg, episodes, renderer, directory)
            (directory / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps({key: report[key] for key in (
                "iteration", "actor", "success_rate", "return", "length", "endings", "fields", "by"
            ) if key in report}), flush=True)
            print(f"Wrote {directory}", flush=True)
            if cfg.log:
                run = _trackio_run(checkpoint, path)
                _log(run, report)
                run.finish()
            from newrl.monitor.store import RunStore, utc_now
            store = RunStore(path.parent)
            if store.read_run() is not None:
                prefix = "eval_ema" if actor == "ema" else "eval"
                store.append_metrics({
                    "time": utc_now(),
                    "iteration": checkpoint["iteration"],
                    "env_frames": checkpoint["env_frames"],
                    f"{prefix}/return": report["return"],
                    f"{prefix}/length": report["length"],
                    **({f"{prefix}/success_rate": report["success_rate"]} if report["success_rate"] is not None else {}),
                })
    finally:
        if renderer is not None:
            renderer.close()


def main(argv: list[str] | None = None) -> None:
    load_projects()
    import newrl.experiments  # Register built-in experiment presets.
    evaluate(argv)
