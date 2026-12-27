"""Play a trained policy or roll out zero actions with optional visualization."""

import json
from pathlib import Path
from time import perf_counter, sleep

import warp as wp
from dataclasses import dataclass, field

import torch

from newrl.algos.rollout import EpisodeStats, learner_reset
from newrl.commands.playback import PlaybackConfig, build_playback, use_ema_actor
from newrl.projects import load_projects
from newrl.utils.config import main as config_main
from newrl.utils.status import StatusBoard, playback_rows, quiet_simulator_logs, viewer_url
from newrl.visualizations.configs import BrowserViewerConfig, GLViewerConfig, Mp4ViewerConfig, UsdViewerConfig, ViserViewerConfig, viewer_world_offsets
from newrl.visualizations.task import TaskVisualizationPlayback


@dataclass
class PlayConfig(PlaybackConfig):
    steps: int | None = None
    viewer: GLViewerConfig | ViserViewerConfig | BrowserViewerConfig | UsdViewerConfig | Mp4ViewerConfig | None = field(default_factory=BrowserViewerConfig)
    num_envs: int | None = None
    trajectory_log: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.steps is not None and self.steps < 1:
            raise ValueError("steps must be positive")
        if self.num_envs is not None and self.num_envs < 1:
            raise ValueError("num_envs must be positive")


def _end_reason(transition, finished) -> str:
    reasons = [
        name
        for group in ("termination_terms", "truncation_terms")
        for name, flag in transition[group].items()
        if bool(flag[finished].any())
    ]
    return ", ".join(reasons) or "reset"


@config_main(PlayConfig, defaults={"task.num_envs": 4})
def play(cfg: PlayConfig) -> None:
    run_playback(cfg)


def run_playback(cfg: PlayConfig, monitor=None) -> None:
    viewer = None
    log = None
    board = StatusBoard() if cfg.status else None
    try:
        env, policy = build_playback(
            cfg, snapshot=monitor.initial() if monitor else None, default_worlds=4, num_envs=cfg.num_envs,
            task_visualizations=isinstance(cfg.viewer, BrowserViewerConfig) and cfg.viewer.task_visualizations,
        )
        print(env.describe(), flush=True)
        actions = torch.zeros((env.num_envs, env.action_dim), device=env.device)
        if cfg.viewer is not None:
            viewer = cfg.viewer.build(env)
        if isinstance(cfg.viewer, BrowserViewerConfig):
            viewer.speed = cfg.speed
            viewer.deterministic = cfg.deterministic if policy is not None else None
            viewer.monitor = monitor
            viewer.publish_settings(env.mdp.playback_settings())
        # Browser playback has its own adjustable clock. File exports use viewer.fps.
        slow_live = cfg.speed < 1 and (cfg.viewer is None or isinstance(cfg.viewer, (GLViewerConfig, ViserViewerConfig)))
        viser_playback = None
        task_playback = None
        if viewer is not None:
            viewer.set_model(env.model)
            viewer.set_world_offsets(viewer_world_offsets(env.config.terrain, env.num_envs))
            if isinstance(cfg.viewer, ViserViewerConfig):
                from newrl.visualizations.viser import ViserPlayback

                viser_playback = ViserPlayback(viewer, env.scene)
            elif isinstance(cfg.viewer, BrowserViewerConfig) and cfg.viewer.task_visualizations:
                task_playback = TaskVisualizationPlayback(env, viewer, policy)

        if cfg.trajectory_log:
            path = Path(cfg.trajectory_log)
            path.parent.mkdir(parents=True, exist_ok=True)
            log = path.open("x", buffering=1)
        carry = learner_reset(policy, env.reset())
        episode_stats = EpisodeStats()
        metrics: dict[str, float | int] = {"train/episodes": 0}
        steps = resets = policy_start = 0
        # Falls are counted per world-step, so the rate does not depend on the episode length.
        falls = torch.zeros((), device=env.device)
        marker_step = None
        last = None
        shown = 0.0
        url = viewer_url(viewer)
        take_reset = getattr(viewer, "take_reset_ids", None)

        compiling = board is not None

        def fall_rate() -> float:
            return 1000.0 * float(falls) / max((steps - policy_start) * env.num_envs, 1)

        def show(force: bool = False) -> None:
            nonlocal shown
            if board is None:
                return
            now = perf_counter()
            if not force and now - shown < 0.5:
                return
            if episode_stats.frames:
                metrics.update(episode_stats.finish(env.mdp.rewards))
            metrics["train/falls_per_1000_steps"] = fall_rate()
            paused = viewer.is_paused() if viewer is not None and hasattr(viewer, "is_paused") else None
            board.update(playback_rows(
                name=env.config.name, worlds=env.num_envs, step=steps,
                time_s=steps * env.control_dt, paused=paused, resets=resets,
                last=last, url=url,
                activity="compiling" if compiling else None,
                episode_metrics=metrics,
            ))
            shown = now

        def publish(*, jump: bool = False) -> None:
            nonlocal marker_step
            if viewer is None:
                return
            viewer.begin_frame(steps * env.control_dt, jump=jump)
            if task_playback is not None and (marker_step != steps or jump):
                task_playback.update(jump=jump)
                marker_step = steps
            viewer.log_state(env.state)
            if viser_playback is not None:
                viser_playback.update(env.state)
            viewer.end_frame()

        # The browser waits on this manifest. Publish the reset pose before the
        # first control step, which compiles kernels before it can return.
        if compiling:
            board.event(
                "Compiling the first simulation step. Kernel logs below are cached for later runs."
            )
        publish()
        show(force=True)
        while (cfg.steps is None or steps < cfg.steps) and (
            viewer is None or viewer.is_running()
        ):
            settings = viewer.take_settings() if isinstance(cfg.viewer, BrowserViewerConfig) else None
            refreshed = monitor is not None and monitor.refresh(policy)
            if refreshed and cfg.ema:
                use_ema_actor(policy)
            if settings is not None or refreshed:
                if settings is not None:
                    env.configure_playback(settings)
                    viewer.publish_settings(env.mdp.playback_settings())
                carry = learner_reset(policy, env.reset())
                episode_stats = EpisodeStats()
                metrics = {"train/episodes": 0}
                falls.zero_()
                policy_start = steps
                resets += env.num_envs
                last = f"iteration {monitor.loaded}" if refreshed else "task settings"
                if task_playback is not None:
                    task_playback.inputs = None
                publish(jump=True)
                show(force=True)
            if slow_live:
                deadline = perf_counter() + env.control_dt / cfg.speed
            requested = take_reset(env.device) if take_reset is not None else None
            if viewer is None or viewer.should_step():
                decision = carry.clone()
                if policy is not None:
                    mode = viewer.deterministic if isinstance(cfg.viewer, BrowserViewerConfig) else cfg.deterministic
                    decision = policy.act(decision, deterministic=mode)
                else:
                    decision["action"] = actions
                if task_playback is not None:
                    task_playback.set_inputs(decision)
                step = env.step_(decision)
                episode_stats.record(step)
                transition = step["next"]
                falls += transition["terminated"].sum()
                carry = transition.select(*carry.keys())
                steps += 1
                if compiling:
                    compiling = False
                    quiet_simulator_logs()
                if log is not None:
                    sample = {
                        "step": steps,
                        "time_s": steps * env.control_dt,
                        "action": decision["action"].tolist(),
                        "done": transition["done"].tolist(),
                        "joint_q": wp.to_torch(env.state.joint_q).reshape(env.num_envs, -1).tolist(),
                        "joint_qd": wp.to_torch(env.state.joint_qd).reshape(env.num_envs, -1).tolist(),
                    }
                    overflow = env._solver.checkpoint_views().get("constraint_overflow")
                    if overflow is not None:
                        sample["constraint_overflow"] = overflow.tolist()
                    print(json.dumps(sample), file=log)
                finished = transition["done"].squeeze(-1).nonzero(as_tuple=True)[0]
            else:
                finished = None
            ids = [
                group for group in (finished, requested)
                if group is not None and group.numel()
            ]
            if len(ids) == 1:
                ids = ids[0]
            elif ids:
                ids = torch.unique(torch.cat(ids))
            else:
                ids = None
            if ids is not None:
                if finished is not None and finished.numel() and transition is not None:
                    last = _end_reason(transition, finished)
                elif requested is not None:
                    last = "viewer"
                reset = learner_reset(policy, env.reset(ids))
                carry[ids] = reset.select(*carry.keys())[ids]
                episode_stats.reset(ids)
                resets += ids.numel()
                show(force=True)
            publish(jump=requested is not None)
            show()
            if slow_live and finished is not None and (remaining := deadline - perf_counter()) > 0:
                sleep(remaining)
        show(force=True)
        summary = f"worlds={env.num_envs} control_steps={steps} world_resets={resets}"
        if board is None:
            if episode_stats.frames:
                metrics.update(episode_stats.finish(env.mdp.rewards))
            metrics["train/falls_per_1000_steps"] = fall_rate()
            summary += " " + " ".join(
                f"{name.removeprefix('train/')}={value:.4f}"
                for name, value in metrics.items()
            )
            print(summary)
        else:
            board.event(summary)
    except KeyboardInterrupt:
        pass
    finally:
        if board is not None:
            board.close()
        if log is not None:
            log.close()
        if viewer is not None:
            viewer.close()


def main(argv: list[str] | None = None) -> None:
    load_projects()
    import newrl.experiments  # Register built-in experiment presets.
    play(argv)
