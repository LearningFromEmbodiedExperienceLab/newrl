"""Run a single world in the custom viewer with rewind and branching."""

from dataclasses import dataclass, field
from time import monotonic, perf_counter, sleep

import torch

from newrl.algos.rollout import learner_reset
from newrl.commands.playback import PlaybackConfig, build_playback
from newrl.projects import load_projects
from newrl.utils.status import StatusBoard, playback_rows, quiet_simulator_logs, viewer_url
from newrl.visualizations.timeline import Timeline
from newrl.utils.config import main as config_main
from newrl.visualizations.configs import BrowserViewerConfig
from newrl.visualizations.task import TaskVisualizationPlayback


@dataclass
class TimelinePlayConfig(PlaybackConfig):
    viewer: BrowserViewerConfig = field(default_factory=BrowserViewerConfig)
    discard_unused_obs: bool = True
    history_frames: int = 3000
    history_mib: int = 256

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.viewer, BrowserViewerConfig):
            raise ValueError("Timeline playback requires viewer=browser")
        if self.history_frames < 2 or self.history_mib < 1:
            raise ValueError("Use at least two history frames and a positive memory budget")


@config_main(TimelinePlayConfig, defaults={"task.num_envs": 1})
def play_timeline(cfg: TimelinePlayConfig) -> None:
    board = StatusBoard() if cfg.status else None
    env, policy = build_playback(
        cfg, default_worlds=1, num_envs=1,
        task_visualizations=cfg.viewer.task_visualizations,
    )
    timeline = Timeline(cfg.history_frames, cfg.history_mib * 1024**2, env.control_dt)
    actions = torch.zeros((1, env.action_dim), device=env.device)
    viewer = cfg.viewer.build(env, timeline=timeline)
    viewer.speed = cfg.speed
    viewer.deterministic = cfg.deterministic if policy is not None else None

    choices = env.mdp.playback_settings()
    viewer.publish_settings(choices)
    settings = {key: choice.value for key, choice in choices.items()}

    def publish(tick, carry, *, jump=False, episode_split=False):
        checkpoint = None
        if carry is not None:
            sim_state, mdp_state = env.snapshot()
            checkpoint = (sim_state.cpu(), mdp_state.cpu(), carry.cpu())
        viewer.begin_frame(tick * env.control_dt, jump=jump)
        if task_playback is not None:
            task_playback.update(jump=jump)
        viewer.log_state(env.state)
        viewer.end_frame(pace=False)
        timeline.append(
            viewer.frame_id, tick, viewer.keyframe(), checkpoint, episode_split=episode_split, settings=settings
        )

    try:
        task_playback = TaskVisualizationPlayback(env, viewer, policy) if cfg.viewer.task_visualizations else None
        viewer.set_model(env.model)
        viewer.set_world_offsets((0.0, 0.0, 0.0))
        carry = learner_reset(policy, env.reset())
        tick = 0
        resets = 0
        last = None
        shown = 0.0
        url = viewer_url(viewer)

        compiling = board is not None

        def show(force: bool = False) -> None:
            nonlocal shown
            if board is None:
                return
            now = perf_counter()
            if not force and now - shown < 0.5:
                return
            board.update(playback_rows(
                name=env.config.name, worlds=1, step=tick,
                time_s=tick * env.control_dt, paused=viewer.is_paused(),
                resets=resets, last=last, url=url,
                activity="compiling" if compiling else None,
            ))
            shown = now

        if compiling:
            board.event(
                "Compiling the first simulation step. Kernel logs below are cached for later runs."
            )
        publish(tick, carry)
        show(force=True)
        while viewer.is_running():
            if (branch := timeline.take_branch()) is not None:
                assert branch.checkpoint is not None
                sim_state, mdp_state, carry = (state.to(env.device) for state in branch.checkpoint)
                if branch.settings and branch.settings != settings:
                    settings = branch.settings
                    env.configure_playback(settings)
                    viewer.publish_settings(env.mdp.playback_settings())
                env.restore(sim_state, mdp_state)
                tick = branch.tick
                publish(tick, carry, jump=True)
                viewer.set_paused(False)
            if (requested_settings := viewer.take_settings()) is not None:
                settings = requested_settings
                env.configure_playback(settings)
                carry = learner_reset(policy, env.reset())
                viewer.publish_settings(env.mdp.playback_settings())
                if task_playback is not None:
                    task_playback.inputs = None
                last = "task settings"
                resets += 1
                publish(tick, carry, jump=True, episode_split=True)
                show(force=True)
                continue
            requested = viewer.take_reset_ids(env.device)
            if not viewer.should_step():
                if requested is not None:
                    last = "viewer"
                    resets += requested.numel()
                    carry = learner_reset(policy, env.reset(requested))
                    publish(tick, carry, jump=True, episode_split=True)
                    show(force=True)
                viewer.camera_previews.sample()
                show()
                sleep(0.02)
                continue
            deadline = monotonic() + env.control_dt / viewer.speed
            decision = carry.clone()
            if policy is None:
                decision["action"] = actions
            else:
                decision = policy.act(decision, deterministic=viewer.deterministic)
            if task_playback is not None:
                task_playback.set_inputs(decision)
            transition = env.step_(decision)["next"]
            tick += 1
            if compiling:
                compiling = False
                quiet_simulator_logs()
            finished = transition["done"].squeeze(-1).nonzero(as_tuple=True)[0]
            if requested is not None:
                finished = torch.unique(torch.cat((finished, requested))) if finished.numel() else requested
            if finished.numel():
                reasons = [
                    name
                    for group in ("termination_terms", "truncation_terms")
                    for name, flag in transition[group].items()
                    if bool(flag[finished].any())
                ]
                last = ", ".join(reasons) or "reset"
                if requested is not None:
                    last = f"{last}, viewer" if reasons else "viewer"
                resets += finished.numel()
                publish(tick, None)
                carry = learner_reset(policy, env.reset(finished))
                publish(tick, carry, jump=True, episode_split=True)
                show(force=True)
            else:
                carry = transition.select(*carry.keys())
                publish(tick, carry)
                show()
            if (remaining := deadline - monotonic()) > 0:
                sleep(remaining)
    except KeyboardInterrupt:
        pass
    finally:
        if board is not None:
            board.close()
        viewer.close()


def main(argv: list[str] | None = None) -> None:
    load_projects()
    import newrl.experiments  # Register built-in experiment presets.
    play_timeline(argv)
