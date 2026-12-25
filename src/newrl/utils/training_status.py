"""Terminal view of the trainer's three independent reporting intervals."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

from .status import format_count, format_rate


def _number(value: float) -> str:
    return f"{value:.4g}"


def _fit(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    return text[:max(0, width - 3)] + "..."[:width]


def _section(title: str, entries: list[tuple[str, str]], width: int, height: int) -> list[str]:
    """Fill a bounded grid, keeping values visible even for long metric names."""
    columns = max(1, width // 32)
    cell = (width + 3) // columns - 3
    visible = entries[:columns * height]
    if len(visible) < len(entries):
        title += f"  (+{len(entries) - len(visible)} more)"
    rows = [_fit(f"-- {title} ", width).ljust(width, "-")]
    cells = []
    for name, value in visible:
        size = max(0, cell - len(value) - 1)
        cells.append(f"{_fit(name, size):<{size}} {value}")
    for i in range(0, len(cells), columns):
        rows.append("   ".join(cells[i:i + columns]))
    return rows


_PRIORITY = (
    "actor/policy_loss", "actor/loss", "critic/value_loss", "critic/loss", "critic/td_loss",
    "actor/approx_kl", "critic/explained_var", "actor/entropy", "actor/alpha", "actor/lr",
    "actor/grad_norm", "critic/grad_norm", "critic/value_mean", "critic/prior_value_mean", "critic/support_clip",
)


@dataclass
class TrainingStatus:
    task: str
    algo: str
    worlds: int
    iterations: int
    interval: int
    episode: Mapping[str, float] = field(default_factory=dict)
    previous: Mapping[str, float] = field(default_factory=dict)
    profile: Mapping[str, float] = field(default_factory=dict)
    window_step: int = 0
    profile_step: int = 0

    def record_window(self, frames: int, values: Mapping[str, float]) -> None:
        self.previous, self.episode = self.episode, values
        self.window_step = frames // self.worlds

    def record_profile(self, frames: int, values: Mapping[str, float]) -> None:
        self.profile = values
        self.profile_step = frames // self.worlds

    def rows(
        self, metrics: Mapping[str, float], *, completed: int, eta: str,
        size: tuple[int, int] | None, gpu: str | None, trackio_path: str | None,
    ) -> list[str]:
        frames = int(metrics["env_frames"])
        step = frames // self.worlds
        speed = format_rate(metrics["performance/train_steps_per_s"])
        rollout = format_rate(metrics["performance/rollout_fps"])
        update = metrics["performance/training_time"] * 1000
        identity = f"{self.task} / {self.algo}"
        progress = f"iter {completed:,}/{self.iterations:,}   ETA {eta}"
        ep = self.episode
        score = []
        for label, key in (("return", "train/return"), ("length", "train/episode_len"),
                           ("reward/step", "train/reward_mean")):
            if key in ep:
                text = f"{label} {_number(ep[key])}"
                if key in self.previous and (size is None or size[0] >= 74):
                    text += f" ({ep[key] - self.previous[key]:+.3g})"
                score.append(text)
        if not ep:
            score.append(f"First episode window in {max(0, self.interval - step):,} steps")
        elif not ep.get("train/episodes_in_window"):
            score.append("No completed episodes")
        footer = [row for row in (gpu, f"trackio  {trackio_path}" if trackio_path else None) if row]
        rewards = [(k.removeprefix("train/reward_episode/"), v)
                   for k, v in ep.items() if k.startswith("train/reward_episode/")]
        counts = Counter(key.partition("/")[2] for key, _ in rewards)
        for i, (key, value) in enumerate(rewards):
            name = key.partition("/")[2]
            if name and counts[name] == 1:
                rewards[i] = (name, value)
        rewards.sort(key=lambda pair: -abs(pair[1]))
        if size is None:
            score.extend(f"{k} {_number(v)}" for k, v in rewards[:3])
            return [identity, progress, f"frames {frames}   total {speed}   rollout {rollout}   update {update:.1f} ms",
                    "   ".join(score), *footer]

        width, height = size
        fraction = completed / self.iterations
        percent = f"{fraction:.1%}"
        remaining = width - len(progress) - len(percent) - 6
        bar = ""
        if remaining >= 6:
            fill = round(remaining * fraction)
            bar = "[" + "#" * fill + "." * (remaining - fill) + "]  "
        rows = [
            f"{identity}   {self.worlds:,} worlds   step {step:,}   {format_count(frames)} frames",
            f"{bar}{percent}  {progress}",
            f"Total {speed}   rollout {rollout} ({metrics['performance/rollout_time'] * 1000:.1f} ms)"
            f"   update {update:.1f} ms   iter {metrics['performance/iter_time'] * 1000:.1f} ms",
        ]
        if width < 78:
            rows[0] = f"{identity}   step {step:,}   {format_count(frames)} frames"
            rows[2] = f"Total {speed}   rollout {rollout}   update {update:.1f} ms"
        if ep:
            rows.append(f"-- EPISODES   {self.interval:,} steps ending at {self.window_step:,}"
                        f"   {ep.get('train/episodes_in_window', 0):,} finished   {ep['train/episodes']:,} total")
        rows.append("   ".join(score))
        if "train/termination_rate" in ep:
            rows.append(f"terminated {ep['train/termination_rate']:.1%}   truncated {ep['train/truncation_rate']:.1%}")

        sections = []
        learner = {k: v for k, v in metrics.items()
                   if k != "env_frames" and not k.startswith(("performance/", "memory/", "timing/", "timing_share/"))}
        if learner:
            keys = dict.fromkeys([*_PRIORITY, *learner])
            sections.append(("LEARNER", [(k, _number(learner[k])) for k in keys if k in learner]))
        if self.profile:
            total = self.profile["timing/rollout_ms"]
            stages = [(k.removeprefix("timing/").removesuffix("_ms"), v)
                      for k, v in self.profile.items() if k.endswith("_ms") and k != "timing/rollout_ms"]
            focus = {"physics_graph", "solver_including_collision", "solver", "collision", "policy_act", "mdp", "reset"}
            stages.sort(key=lambda pair: (pair[0] not in focus, -pair[1]))
            sections.append((f"ROLLOUT   {total:.2f} ms/step   reported at step {self.profile_step:,}",
                             [(k, f"{v:.2f} ms {self.profile[f'timing_share/{k}']:4.1f}%") for k, v in stages]))
        if rewards:
            sections.append(("REWARD / EPISODE", [(k, _number(v)) for k, v in rewards]))
        endings = [(k.removeprefix("train/").replace("termination/", "term/").replace("truncation/", "trunc/"), v)
                   for k, v in ep.items() if k.startswith(("train/termination/", "train/truncation/"))]
        if endings:
            endings.sort(key=lambda pair: -pair[1])
            sections.append(("ENDING RATES", [(k, f"{v:.1%}") for k, v in endings]))
        diagnostics = [(k.removeprefix("train/metric_active/"), _number(v))
                       for k, v in ep.items() if k.startswith("train/metric_active/")]
        if diagnostics:
            sections.append(("METRICS / ACTIVE STEP", diagnostics))

        available = max(0, height - len(rows) - len(footer))
        sections = sections[:available // 2]
        limits = [1] * len(sections)
        spare = available - 2 * len(sections)
        columns = max(1, width // 32)
        for _ in range(spare):
            candidates = [i for i, (_, entries) in enumerate(sections) if limits[i] * columns < len(entries)]
            if not candidates:
                break
            limits[min(candidates, key=limits.__getitem__)] += 1
        for (title, entries), limit in zip(sections, limits):
            rows.extend(_section(title, entries, width, limit))
        return [_fit(row, width) for row in (rows + footer)[:height]]
