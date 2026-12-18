"""Structural learner contracts for training dispatch and playback."""

from dataclasses import dataclass, field
from typing import override, TYPE_CHECKING, ClassVar, Protocol, runtime_checkable, Self

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from newrl.algos.rollout import EpisodeStats
    from newrl.core.env import StatefulEnvironment


@runtime_checkable
class EncoderConfig(Protocol):
    """Build one spatial encoder per group. Its forward takes (grid, vector)."""

    features: int

    def build(
        self, shape: torch.Size, *, vector_dim: int, group: str,
        obs_keys: tuple[str, ...], env: "StatefulEnvironment | None",
    ) -> torch.nn.Module: ...


class Learner(Protocol):
    def act(self, tensordict: TensorDict, *, deterministic: bool = False) -> TensorDict: ...
    def state_dict(self) -> dict: ...
    def training_state_dict(self) -> dict: ...
    def load_state_dict(self, state_dict: dict) -> object: ...
    def eval(self) -> Self: ...


@runtime_checkable
class LearnerConfig(Protocol):
    algo_id: ClassVar[str]
    name: str

    def build(self, env: "StatefulEnvironment") -> Learner: ...


@dataclass
class CollectionStats:
    """Global frames collected and closed windows at their frame offsets in this call."""

    frames: int
    episode_windows: list[tuple[int, dict[str, float | int]]] = field(default_factory=list)


class TrainingLearner(Learner, Protocol):
    episode_stats: "EpisodeStats"

    def record(self, transition: TensorDict) -> None: ...
    def collect(self, env: "StatefulEnvironment", carry: TensorDict) -> tuple[TensorDict, CollectionStats]: ...
    def train_op(self) -> dict[str, float]: ...


@runtime_checkable
class TrainingConfig(LearnerConfig, Protocol):
    @override
    def build(self, env: "StatefulEnvironment") -> TrainingLearner: ...
