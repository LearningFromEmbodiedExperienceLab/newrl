"""Pure term evaluations: inputs must never be mutated or RNG advanced.

Terms may declare ``state_history`` as a mapping from task-state keys to
observation readers. The MDP binds those readers, initializes/resets history,
and records successor values after scoring, preserving imagination gradients.
"""

from typing import Protocol

import torch
from tensordict import TensorDict

from .bounds import PotentialBounds, RewardBounds


class ObservationTerm(Protocol):
    @property
    def shape(self) -> torch.Size:
        """Shape of one world's observation, excluding the batch dimension."""
        ...

    def __call__(
        self,
        physical_state: TensorDict,
        mdp_state: TensorDict,
        /,
    ) -> torch.Tensor:
        """Return observations with shape `[num_envs, *shape]`."""
        ...


TermOutput = torch.Tensor | tuple[torch.Tensor, torch.Tensor]


class RewardTerm(Protocol):
    @property
    def bounds(self) -> RewardBounds | PotentialBounds:
        """What the term pays, including its weight, and when.

        The upper bound must be finite once the term is bound to a scene. The
        lower bound may be -inf.
        """
        ...

    def __call__(
        self,
        physical_state: TensorDict,
        mdp_state: TensorDict,
        /,
    ) -> TermOutput:
        """Return rewards of shape `[num_envs, 1]`, optionally paired with a boolean active column."""
        ...


class MetricTerm(Protocol):
    """A diagnostic scalar scored alongside the rewards but never trained on.

    Metric terms see exactly what reward terms see, so any ``RewardTerm`` is
    also a ``MetricTerm``: declare the same term under ``MDP.metrics`` to log a
    quantity without paying for it in the policy update.
    """

    def __call__(
        self,
        physical_state: TensorDict,
        mdp_state: TensorDict,
        /,
    ) -> TermOutput:
        """Return metric values of shape `[num_envs, 1]`, optionally paired with a boolean active column."""
        ...


class EpisodeEndTerm(Protocol):
    def __call__(
        self,
        physical_state: TensorDict,
        mdp_state: TensorDict,
        /,
    ) -> torch.Tensor:
        """Return boolean episode-end flags with shape `[num_envs, 1]`."""
        ...
