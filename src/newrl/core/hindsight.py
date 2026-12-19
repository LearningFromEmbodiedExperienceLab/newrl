"""Task-owned transforms of sampled online replay windows."""
from typing import Protocol

import torch
from tensordict import TensorDict


class Hindsight(Protocol):
    fields: tuple[str, ...]  # Additional successor MDP memory to record
    observation_key: str
    episode_end: bool

    def context_steps(self, window: int) -> int:
        """Total transitions needed, or fixed episode horizon for terminal context."""
        ...

    def relabel(self, batch: TensorDict, memory: TensorDict, observation: TensorDict,
                complete: torch.Tensor, attempt: torch.Tensor) -> dict[str, torch.Tensor]:
        """Edit valid rows of gathered [batch, window] samples, returning scalar diagnostics.

        Context contains successor observations and memory, either [batch, steps]
        starting at the sampled transition or [batch] at the episode end.
        Both masks are [batch, 1]. Ignore incomplete or unselected contexts.
        """
        ...
