from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self

import torch
from tensordict import TensorDict

from newrl.utils.config import runtime_field
from newrl.utils.symmetry import SymmetryTransform

from .terms import ObservationTerm

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass(frozen=True)
class History:
    """Last ``steps`` control-step samples, oldest first and current last.

    Wrap a physical observation reader, e.g. History(JointPosition("robot"),
    steps=4). Shape is [steps, *term.shape]; observation groups flatten it in
    time-major order. Reset fills every slot with the spawned sample. The MDP
    owns the explicit buffer; evaluation never shifts it. Each sample sees the
    successor ``episode_step``, so a noisy joint reader's stored samples equal
    its direct observations. Other MDP-dependent readers, nested History
    wrappers and spatial (grid or image) terms are unsupported.
    """

    term: "ObservationTerm"
    steps: int
    _key: str | None = runtime_field()

    def __post_init__(self) -> None:
        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError("History steps must be a positive integer")
        if isinstance(self.term, History) or getattr(self.term, "state_history", {}):
            raise ValueError("History requires a physical reader without task history")
        if getattr(self.term, "spatial", False):
            raise ValueError("History of spatial (grid or image) observations is unsupported")
        if not getattr(self.term, "physical_fields", None):
            raise ValueError("History requires a reader declaring physical fields")

    @property
    def physical_fields(self):
        return self.term.physical_fields

    def _initialize(self, scene: "Scene") -> Self:
        initialize = getattr(self.term, "_initialize", None)
        return replace(self, term=self.term if initialize is None else initialize(scene))

    @property
    def shape(self) -> torch.Size:
        return torch.Size((self.steps, *self.term.shape))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        if self._key is None:
            raise RuntimeError("Bind History through an MDP before evaluating it")
        return mdp_state[self._key]

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        transform = self.term.symmetry_transform(scene)
        return SymmetryTransform.cat([transform] * self.steps)
