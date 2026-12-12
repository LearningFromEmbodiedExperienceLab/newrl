"""Diagnostic terms scored like rewards but never trained on.

A metric term sees exactly what a reward term sees (see ``MetricTerm`` in
[terms.py](terms.py)), so any reward term can be declared under
``MDP.metrics`` to log a quantity without it entering the policy update.
These terms describe behavior that no reward shapes directly, such as how many
feet touch down in a control step.
"""

from dataclasses import dataclass, replace
from typing import Self, TYPE_CHECKING

import torch
from tensordict import TensorDict

from newrl.utils.config import runtime_field

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass(frozen=True)
class BodyContactCount:
    """How many of a contact sensor's bodies touched down during the control step.

    Reads ``first_contact``, which is set when any physics substep of the step
    was an unloaded-to-loaded transition. Stance that continues from the
    previous step does not count. The mean over a rollout is touchdowns per
    control step.
    """

    sensor: str
    _bodies: int | None = runtime_field()

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({(self.sensor, "first_contact")})

    def _initialize(self, scene: "Scene") -> Self:
        scene.resolve_physical_fields(self.physical_fields)
        return replace(self, _bodies=int(scene.sensors[self.sensor].body_ids.shape[1]))

    def __call__(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        if self._bodies is None:
            raise RuntimeError("Bind the contact count metric to a scene before evaluating it")
        return physical_state[self.sensor, "first_contact"].sum(-1, keepdim=True).float()
