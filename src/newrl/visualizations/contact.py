"""Current and last contact positions as colored point markers."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from tensordict import TensorDict
from torch import Tensor

from newrl.core.markers import Marker

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass(frozen=True)
class ContactPositions:
    sensor: str
    section: str = "Sensors"

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        return frozenset({
            (self.sensor, "current_contact_pose_w"),
            (self.sensor, "current_contact_pose_valid"),
            (self.sensor, "last_contact_pose_w"),
            (self.sensor, "last_contact_pose_valid"),
        })

    @property
    def mdp_fields(self) -> tuple[str, ...]:
        return ()

    @property
    def input_fields(self) -> tuple[str, ...]:
        return ()

    @property
    def markers(self) -> tuple[Marker, ...]:
        return (
            Marker(
                name=f"{self.sensor}/current_contact", kind="points",
                size=0.045, color=0x40C4FF,
                group=f"Current contacts ({self.sensor})",
            ),
            Marker(
                name=f"{self.sensor}/last_contact", kind="points",
                size=0.045, color=0xFF60C0,
                group=f"Last contacts ({self.sensor})",
            ),
        )

    def _initialize(self, scene: "Scene") -> Self:
        return self

    def sample(
        self, physical_state: TensorDict, mdp_state: TensorDict, inputs: TensorDict | None = None
    ) -> dict[str, tuple[Tensor, Tensor]]:
        sensor = physical_state[self.sensor]
        return {
            f"{self.sensor}/current_contact": (
                sensor["current_contact_pose_w"][..., :3],
                sensor["current_contact_pose_valid"],
            ),
            f"{self.sensor}/last_contact": (
                sensor["last_contact_pose_w"][..., :3],
                sensor["last_contact_pose_valid"],
            ),
        }
