"""World-space terrain hits from a height-map sensor."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from tensordict import TensorDict
from torch import Tensor, stack

from newrl.core.markers import Marker

if TYPE_CHECKING:
    from newrl.core.scene import Scene


@dataclass(frozen=True)
class HeightScan:
    sensor: str
    size: float
    section: str = "Sensors"
    perspective: bool = False

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]]:
        fields = {(self.sensor, "hit_pos_w"), (self.sensor, "valid")}
        if self.perspective:
            fields.add((self.sensor, "mount_pos_w"))
        return frozenset(fields)

    @property
    def mdp_fields(self) -> tuple[str, ...]:
        return ()

    @property
    def input_fields(self) -> tuple[str, ...]:
        return ()

    @property
    def markers(self) -> tuple[Marker, ...]:
        hits = Marker(
            name=f"{self.sensor}/hits", kind="points", size=self.size,
            color=0x40FF80, group=f"Height scan ({self.sensor})",
        )
        if not self.perspective:
            return (hits,)
        rays = Marker(
            name=f"{self.sensor}/rays", kind="bezier", segments=1, size=0.003,
            color=0xFFAE42, visible=False, group=f"Scan rays ({self.sensor})",
        )
        return hits, rays

    def _initialize(self, scene: "Scene") -> Self:
        return self

    def sample(
        self, physical_state: TensorDict, mdp_state: TensorDict, inputs: TensorDict | None = None
    ) -> dict[str, tuple[Tensor, Tensor]]:
        sensor = physical_state[self.sensor]
        hits = sensor["hit_pos_w"].flatten(1, -2)
        valid = sensor["valid"].flatten(1)
        samples = {f"{self.sensor}/hits": (hits, valid)}
        if self.perspective:
            mount = sensor["mount_pos_w"][:, None, :].expand_as(hits)
            samples[f"{self.sensor}/rays"] = (stack((mount, hits), dim=2), valid)
        return samples
