"""Common interface for scene sensors and their configurations."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from tensordict import TensorDict

if TYPE_CHECKING:
    import newton

    from newrl.core.scene import Scene


class Sensor(ABC):
    """Expose named fields from the current simulator state."""

    @property
    @abstractmethod
    def fields(self) -> tuple[str, ...]:
        """Names available to the scene's physical read plan."""

    @abstractmethod
    def initialize(self, scene: "Scene") -> None:
        """Allocate resources after the environment selects active sensors."""

    @abstractmethod
    def read(self, state: "newton.State", fields: tuple[str, ...]) -> TensorDict:
        """Return independent batched readings for the requested fields."""


class SensorConfig(ABC):
    """Build a sensor after the scene's model and entities are available."""

    @abstractmethod
    def build(self, scene: "Scene") -> Sensor:
        """Bind the sensor to a scene."""
