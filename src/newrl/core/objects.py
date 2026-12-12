from dataclasses import dataclass
from math import isfinite
from typing import Protocol

import newton


class ObjectConfig(Protocol):
    def build(self) -> newton.ModelBuilder: ...


@dataclass(frozen=True)
class ObjectVariants:
    variants: tuple[ObjectConfig, ...]
    weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.variants:
            raise ValueError("ObjectVariants requires at least one variant")
        if self.weights is not None and (
            len(self.weights) != len(self.variants)
            or any(w < 0 or not isfinite(w) for w in self.weights)
            or not 0 < sum(self.weights) < float("inf")
        ):
            raise ValueError("Supply one finite nonnegative weight per variant with positive total")
