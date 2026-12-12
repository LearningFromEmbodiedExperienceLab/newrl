"""Signed permutations for left–right reflection of flattened features."""

from collections.abc import Mapping, Sequence
from typing import override

import torch
from torch import nn

Partner = str | tuple[str, int]


def mirrored(mapping: Mapping[str, Partner]) -> dict[str, tuple[str, int]]:
    """Fill reverse partners for a one-sided left–right map.

    Values are ``(partner, sign)``. A bare string is a body partner with
    sign ``+1``. Reverse entries keep the same sign; self-pairs stay as
    written. The input mapping is not mutated.
    """
    filled: dict[str, tuple[str, int]] = {}
    for name, value in mapping.items():
        if isinstance(value, str):
            partner, sign = value, 1
        else:
            partner, sign = value
            if sign not in (-1, 1):
                raise ValueError(f"Symmetry sign for {name!r} must be -1 or 1")
        pair = (partner, sign)
        reverse = (name, sign)
        existing = filled.get(name)
        if existing is not None and existing != pair:
            raise ValueError(f"Conflicting symmetry for {name!r}: {existing} vs {pair}")
        filled[name] = pair
        existing_reverse = filled.get(partner)
        if existing_reverse is not None and existing_reverse != reverse:
            raise ValueError(
                f"Conflicting symmetry for {partner!r}: {existing_reverse} vs {reverse}"
            )
        filled[partner] = reverse
    return filled


class SymmetryTransform(nn.Module):
    def __init__(
        self, permutation: Sequence[int], signs: Sequence[int], *,
        channel_signs: Sequence[int] = (),
    ) -> None:
        super().__init__()
        if any(sign not in (-1, 1) for sign in channel_signs):
            raise ValueError("Channel signs must be -1 or 1")
        self.register_buffer(
            "channel_signs",
            torch.tensor(channel_signs, dtype=torch.int8).view(-1, 1, 1) if channel_signs else None,
            persistent=False,
        )
        width = len(permutation)
        if sorted(permutation) != list(range(width)):
            raise ValueError("Symmetry indices must be a permutation")
        if len(signs) != width or any(sign not in (-1, 1) for sign in signs):
            raise ValueError("Each symmetry index must have a sign of -1 or 1")
        if any(
            permutation[partner] != index or signs[index] != signs[partner]
            for index, partner in enumerate(permutation)
        ):
            raise ValueError("Applying the reflection twice must recover the input")
        self.register_buffer(
            "indices", torch.tensor(permutation, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "signs", torch.tensor(signs, dtype=torch.int8), persistent=False
        )

    @override
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        reflected = self.permute(values) * self.signs
        if self.channel_signs is not None:
            reflected = reflected * self.channel_signs
        return reflected

    def permute(self, values: torch.Tensor) -> torch.Tensor:
        """Reflect features such as Gaussian scales that have no sign change."""
        if values.shape[-1] != self.indices.numel():
            raise ValueError(
                f"Expected {self.indices.numel()} symmetry features, got {values.shape[-1]}"
            )
        return values.index_select(-1, self.indices)

    @classmethod
    def cat(cls, transforms: Sequence["SymmetryTransform"]) -> "SymmetryTransform":
        if len(transforms) == 1:
            return transforms[0]
        indices = []
        signs = []
        for transform in transforms:
            if transform.channel_signs is not None:
                raise ValueError("Spatial transforms cannot be combined as vector features")
            offset = len(indices)
            indices.extend(index + offset for index in transform.indices.tolist())
            signs.extend(transform.signs.tolist())
        return cls(indices, signs)

    @classmethod
    def from_names(
        cls,
        labels: Sequence[str],
        partners: Mapping[str, tuple[str, int]],
        component_signs: tuple[int, ...] = (1,),
    ) -> "SymmetryTransform":
        """Bind name pairs to scene order and expand row-major vector features."""
        names = [label.rsplit("/", 1)[-1] for label in labels]
        positions = {name: index for index, name in enumerate(names)}
        if len(positions) != len(names):
            raise ValueError(f"Ambiguous symmetry labels in {labels}")
        width = len(component_signs)
        indices = []
        signs = []
        for name in names:
            if name not in partners:
                raise ValueError(f"No symmetry partner declared for {name!r}")
            partner, sign = partners[name]
            if partner not in positions:
                raise ValueError(
                    f"Symmetry partner {partner!r} for {name!r} was not selected"
                )
            offset = width * positions[partner]
            indices.extend(range(offset, offset + width))
            signs.extend(sign * component_sign for component_sign in component_signs)
        return cls(indices, signs)
