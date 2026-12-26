"""Composable batched task terms evaluated on the simulator successor."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, TypeVar

import torch
from tensordict import TensorDict

from newrl.utils.symmetry import SymmetryTransform

from .bounds import RewardBounds
from .terms import ObservationTerm, RewardTerm, TermOutput

if TYPE_CHECKING:
    from newrl.core.scene import Scene


TermT = TypeVar("TermT")


def _bind(term: TermT, scene: "Scene") -> TermT:
    initialize = getattr(term, "_initialize", None)
    return term if initialize is None else initialize(scene)


def _term_pairs(
    terms: Mapping[str, TermT] | Iterable[tuple[str, TermT]],
    kind: str,
) -> tuple[tuple[str, TermT], ...]:
    pairs = terms.items() if isinstance(terms, Mapping) else terms
    pairs = tuple((name, term) for name, term in pairs)
    if not pairs:
        raise ValueError(f"Each {kind} group must contain at least one term")
    if len({name for name, _ in pairs}) != len(pairs):
        raise ValueError(f"Duplicate {kind} term names")
    return pairs


def _require_groups(groups: dict, kind: str, group_type: type) -> None:
    for name, group in groups.items():
        if not isinstance(group, group_type):
            raise TypeError(
                f"{kind} group {name!r} must be a {group_type.__name__}, got {type(group).__name__}"
            )


def _term_value(name: str, output: TermOutput, masks: dict[str, torch.Tensor] | None) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    value, active = output
    if not isinstance(active, torch.Tensor) or active.dtype != torch.bool:
        raise TypeError(f"Expected a boolean active mask for {name!r}")
    if active.shape != value.shape or active.device != value.device:
        raise ValueError(f"Active mask must match the shape and device of {name!r}")
    if masks is not None:
        masks[name] = active
    return value


def _check_column_shape(
    terms: Mapping[str, torch.Tensor] | TensorDict,
    shape: tuple[int, ...],
) -> None:
    for name, value in terms.items():
        if value.shape != shape:
            raise ValueError(
                f"Expected MDP term {name!r} to have shape {shape}, got {tuple(value.shape)}"
            )


def is_spatial(term: object) -> bool:
    """Whether an observation term is a [C, H, W] grid or image."""
    return bool(getattr(term, "spatial", False))


@dataclass(frozen=True)
class ObservationGroup:
    """Concatenate named observation terms in definition order.

    Accepts a dict or name-term pairs and stores a tuple of pairs. A group is
    either all vector terms or all spatial terms (``spatial = True`` on the term,
    shape [C, H, W]); mixing them raises. Vector groups flatten each term and
    concatenate, so ``shape`` is the per-world width. Spatial groups keep their
    grid: terms must share H, W and dtype, concatenate along channels, and
    ``shape`` is [sum C, H, W]. ``__call__`` returns ``[num_envs, *shape]``.
    """

    terms: tuple[tuple[str, ObservationTerm], ...] | dict[str, ObservationTerm] = field(
        metadata={"named_pairs": True}
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "terms", _term_pairs(self.terms, "observation"))
        kinds = {name: is_spatial(term) for name, term in self.terms}
        if len(set(kinds.values())) > 1:
            spatial = sorted(name for name, kind in kinds.items() if kind)
            raise ValueError(f"Observation group mixes spatial terms {spatial} with vector terms")

    def _initialize(self, scene: "Scene") -> "ObservationGroup":
        bound = replace(
            self, terms=tuple((name, _bind(term, scene)) for name, term in self.terms)
        )
        if bound.spatial:
            shapes = {name: tuple(term.shape) for name, term in bound.terms}
            if any(len(shape) != 3 for shape in shapes.values()):
                raise ValueError(f"Spatial observation terms must have shape [C, H, W], got {shapes}")
            if len({shape[1:] for shape in shapes.values()}) > 1:
                raise ValueError(f"Spatial observation terms in one group need equal H and W, got {shapes}")
        return bound

    @cached_property
    def spatial(self) -> bool:
        """Whether this group holds [C, H, W] grid or image terms."""
        return any(is_spatial(term) for _, term in self.terms)

    @cached_property
    def shape(self) -> torch.Size:
        if self.spatial:
            first = self.terms[0][1].shape
            return torch.Size((sum(term.shape[0] for _, term in self.terms), *first[1:]))
        return torch.Size((sum(term.shape.numel() for _, term in self.terms),))

    @cached_property
    def keys(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.terms)

    def symmetry_transform(self, scene: "Scene") -> SymmetryTransform:
        """Reflection of the group's last dimension: features, or grid width W."""
        transforms = []
        for name, term in self.terms:
            mirror = getattr(term, "symmetry_transform", None)
            if mirror is None:
                raise ValueError(f"Observation term {name!r} does not declare a mirror")
            try:
                transform = mirror(scene)
                width = term.shape[-1] if self.spatial else term.shape.numel()
                if transform.indices.numel() != width:
                    raise ValueError(
                        "Mirror width does not match the term's grid width"
                        if self.spatial else "Mirror width does not match the term's flattened shape"
                    )
            except ValueError as exc:
                raise ValueError(
                    f"Cannot reflect observation term {name!r}: {exc}"
                ) from exc
            transforms.append(transform)
        if self.spatial:
            # Channels share the grid, so every term must reflect the width identically.
            first = transforms[0]
            if any(not (torch.equal(t.indices, first.indices) and torch.equal(t.signs, first.signs))
                   for t in transforms[1:]):
                raise ValueError("Spatial terms in one group must share a width reflection")
            if len(transforms) > 1 and any(t.channel_signs is not None for t in transforms):
                signs = []
                for (_, term), transform in zip(self.terms, transforms, strict=True):
                    channels = transform.channel_signs
                    signs.extend([1] * term.shape[0] if channels is None else channels.flatten().tolist())
                return SymmetryTransform(first.indices.tolist(), first.signs.tolist(), channel_signs=signs)
            return first
        return SymmetryTransform.cat(transforms)

    def __call__(
        self,
        physical_state: TensorDict,
        mdp_state: TensorDict,
        /,
    ) -> torch.Tensor:
        parts = []
        for name, term in self.terms:
            value = term(physical_state, mdp_state)
            if self.spatial:
                if value.shape != (*mdp_state.batch_size, *term.shape):
                    raise ValueError(
                        f"Spatial observation term {name!r} has shape {tuple(value.shape)} "
                        f"but declares {tuple(term.shape)}"
                    )
                parts.append(value)
                continue
            flat = value.reshape(*mdp_state.batch_size, -1)
            if flat.shape[-1] != term.shape.numel():
                raise ValueError(
                    f"Observation term {name!r} has shape {tuple(value.shape)} "
                    f"but declares {tuple(term.shape)}"
                )
            parts.append(flat)
        if not self.spatial:
            return torch.cat(parts, dim=-1)
        if len({part.dtype for part in parts}) > 1:
            raise ValueError(f"Spatial observation terms in one group need one dtype, got "
                             f"{ {name: part.dtype for (name, _), part in zip(self.terms, parts)} }")
        return torch.cat(parts, dim=-3)


@dataclass(frozen=True)
class RewardGroup:
    """Concatenate scalar reward terms stored as an ordered tuple of pairs."""

    terms: tuple[tuple[str, RewardTerm], ...] | dict[str, RewardTerm] = field(
        metadata={"named_pairs": True}
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "terms", _term_pairs(self.terms, "reward"))

    def _initialize(self, scene: "Scene") -> "RewardGroup":
        bound = replace(
            self, terms=tuple((name, _bind(term, scene)) for name, term in self.terms)
        )
        for name, term in bound.terms:
            if not math.isfinite(term.bounds.step[1]):
                raise ValueError(f"Reward term {name!r} needs a finite upper bound, got {term.bounds}")
        return bound

    @cached_property
    def keys(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.terms)

    @property
    def step_bounds(self) -> tuple[float, float]:
        """Bounds of the summed group reward at any single step. The lower bound may be -inf."""
        lows, highs = zip(*(term.bounds.step for _, term in self.terms), strict=True)
        return sum(lows), sum(highs)

    def discounted_bounds(self, gamma: float) -> tuple[float, float]:
        """Bounds of the group's discounted return from any state, zero included."""
        declared = [term.bounds for _, term in self.terms]
        # Terms paid at every step occur together, so their sum is bounded before
        # zero is included: a survival bonus offsets a penalty.
        steady = [bounds.step for bounds in declared if bounds.every_step]
        total = RewardBounds(sum(low for low, _ in steady), sum(high for _, high in steady))
        parts = [bounds.discounted(gamma) for bounds in (total, *declared) if bounds is total or not bounds.every_step]
        return sum(low for low, _ in parts), sum(high for _, high in parts)

    def contributions(
        self,
        physical_state: TensorDict,
        mdp_state: TensorDict,
        /, *, masks: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        return {
            name: _term_value(name, term(physical_state, mdp_state), masks) for name, term in self.terms
        }

    def __call__(
        self,
        physical_state: TensorDict,
        mdp_state: TensorDict,
        /, *, masks: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        values = self.contributions(physical_state, mdp_state, masks=masks)
        _check_column_shape(values, (*mdp_state.batch_size, 1))
        return torch.cat(tuple(values.values()), dim=-1)
