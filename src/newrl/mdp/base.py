"""Composable batched task terms evaluated on the simulator successor."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import TYPE_CHECKING, Self, TypeVar

import torch
from tensordict import TensorDict

from newrl.utils.hashing import advance_key, initial_keys
from newrl.utils.symmetry import SymmetryTransform

from .actions import ActionConfig
from .observations import History
from .terms import EpisodeEndTerm, MetricTerm, ObservationTerm, RewardTerm

if TYPE_CHECKING:
    from newrl.scene import Scene
    from newrl.visualizations.task import TaskVisualization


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
            low, high = term.range
            if not math.isfinite(high) or math.isnan(low) or low > high:
                raise ValueError(
                    f"Reward term {name!r} needs a finite upper bound and low <= high, got {(low, high)}"
                )
        return bound

    @cached_property
    def keys(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.terms)

    @property
    def range(self) -> tuple[float, float]:
        """Per-step bounds of the summed group reward. The lower bound may be -inf."""
        return (
            sum(term.range[0] for _, term in self.terms),
            sum(term.range[1] for _, term in self.terms),
        )

    def contributions(
        self,
        physical_state: TensorDict,
        mdp_state: TensorDict,
        /,
    ) -> dict[str, torch.Tensor]:
        return {
            name: term(physical_state, mdp_state) for name, term in self.terms
        }

    def __call__(
        self,
        physical_state: TensorDict,
        mdp_state: TensorDict,
        /,
    ) -> torch.Tensor:
        values = self.contributions(physical_state, mdp_state)
        _check_column_shape(values, (*mdp_state.batch_size, 1))
        return torch.cat(tuple(values.values()), dim=-1)


@dataclass
class MDP:
    """Task terms. Observations and rewards are groups; the rest are flat.

    An observation group evaluates to one concatenated vector at
    ``observation[group]``. Each reward group concatenates its terms at
    ``reward[group]``. Its columns follow the group's ``keys`` order.
    Named episode-end flags appear in ``termination_terms`` and
    ``truncation_terms`` alongside their aggregate flags. Metrics are
    diagnostics scored like rewards and reported per name at ``metrics[name]``;
    nothing trains on them, so learners keep them out of their storage.
    """

    observations: dict[str, ObservationGroup] = field(default_factory=dict)
    rewards: dict[str, RewardGroup] = field(default_factory=dict)
    metrics: dict[str, MetricTerm] = field(default_factory=dict)
    terminations: dict[str, EpisodeEndTerm] = field(default_factory=dict)
    truncations: dict[str, EpisodeEndTerm] = field(default_factory=dict)
    actions: dict[str, ActionConfig] = field(default_factory=dict)
    # Seed of the per-world noise keys that noisy observation terms hash.
    noise_seed: int = 0
    _history: dict[str, ObservationTerm] = field(default_factory=dict, init=False, repr=False)

    _observation_history: dict[str, History] = field(default_factory=dict, init=False, repr=False)
    # Past actions kept in mdp_state["action_history"]: the most any term reads, at least one.
    _action_steps: int = field(default=1, init=False, repr=False)

    def _initialize(self, scene: "Scene") -> Self:
        """Bind terms that supply a scene initialization hook."""
        _require_groups(self.observations, "observation", ObservationGroup)
        _require_groups(self.rewards, "reward", RewardGroup)
        bound = replace(
            self,
            observations={
                name: _bind(group, scene) for name, group in self.observations.items()
            },
            rewards={name: _bind(group, scene) for name, group in self.rewards.items()},
            metrics={name: _bind(term, scene) for name, term in self.metrics.items()},
            terminations={
                name: _bind(term, scene) for name, term in self.terminations.items()
            },
            truncations={
                name: _bind(term, scene) for name, term in self.truncations.items()
            },
        )
        for group_name, group in bound.observations.items():
            terms = []
            for term_name, term in group.terms:
                if isinstance(term, History):
                    key = f"observation_history:{(group_name, term_name)!r}"
                    term = replace(term, _key=key)
                    bound._observation_history[key] = term
                terms.append((term_name, term))
            bound.observations[group_name] = replace(group, terms=tuple(terms))
        terms = [term for group in (*bound.observations.values(), *bound.rewards.values()) for _, term in group.terms]
        terms.extend((*bound.metrics.values(), *bound.terminations.values(), *bound.truncations.values()))
        bound._action_steps = max((1, *(getattr(term, "action_history_steps", 0) for term in terms)))
        for term in terms:
            for name, reader in getattr(term, "state_history", {}).items():
                if name in ("episode_step", "action_history", "action") or name.startswith("observation_history:"):
                    raise ValueError(f"Reserved MDP history name {name!r}")
                reader = _bind(reader, scene)
                if name in bound._history and bound._history[name] != reader:
                    raise ValueError(f"Conflicting MDP history sources for {name!r}")
                bound._history[name] = reader
        return bound

    def _physical_terms(self) -> tuple[tuple[str, object], ...]:
        labeled = []
        for kind, groups in (("observation", self.observations), ("reward", self.rewards)):
            for group_name, group in groups.items():
                labeled.extend(
                    (f"{kind}/{group_name}/{term_name}", term)
                    for term_name, term in group.terms
                )
        labeled.extend((f"metric/{name}", term) for name, term in self.metrics.items())
        labeled.extend((f"termination/{name}", term) for name, term in self.terminations.items())
        labeled.extend((f"truncation/{name}", term) for name, term in self.truncations.items())
        labeled.extend((f"history/{name}", term) for name, term in self._history.items())
        return tuple(labeled)

    def physical_field_consumers(self) -> tuple[dict[tuple[str, str], tuple[str, ...]], tuple[str, ...]]:
        """Map each physical field to the bound terms that read it.

        Terms with no ``physical_fields`` are returned separately. They force a
        complete snapshot, so they are not attributed to every field.
        """
        consumers: dict[tuple[str, str], list[str]] = {}
        undeclared = []
        for label, term in self._physical_terms():
            required = getattr(term, "physical_fields", None)
            if required is None:
                undeclared.append(label)
                continue
            for pair in sorted(required):
                consumers.setdefault(pair, []).append(label)
        return (
            {field: tuple(labels) for field, labels in consumers.items()},
            tuple(undeclared),
        )

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]] | None:
        """Fields required by bound terms. None means an undeclared term needs a full snapshot."""
        fields = set()
        for _, term in self._physical_terms():
            required = getattr(term, "physical_fields", None)
            if required is None:
                return None
            fields.update(required)
        return frozenset(fields)

    def visualizations(self) -> tuple["TaskVisualization", ...]:
        """Declare optional components for interactive playback."""
        return ()

    def initial_state(
        self, num_envs: int, action_dim: int, device: torch.device
    ) -> TensorDict:
        return TensorDict(
            {
                "episode_step": torch.zeros(
                    (num_envs, 1), dtype=torch.long, device=device
                ),
                "action_history": torch.zeros((num_envs, self._action_steps, action_dim), device=device),
                "noise_key": initial_keys(self.noise_seed, num_envs, device),
                **{name: torch.zeros((num_envs, *reader.shape), device=device) for name, reader in self._history.items()},
                **{name: torch.zeros((num_envs, *term.shape), device=device)
                   for name, term in self._observation_history.items()},
            },
            batch_size=[num_envs],
            device=device,
        )

    @property
    def command_fields(self) -> tuple[str, ...]:
        """MDP state fields an outer loop may write through a step's ``command`` input.

        Empty for a task that samples its own commands. A task whose commands
        are its control input, such as a downstream task driving a frozen
        controller, lists them here; the environment writes them before the
        step, so the action and the rewards both see the written command.
        """
        return ()

    @property
    def replay_fields(self) -> tuple[str, ...]:
        """Compact task memory needed to reconstruct replay decision states."""
        # Task preparation runs before scene binding, when reader shapes are
        # unavailable but every history key must already be discoverable.
        history = dict.fromkeys(self._history)
        terms = [term for group in (*self.observations.values(), *self.rewards.values()) for _, term in group.terms]
        terms.extend((*self.metrics.values(), *self.terminations.values(), *self.truncations.values()))
        for term in terms:
            history.update(dict.fromkeys(getattr(term, "state_history", {})))
        observation_history = tuple(
            f"observation_history:{(group_name, term_name)!r}"
            for group_name, group in self.observations.items()
            for term_name, term in group.terms if isinstance(term, History)
        )
        return ("episode_step", "action_history", "noise_key", *history, *observation_history)

    def restore_replay_state(self, state: TensorDict) -> TensorDict:
        """Rebuild task state without advancing time or sampling randomness."""
        return state.clone()

    def prepare_reset(
        self, mdp_state: TensorDict, ids: torch.Tensor | slice
    ) -> tuple[TensorDict, dict[str, TensorDict]]:
        """Sample task state and poses before the environment applies a reset.

        Advance RNG only for selected worlds. Reset counters and memory that do
        not require the resulting physical state. Return new MDP state and poses;
        inputs and unselected worlds are preserved. Subclasses extend this method
        via super(). Physical history is initialized later by finalize_reset.
        """
        next_mdp_state = mdp_state.clone()
        next_mdp_state["episode_step"][ids] = 0
        next_mdp_state["action_history"][ids] = 0
        # Each episode draws fresh observation noise; other worlds keep their keys.
        next_mdp_state["noise_key"][ids] = advance_key(next_mdp_state["noise_key"][ids])
        for name in (*self._history, *self._observation_history):
            next_mdp_state[name][ids] = 0
        return next_mdp_state, {}

    def finalize_reset(
        self,
        physical_state: TensorDict,
        mdp_state: TensorDict,
        ids: torch.Tensor | slice,
    ) -> TensorDict:
        """Initialize task memory from the actual post-spawn physical snapshot.

        Called after poses, solver/sensor resets, and FK, before observations.
        The environment uses this same snapshot for the reset observation.
        Do not sample RNG or alter physics here. Return new state, preserving
        inputs and unselected worlds; subclasses extend via super().
        """
        state = mdp_state.clone()
        for name, reader in self._history.items():
            state[name][ids] = reader(physical_state, mdp_state)[ids]
        for name, term in self._observation_history.items():
            sample = term.term(physical_state, mdp_state)[ids]
            state[name][ids] = sample.unsqueeze(1).expand(-1, term.steps, *term.term.shape)
        return state

    def step(
        self, physical_state: TensorDict, mdp_state: TensorDict, action: torch.Tensor,
        *, observe: bool = True,
    ) -> tuple[TensorDict, TensorDict]:
        """Advance task memory using successor physics, without resetting.

        Rewards see decision-time goals, counters and history, plus the executed
        action. Endings and observations see successor task state. Inputs are
        never mutated; tensor operations retain gradients for imagination.
        With ``observe=False`` the transition omits the observation, for callers
        that only score rewards and endings.
        """
        state = mdp_state.clone()
        state["action"] = action
        reward = self.compute_reward(physical_state, state)
        # Metrics see exactly what rewards see, so a reward term reused as a
        # metric reports the number the reward scored.
        metrics = self.compute_metrics(physical_state, state) if observe else None
        del state["action"]
        state["episode_step"] += 1
        # Oldest first: drop the oldest action, append the one just applied.
        state["action_history"] = torch.cat((state["action_history"][..., 1:, :], action.unsqueeze(-2)), -2)
        for name, reader in self._history.items():
            state[name] = reader(physical_state, mdp_state).clone()
        for name, term in self._observation_history.items():
            # The successor step count, as the direct observation of this sample sees.
            sample = term.term(physical_state, state)
            axis = len(mdp_state.batch_size)
            state[name] = torch.cat((mdp_state[name].narrow(axis, 1, term.steps - 1),
                                     sample.unsqueeze(axis)), dim=axis)
        extra = self._advance_task_state(physical_state, state)
        termination_terms = self.compute_termination(physical_state, state)
        truncation_terms = self.compute_truncation(physical_state, state)
        terminated = self._any(termination_terms, state)
        truncated = self._any(truncation_terms, state)
        transition = TensorDict(
            {
                **extra,
                "reward": reward,
                **({} if metrics is None else {"metrics": metrics}),
                "termination_terms": termination_terms,
                "truncation_terms": truncation_terms,
                "terminated": terminated,
                "truncated": truncated,
                "done": terminated | truncated,
            },
            batch_size=state.batch_size, device=state.device,
        )
        if observe:
            transition["observation"] = self.compute_observation(physical_state, state)
        return state, transition

    def _advance_task_state(self, physical_state: TensorDict, state: TensorDict) -> dict[str, torch.Tensor]:
        """Update owned successor memory after scoring; return extra transition fields."""
        return {}

    def compute_observation(self, physical_state: TensorDict, mdp_state: TensorDict) -> TensorDict:
        """Evaluate observation groups without changing either input."""
        return TensorDict(
            {name: group(physical_state, mdp_state) for name, group in self.observations.items()},
            batch_size=mdp_state.batch_size, device=mdp_state.device,
        )

    def compute_reward(self, physical_state: TensorDict, mdp_state: TensorDict) -> TensorDict:
        """Evaluate reward groups; action-dependent terms require mdp_state.action."""
        return TensorDict(
            {name: group(physical_state, mdp_state) for name, group in self.rewards.items()},
            batch_size=mdp_state.batch_size, device=mdp_state.device,
        )

    def compute_metrics(self, physical_state: TensorDict, mdp_state: TensorDict) -> TensorDict:
        """Evaluate named diagnostic scalars without changing either input."""
        values = {name: term(physical_state, mdp_state) for name, term in self.metrics.items()}
        _check_column_shape(values, (*mdp_state.batch_size, 1))
        return TensorDict(values, batch_size=mdp_state.batch_size, device=mdp_state.device)

    def compute_termination(self, physical_state: TensorDict, mdp_state: TensorDict) -> TensorDict:
        """Evaluate named boolean termination terms without advancing state."""
        return self._evaluate(self.terminations, physical_state, mdp_state)

    def compute_truncation(self, physical_state: TensorDict, mdp_state: TensorDict) -> TensorDict:
        """Evaluate named boolean truncation terms without advancing state."""
        return self._evaluate(self.truncations, physical_state, mdp_state)

    def compute_survival(self, physical_state: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        """Differentiable imagined continuation where terms support it; excludes truncation."""
        survival = torch.ones((*mdp_state.batch_size, 1), device=mdp_state.device)
        for term in self.terminations.values():
            compute = getattr(term, 'survival', None)
            value = (~term(physical_state, mdp_state)).float() if compute is None else compute(physical_state, mdp_state)
            _check_column_shape({'survival': value}, survival.shape)
            survival = survival * value
        return survival

    @staticmethod
    def _evaluate(
        terms: Mapping[str, EpisodeEndTerm],
        physical_state: TensorDict,
        mdp_state: TensorDict,
    ) -> TensorDict:
        values = TensorDict(
            {name: term(physical_state, mdp_state) for name, term in terms.items()},
            batch_size=mdp_state.batch_size,
            device=mdp_state.device,
        )
        _check_column_shape(values, (*mdp_state.batch_size, 1))
        if any(value.dtype != torch.bool for value in values.values()):
            raise TypeError("Episode-end terms must return boolean tensors")
        return values

    @staticmethod
    def _any(terms: TensorDict, mdp_state: TensorDict) -> torch.Tensor:
        column_shape = (*mdp_state.batch_size, 1)
        _check_column_shape(terms, column_shape)
        flags = torch.zeros(column_shape, device=mdp_state.device, dtype=torch.bool)
        for value in terms.values():
            flags |= value
        return flags
