"""Composable batched task terms evaluated on the simulator successor."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Self

import torch
from tensordict import TensorDict

from newrl.utils.hashing import advance_key, initial_keys

from .actions import ActionConfig
from .groups import (
    ObservationGroup,
    RewardGroup,
    _bind,
    _check_column_shape,
    _require_groups,
    _term_value,
)
from .history import History
from .perturbations import PerturbationConfig
from .terms import EpisodeEndTerm, MetricTerm, ObservationTerm

if TYPE_CHECKING:
    from newrl.core.scene import Scene
    from newrl.core.visualization import TaskVisualization


@dataclass(frozen=True)
class PlaybackChoice:
    """Finite set of reset-time choices advertised by a bound MDP."""

    label: str
    options: tuple[str, ...]
    value: str

    def __post_init__(self) -> None:
        if self.value not in self.options or len(set(self.options)) != len(self.options):
            raise ValueError("Playback choices require unique options including the current value")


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
    perturbations: dict[str, PerturbationConfig] = field(default_factory=dict)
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

    def _union_physical_fields(self, terms) -> frozenset[tuple[str, str]] | None:
        """Union declared ``physical_fields``. None means an undeclared term needs a full snapshot."""
        fields = set()
        for term in terms:
            required = getattr(term, "physical_fields", None)
            if required is None:
                return None
            fields.update(required)
        return frozenset(fields)

    @property
    def physical_fields(self) -> frozenset[tuple[str, str]] | None:
        """Fields required by bound terms. None means an undeclared term needs a full snapshot."""
        return self._union_physical_fields(term for _, term in self._physical_terms())

    @property
    def observation_fields(self) -> frozenset[tuple[str, str]] | None:
        """Physical fields read by observation terms. None if any term is undeclared."""
        return self._union_physical_fields(
            term for group in self.observations.values() for _, term in group.terms
        )

    @property
    def reward_fields(self) -> frozenset[tuple[str, str]] | None:
        """Physical fields read by reward terms. None if any term is undeclared."""
        return self._union_physical_fields(
            term for group in self.rewards.values() for _, term in group.terms
        )

    @property
    def termination_fields(self) -> frozenset[tuple[str, str]] | None:
        """Physical fields read by termination and truncation terms. None if any term is undeclared."""
        return self._union_physical_fields((*self.terminations.values(), *self.truncations.values()))

    def playback_settings(self) -> dict[str, PlaybackChoice]:
        """Expose independent choices for interactive playback only."""
        return {}

    def apply_playback_settings(self, values: Mapping[str, str]) -> None:
        """Set validated choices on this bound instance before a fresh reset or restore."""
        if values:
            raise ValueError("This task has no playback settings")

    def visualizations(self) -> tuple["TaskVisualization", ...]:
        """Declare optional components for interactive playback."""
        return ()

    def episode_success(self, group: str, total: torch.Tensor, state: TensorDict) -> torch.Tensor:
        """Classify evaluation episodes from the selected reward sum and terminal state."""
        return total > 0

    def goal_points(self, mdp_state: TensorDict) -> torch.Tensor | None:
        """World-space points ``[num_envs, num_points, 3]`` marking each world's goal.

        Recordings draw them and frame their camera around them. None for tasks
        without a goal position.
        """
        return None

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
        commanded_action: torch.Tensor | None = None, *, observe: bool = True,
    ) -> tuple[TensorDict, TensorDict]:
        """Advance task memory using successor physics, without resetting.

        Rewards see decision-time goals, counters and history, plus the executed
        action and, as ``commanded_action``, the policy's action before the action
        components clamped it. It defaults to the executed action. Endings and observations see successor task state. Inputs are
        never mutated; tensor operations retain gradients for imagination.
        With ``observe=False`` the transition omits the observation, for callers
        that only score rewards and endings.
        """
        state = mdp_state.clone()
        state["action"] = action
        state["commanded_action"] = action if commanded_action is None else commanded_action
        reward_masks, metric_masks = {}, {}
        reward = self.compute_reward(physical_state, state, masks=reward_masks if observe else None)
        # Metrics see exactly what rewards see, so a reward term reused as a
        # metric reports the number the reward scored.
        metrics = self.compute_metrics(physical_state, state, masks=metric_masks) if observe else None
        del state["action"], state["commanded_action"]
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
                **({"reward_active": reward_masks} if reward_masks else {}),
                **({"metric_active": metric_masks} if metric_masks else {}),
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

    def compute_reward(
        self, physical_state: TensorDict, mdp_state: TensorDict, *, masks: dict[str, torch.Tensor] | None = None,
    ) -> TensorDict:
        """Collect masks only for groups containing explicitly conditional terms."""
        values = {}
        for name, group in self.rewards.items():
            columns = {}
            values[name] = group(physical_state, mdp_state, masks=columns if masks is not None else None)
            if columns and masks is not None:
                dense = torch.ones_like(values[name][..., :1], dtype=torch.bool)
                masks[name] = torch.cat([columns.get(key, dense) for key, _ in group.terms], -1)
        return TensorDict(values, batch_size=mdp_state.batch_size, device=mdp_state.device)

    def compute_metrics(
        self, physical_state: TensorDict, mdp_state: TensorDict, *, masks: dict[str, torch.Tensor] | None = None,
    ) -> TensorDict:
        """Evaluate named diagnostic scalars without changing either input."""
        values = {name: _term_value(name, term(physical_state, mdp_state), masks)
                  for name, term in self.metrics.items()}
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
