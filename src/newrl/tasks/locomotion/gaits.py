"""Flat twist tracking with independently scheduled, phase-continuous gait changes."""

from dataclasses import dataclass, field, replace
from typing import ClassVar, override

import torch

from newrl.core.mdp import RewardBounds
from newrl.tasks.locomotion.mdp import VelocityMDP
from newrl.utils.config import runtime_field
from newrl.utils.symmetry import SymmetryTransform

GAITS = ("walk", "trot", "pace", "bound")
# Touchdown offsets in cycles (FL FR RL RR), cycles/s and stance fraction.
PATTERNS = (
    (0., .5, .75, .25, 1.4, .72),
    (0., .5, .5, 0., 1.9, .55),
    (0., .5, 0., .5, 1.9, .55),
    (0., 0., .5, .5, 2.1, .44),
)


@dataclass(frozen=True)
class GaitClock:
    shape: ClassVar = torch.Size((10,))
    physical_fields: ClassVar = frozenset()

    def __call__(self, physical_state, mdp_state):
        angle = mdp_state["leg_phase"] * (2 * torch.pi)
        return torch.cat((angle.sin(), angle.cos(), mdp_state["cadence_duty"]), -1)

    def symmetry_transform(self, scene):
        return SymmetryTransform((1, 0, 3, 2, 5, 4, 7, 6, 8, 9), (1,) * 10)


@dataclass(frozen=True)
class GaitTracking:
    """Reward loaded stance and unloaded swing, softening the two contact boundaries."""

    feet: tuple[str, ...]
    weight: float = 4.
    _slots: tuple[int, ...] = runtime_field()
    _bodies: tuple[int, ...] = runtime_field()
    physical_fields: ClassVar = frozenset({("feet_ground", "loaded"), ("robot", "body_pose_w")})

    @property
    def bounds(self) -> RewardBounds:
        return RewardBounds(0., self.weight)

    def _initialize(self, scene):
        slots, _ = scene.sensors["feet_ground"].find_bodies(self.feet, preserve_order=True)
        bodies, _ = scene.entities["robot"].find_bodies(self.feet, preserve_order=True)
        return replace(self, _slots=tuple(slots), _bodies=tuple(bodies))

    def __call__(self, physical_state, mdp_state):
        phase = mdp_state["leg_phase"]
        duty = mdp_state["cadence_duty"][..., 1:]
        stance = phase < duty
        loaded = physical_state["feet_ground", "loaded"][..., self._slots]
        height = physical_state["robot", "body_pose_w"][..., self._bodies, 2]
        distance = torch.minimum(torch.minimum(phase, 1 - phase), (phase - duty).abs())
        confidence = (distance / .06).clamp_max(1)
        match = torch.where(loaded == stance, 1., 1 - confidence)
        swing = ((phase - duty) / (1 - duty)).clamp_min(0)
        target = .03 + .10 * (torch.pi * swing).sin()
        clearance = torch.exp(-((height - target) / .06).square())
        return self.weight * (.75 * match + .25 * clearance).mean(-1, keepdim=True)


@dataclass
class GaitMDP(VelocityMDP):
    vx: tuple[float, float] = (.35, 2.6)
    vy: tuple[float, float] = (-.25, .25)
    yaw_rate: tuple[float, float] = (-.55, .55)
    heading_probability: float = 0.
    # Positive forward limits in GAITS order. A fixed vx overrides the sampler.
    forward_limits: tuple[float, float, float, float] = (1.1, 2.2, 1.8, 2.6)
    fixed_gait: str | None = None
    gait_steps: int = 160
    transition_steps: int = 50
    cadence_scale: float = 1.
    _patterns: torch.Tensor = field(init=False, repr=False, compare=False)
    _limits: torch.Tensor = field(init=False, repr=False, compare=False)
    _dt: float = field(init=False, repr=False)

    def __post_init__(self):
        super().__post_init__()
        if len(self.forward_limits) != len(GAITS) or any(
            not 0 < v < float("inf") or (self.vx[0] != self.vx[1] and v < self.vx[0])
            for v in self.forward_limits
        ):
            raise ValueError("Each gait needs a finite forward limit covering the minimum speed")
        if self.fixed_gait is not None and self.fixed_gait not in GAITS:
            raise ValueError(f"Expected a gait in {GAITS}")
        if not 0 < self.transition_steps < self.gait_steps or self.cadence_scale <= 0:
            raise ValueError("Require positive cadence and a transition shorter than the gait interval")

    @override
    def _initialize(self, scene):
        bound = super()._initialize(scene)
        bound._patterns = scene.entities[self.entity].default_position.new_tensor(PATTERNS)
        bound._patterns[:, 4] *= self.cadence_scale
        bound._limits = bound._patterns.new_tensor(self.forward_limits).clamp_max(self.vx[1])
        bound._dt = scene.control_dt
        return bound

    @property
    @override
    def replay_fields(self):
        return (*super().replay_fields, "gait_rng", "gait_id", "previous_gait", "cycle",
                "leg_phase", "cadence_duty", "sampled_twist")

    @override
    def initial_state(self, num_envs, action_dim, device):
        state = super().initial_state(num_envs, action_dim, device)
        state["sampled_twist"] = state["velocity_command"].clone()
        state["gait_rng"] = (state["command_rng"] * 16807 + 7771) % 2147483646 + 1
        for key in ("gait_id", "previous_gait"):
            state[key] = torch.zeros_like(state["command_rng"])
        for key, size in (("cycle", 1), ("leg_phase", 4), ("cadence_duty", 2)):
            state[key] = torch.zeros(num_envs, size, device=device)
        return state

    @override
    def prepare_reset(self, mdp_state, ids):
        state, poses = super().prepare_reset(mdp_state, ids)
        sample, rng = self._uniform(state["gait_rng"][ids], 2, torch.float32)
        gait = (sample[:, :1] * len(GAITS)).long()
        if self.fixed_gait is not None:
            gait.fill_(GAITS.index(self.fixed_gait))
        pattern = self._patterns[gait[:, 0]]
        state["gait_rng"][ids] = rng
        state["previous_gait"][ids] = gait
        state["gait_id"][ids] = gait
        state["cycle"][ids] = sample[:, 1:]
        state["leg_phase"][ids] = (sample[:, 1:] - pattern[:, :4]) % 1
        state["cadence_duty"][ids] = pattern[:, 4:]
        raw = state["velocity_command"][ids]
        state["sampled_twist"][ids] = raw
        state["velocity_command"][ids] = self._directional_twist(raw, self._limits[gait])
        return state, poses

    def _directional_twist(self, raw, limit):
        """Preserve the sampled speed percentile when crossing between gaits."""
        low, high = self.vx
        if low == high:
            return raw
        fraction = (raw[..., :1] - low) / (high - low)
        forward = low + fraction * (limit - low)
        # Leave slow and reverse commands alone. Fast running is mostly straight.
        scale = (1.1 / forward.clamp_min(1.1))
        return torch.cat((forward, raw[..., 1:] * scale), dim=-1)

    @override
    def _advance_task_state(self, physical_state, state):
        command = state["velocity_command"]
        state["velocity_command"] = state["sampled_twist"]
        super()._advance_task_state(physical_state, state)
        state["sampled_twist"] = state["velocity_command"]
        step = state["episode_step"] % self.gait_steps
        old = state["gait_id"]
        if self.fixed_gait is None:
            sample, rng = self._uniform(state["gait_rng"], 1, torch.float32)
            new = (old + 1 + (sample * (len(GAITS) - 1)).long()) % len(GAITS)
            state["gait_rng"] = torch.where(step == 0, rng, state["gait_rng"])
            state["previous_gait"] = torch.where(step == 0, old, state["previous_gait"])
            state["gait_id"] = torch.where(step == 0, new, old)
        start = self._patterns[state["previous_gait"][:, 0]]
        end = self._patterns[state["gait_id"][:, 0]]
        t = (step / self.transition_steps).clamp_max(1)
        blend = t.square() * (3 - 2 * t)
        delta = end[:, :4] - start[:, :4]
        offsets = start[:, :4] + blend * (delta - delta.round())
        state["cadence_duty"] = torch.lerp(start[:, 4:], end[:, 4:], blend)
        state["cycle"] = (state["cycle"] + self._dt * state["cadence_duty"][:, :1]) % 1
        state["leg_phase"] = (state["cycle"] - offsets) % 1
        limit = torch.lerp(self._limits[state["previous_gait"]], self._limits[state["gait_id"]], blend)
        state["velocity_command"] = self._directional_twist(state["sampled_twist"], limit)
        return {"velocity_command": command}
