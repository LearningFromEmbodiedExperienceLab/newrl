"""MLP, residual trunks, and diagonal Gaussian policy.

Linear layers use explicit input sizes. The first hidden linear and the actor
mean are marked ``_non_muon`` so a later Muon optimizer can leave them on AdamW.
"""

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import override, Literal

import torch
import torch.nn as nn

BodyArchitecture = Literal["mlp", "residual", "swiglu"]
ResidualNorm = Literal["rms", "layer"]
BODY_ARCHITECTURES = ("mlp", "residual", "swiglu")
RESIDUAL_NORMS = ("rms", "layer")


@contextmanager
def hold_out_net(*modules: nn.Module) -> Iterator[None]:
    """Temporarily freeze parameters while preserving gradients through inputs."""
    parameters = {id(p): p for module in modules for p in module.parameters()}
    states = [(parameter, parameter.requires_grad) for parameter in parameters.values()]
    try:
        for parameter, _ in states:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, requires_grad in states:
            parameter.requires_grad_(requires_grad)


class MLP(nn.Module):
    """Feedforward stack with optional layer normalization around the activation.

    ``num_units`` includes the input size and the width of the last hidden
    layer. A task head, such as the action mean, sits outside this module.
    """

    def __init__(
        self,
        num_units: tuple[int, ...] | list[int],
        activation: type[nn.Module] = nn.Mish,
        layer_norm: str | None = "pre",
        *,
        first_non_muon: bool = False,
    ) -> None:
        super().__init__()
        if len(num_units) < 2:
            raise ValueError("num_units must contain an input size and one layer")
        if layer_norm not in ("pre", "post", None):
            raise ValueError("layer_norm must be 'pre', 'post', or None")
        layers: list[nn.Module] = []
        for index in range(len(num_units) - 1):
            linear = nn.Linear(num_units[index], num_units[index + 1])
            if first_non_muon and index == 0:
                linear.weight._non_muon = True
            layers.append(linear)
            if layer_norm == "pre":
                layers.append(nn.LayerNorm(num_units[index + 1]))
            layers.append(activation())
            if layer_norm == "post":
                layers.append(nn.LayerNorm(num_units[index + 1]))
        self.layers = nn.Sequential(*layers)

    @override
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)

    def orth(self, gain: float = 1.0) -> "MLP":
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain)
                nn.init.zeros_(module.bias)
        return self


def _norm(kind: ResidualNorm, width: int) -> nn.Module:
    if kind == "rms":
        return nn.RMSNorm(width)
    if kind == "layer":
        return nn.LayerNorm(width)
    raise ValueError(f"Unknown residual norm {kind!r}")


class ResidualBlock(nn.Module):
    """Pre-norm residual block: x + SiLU(W2 SiLU(W1 norm(x)))."""

    def __init__(self, width: int, norm: ResidualNorm = "rms") -> None:
        super().__init__()
        self.norm = _norm(norm, width)
        self.layers = nn.Sequential(nn.Linear(width, width), nn.SiLU(),
                                    nn.Linear(width, width), nn.SiLU())

    @override
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.layers(self.norm(values))


class BottleneckBlock(nn.Module):
    """Pre-norm residual block with an inner width and a linear output, optionally gated.

    ``gated`` is SwiGLU: one packed projection gives the SiLU gate and the value it multiplies.
    """

    def __init__(self, width: int, inner: int, norm: ResidualNorm | None, *, gated: bool,
                 activation: type[nn.Module] = nn.SiLU) -> None:
        super().__init__()
        self.norm = nn.Identity() if norm is None else _norm(norm, width)
        self.gated = gated
        self.up = nn.Linear(width, inner * (2 if gated else 1))
        self.activation = nn.SiLU() if gated else activation()
        self.down = nn.Linear(inner, width)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up(self.norm(x))
        if self.gated:
            gate, value = h.chunk(2, dim=-1)
            h = self.activation(gate) * value
        else:
            h = self.activation(h)
        return x + self.down(h)


def swiglu_inner(width: int) -> int:
    """Two thirds of ``width``, rounded up to a multiple of 8: the weight count of a ``ResidualBlock``."""
    return -(-2 * width // 24) * 8


class ResidualMLP(nn.Module):
    """Input projection, ``blocks`` residual blocks of equal width, and a final norm.

    Blocks are ``ResidualBlock``, or SwiGLU ``BottleneckBlock`` of about the same size with ``swiglu``.

    Block linears are orthogonally initialized with zero bias, as in AA's SAC
    networks. ``orthogonal_input`` applies the same initialization to the input
    projection (AA's critic); otherwise it keeps the PyTorch default (AA's actor).
    The input projection is marked ``_non_muon``.
    """

    def __init__(self, input_dim: int, width: int, blocks: int, *,
                 norm: ResidualNorm = "rms", orthogonal_input: bool = True, swiglu: bool = False) -> None:
        super().__init__()
        if min(input_dim, width, blocks) < 1:
            raise ValueError("Residual MLP sizes must be positive")
        self.input = nn.Linear(input_dim, width)
        self.input.weight._non_muon = True
        self.blocks = nn.Sequential(*(
            BottleneckBlock(width, swiglu_inner(width), norm, gated=True) if swiglu else ResidualBlock(width, norm)
            for _ in range(blocks)
        ))
        self.norm = _norm(norm, width)
        for module in self.modules() if orthogonal_input else self.blocks.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight)
                nn.init.zeros_(module.bias)

    @override
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.norm(self.blocks(self.input(values)))


def build_body(input_dim: int, hidden: tuple[int, ...], architecture: BodyArchitecture, *,
               residual_norm: ResidualNorm = "rms", orthogonal_input: bool = True) -> nn.Module:
    """Hidden trunk without a head: a SiLU ``MLP`` or a ``ResidualMLP``.

    For ``residual`` and ``swiglu``, ``hidden`` gives one equal width per block, e.g.
    ``(384, 384)`` is two blocks of width 384. ``orthogonal_input`` applies only to them.
    """
    if architecture in ("residual", "swiglu"):
        if len(set(hidden)) != 1:
            raise ValueError("Residual hidden widths must be equal")
        return ResidualMLP(input_dim, hidden[0], len(hidden), norm=residual_norm,
                           orthogonal_input=orthogonal_input, swiglu=architecture == "swiglu")
    if architecture == "mlp":
        return MLP((input_dim, *hidden), activation=nn.SiLU, first_non_muon=True)
    raise ValueError(f"Unknown body architecture {architecture!r}")


def floored_log_std(raw: torch.Tensor, min_std: float, init_std: float) -> torch.Tensor:
    """Log std with a smooth floor at ``min_std``, equal to ``log(init_std)`` at ``raw = 0``.

    Above the floor the map is nearly the identity in log space, so the std keeps
    a live gradient wherever it starts, including at the ``max_std`` ceiling that
    ``std_ceiling_penalty`` enforces softly. A saturating map such as tanh can only
    approach its upper bound with a vanishing gradient.
    """
    span = math.log(init_std / min_std)
    offset = span + math.log(-math.expm1(-span))  # softplus^-1(span)
    return math.log(min_std) + nn.functional.softplus(raw.float() + offset)


class GaussianActor(nn.Module):
    """Mean and state-dependent std of an unsquashed diagonal Gaussian policy."""

    def __init__(self, obs_dim: int, action_dim: int, hidden: tuple[int, ...],
                 architecture: BodyArchitecture = "mlp", residual_norm: ResidualNorm = "rms", *,
                 min_std: float, init_std: float) -> None:
        super().__init__()
        self.min_std, self.init_std = min_std, init_std
        # AA's actor input projection keeps the default initialization.
        self.body = build_body(obs_dim, hidden, architecture, residual_norm=residual_norm, orthogonal_input=False)
        self.head = nn.Linear(hidden[-1], 2 * action_dim)
        self.head.weight._non_muon = True
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @override
    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, raw = self.head(self.body(obs)).chunk(2, dim=-1)
        return mean, floored_log_std(raw, self.min_std, self.init_std).exp().to(mean.dtype)

    def distribution(self, obs: torch.Tensor) -> torch.distributions.Normal:
        mean, std = self(obs)
        return torch.distributions.Normal(mean, std, validate_args=False)


def clip_to_median_norm(gradient: torch.Tensor, multiple: float) -> torch.Tensor:
    """Cap each row's norm at a multiple of the median over rows with nonzero gradient.

    Non-finite rows stay non-finite so the optimizer's gradient check still reports them.
    """
    norm = gradient.norm(dim=-1, keepdim=True)
    median = torch.where(norm > 0, norm, torch.nan).nanmedian()
    # Zero rows, and the undefined median when every row is zero, leave the gradient unchanged.
    return gradient * torch.where(norm > multiple * median, multiple * median / norm, 1.)


def std_ceiling_penalty(std: torch.Tensor, max_std: float) -> torch.Tensor:
    """Quadratic wall on log std above ``max_std``, summed per sample to ``[batch, 1]``.

    Its slope matches the entropy bonus's constant push of ``alpha * entropy_scale``
    per dimension at an excess of half that, so the std overshoots the ceiling by
    well under one percent at typical temperatures.
    """
    return (std.log() - math.log(max_std)).clamp_min(0).square().sum(-1, keepdim=True)


def _bounded_std_raw(min_std: float, max_std: float) -> float:
    """Initialize the unconstrained std near 1 while keeping a sigmoid gradient."""
    margin = 0.25 * (max_std - min_std)
    target = min(max(min(1.0, max_std), min_std + margin), max_std - margin)
    unit = (target - min_std) / (max_std - min_std)
    return math.log(unit / (1.0 - unit))


@dataclass
class PPOBackbone:
    """Equal consecutive widths form residual blocks. Width changes use dense projections."""

    kind: Literal["mlp", "residual", "swiglu"] = "mlp"
    inner: int = 256
    norm: ResidualNorm | None = "layer"

    def build(self, input_dim: int, hidden: tuple[int, ...], activation: type[nn.Module]) -> nn.Module:
        if self.kind == "mlp":
            return MLP((input_dim, *hidden), activation, first_non_muon=True).orth()
        if self.kind not in ("residual", "swiglu") or self.inner < 1:
            raise ValueError("Expected residual or swiglu with positive inner width")
        if not any(a == b for a, b in zip(hidden, hidden[1:])):
            raise ValueError("Residual backbones require at least two consecutive equal widths")
        layers = []
        for i, width in enumerate(hidden):
            if i and width == input_dim:
                layers.append(BottleneckBlock(width, self.inner, self.norm, gated=self.kind == "swiglu",
                                              activation=activation))
            else:
                projection = nn.Linear(input_dim, width)
                if not i:
                    projection.weight._non_muon = True
                layers.append(projection)
                if i:
                    layers.extend([nn.LayerNorm(width), activation()])
            input_dim = width
        if hidden[-1] == hidden[-2] and self.norm is not None:
            layers.append(_norm(self.norm, hidden[-1]))
        model = nn.Sequential(*layers)
        for module in model.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight)
                nn.init.zeros_(module.bias)
        return model


def _backbone_features(backbone: nn.Module, observation: torch.Tensor, bf16: bool) -> torch.Tensor:
    """Run a trunk, optionally in BF16 on CUDA, and return FP32 features for the output layer."""
    if not (bf16 and observation.is_cuda):
        return backbone(observation)
    # Weight casts must not outlive this call: CUDA graph capture replays them.
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        return backbone(observation).float()


class NormalActor(nn.Module):
    """Diagonal Gaussian policy with a state-independent bounded std."""

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        hidden: tuple[int, ...] = (256, 256, 256),
        activation: type[nn.Module] = nn.Mish,
        *,
        backbone: PPOBackbone | None = None,
        min_std: float = 1e-2,
        max_std: float = 1.0,
        bf16: bool = False,
    ) -> None:
        super().__init__()
        self.bf16 = bf16
        if action_dim < 1:
            raise ValueError("action_dim must be positive")
        if not 0.0 < min_std < max_std:
            raise ValueError("std bounds must satisfy 0 < min_std < max_std")
        self.min_std = min_std
        self.max_std = max_std
        self.backbone = (backbone or PPOBackbone()).build(input_dim, hidden, activation)
        self.mean = nn.Linear(hidden[-1], action_dim)
        self.mean.weight._non_muon = True
        nn.init.orthogonal_(self.mean.weight, 0.01)
        nn.init.zeros_(self.mean.bias)
        self.std_raw = nn.Parameter(
            torch.full((action_dim,), _bounded_std_raw(min_std, max_std))
        )
        self.std_raw._non_muon = True

    def scale(self) -> torch.Tensor:
        unit = torch.sigmoid(self.std_raw)
        return self.min_std + (self.max_std - self.min_std) * unit

    def distribution(self, observation: torch.Tensor) -> torch.distributions.Normal:
        loc = self.mean(_backbone_features(self.backbone, observation, self.bf16))
        # The scale is positive by construction. Tensor validation syncs on CUDA.
        return torch.distributions.Normal(loc, self.scale(), validate_args=False)

    def log_prob(self, observation: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.distribution(observation).log_prob(action).sum(-1, keepdim=True)

    def entropy(self, observation: torch.Tensor) -> torch.Tensor:
        return self.distribution(observation).entropy().sum(-1, keepdim=True)


class Value(nn.Module):
    """Scalar state value. The output linear is excluded from Muon."""

    def __init__(
        self,
        input_dim: int,
        hidden: tuple[int, ...] = (512, 256, 256),
        activation: type[nn.Module] = nn.Mish,
        *,
        backbone: PPOBackbone | None = None,
        bf16: bool = False,
    ) -> None:
        super().__init__()
        self.bf16 = bf16
        self.backbone = (backbone or PPOBackbone()).build(input_dim, hidden, activation)
        self.head = nn.Linear(hidden[-1], 1)
        self.head.weight._non_muon = True
        nn.init.orthogonal_(self.head.weight, 1.0)
        nn.init.zeros_(self.head.bias)

    @override
    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.head(_backbone_features(self.backbone, observation, self.bf16))
