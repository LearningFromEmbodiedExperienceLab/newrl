"""Configurable encoders for spatial observation groups, fused with vector inputs.

Spatial groups ([C, H, W] grids or images, typically named "extero") are
normalized per channel, encoded with the selected architecture, and concatenated after the
normalized vector observation (late fusion). Learners keep their MLP trunks and
feed them the fused features.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import nn

from newrl.core.learners import EncoderConfig
from newrl.utils.config import cs

from .normalization import EmpiricalNormalization

if TYPE_CHECKING:
    from newrl.core.env import StatefulEnvironment
    from newrl.core.mdp import MDP
    from newrl.utils.symmetry import SymmetryTransform


@torch.compile(fullgraph=True, options={"triton.cudagraphs": False})
def _normalize_spatial(
    values: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, count: torch.Tensor,
) -> torch.Tensor:
    values = values.float()
    return torch.where(count == 0, values, (values - mean) / std).to(torch.bfloat16)


def spatial_shapes(mdp: "MDP", keys: Iterable[str]) -> dict[str, torch.Size]:
    """Shapes of the listed spatial groups that the task defines, in order.

    Listed groups the task does not define are skipped: most tasks have no
    exteroception. A listed group that exists but is not spatial raises.
    """
    shapes = {}
    for name in keys:
        group = mdp.observations.get(name)
        if group is None:
            continue
        if not group.spatial:
            raise ValueError(
                f"Extero group {name!r} is a vector group; list it in the learner's *_obs_keys"
            )
        shapes[name] = group.shape
    return shapes


@dataclass
class ConvEncoderConfig:
    channels: tuple[int, ...] = (16, 32, 32)
    features: int = 64
    strides: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.features < 1 or not self.channels or min(self.channels) < 1:
            raise ValueError("Encoder features and channels must be positive")

        if self.strides is not None and (len(self.strides) != len(self.channels) or min(self.strides) < 1):
            raise ValueError("Choose one positive stride per convolution")

    def build(
        self, shape: torch.Size, *, vector_dim: int, group: str,
        obs_keys: tuple[str, ...], env: "StatefulEnvironment | None",
    ) -> nn.Module:
        return ConvEncoder(shape, self.channels, self.features, self.strides)


for group in ("policy_encoder", "critic_encoder"):
    cs.store("cnn", ConvEncoderConfig(), group=group)


def default_encoders() -> dict[str, EncoderConfig]:
    return {
        "extero": ConvEncoderConfig((16, 32), 128, strides=(2, 2)),
        "depth": ConvEncoderConfig((16, 32), 64, strides=(2, 2)),
    }


class ConvEncoder(nn.Module):
    """Strided 3x3 convolutions, then a projection to ``features`` with LayerNorm.

    By default the first convolution keeps the resolution; each later one halves it. The
    projection is marked ``_non_muon`` like other input layers.
    """

    def __init__(self, shape: torch.Size, channels: tuple[int, ...], features: int,
                 strides: tuple[int, ...] | None = None) -> None:
        super().__init__()
        if len(shape) != 3 or not channels or min(channels) < 1 or features < 1:
            raise ValueError("ConvEncoder needs a [C, H, W] shape and positive channels and features")
        layers: list[nn.Module] = []
        in_channels = shape[0]
        strides = strides or (1,) + (2,) * (len(channels) - 1)
        for out_channels, stride in zip(channels, strides, strict=True):
            layers += [nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
                       nn.ELU()]
            in_channels = out_channels
        self.convs = nn.Sequential(*layers)
        with torch.no_grad():
            width = self.convs(torch.zeros(1, *shape)).numel()
        self.projection = nn.Linear(width, features)
        self.projection.weight._non_muon = True
        self.norm = nn.LayerNorm(features)

    @override
    def forward(self, values: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
        return F.elu(self.norm(self.projection(self.convs(values).flatten(1))))


class ExteroEncoder(nn.Module):
    """Per-channel normalization and an encoder for each spatial group, fused with a vector.

    ``fuse`` reads frozen statistics; call ``update`` explicitly. Spatial inputs
    may use compact dtypes (FP16, uint8). CUDA normalization computes in FP32
    and writes BF16 directly; the encoder uses BF16 autocast. With no
    groups, ``fuse`` returns the vector unchanged and ``width`` is zero.
    """

    def __init__(
        self,
        shapes: Mapping[str, torch.Size],
        configs: Mapping[str, EncoderConfig],
        *,
        vector_dim: int,
        obs_keys: tuple[str, ...] = (),
        env: "StatefulEnvironment | None" = None,
    ) -> None:
        super().__init__()
        self.names = tuple(shapes)
        self.norms = nn.ModuleDict({
            name: EmpiricalNormalization(shape, stats_shape=(shape[0], 1, 1))
            for name, shape in shapes.items()
        })
        self.encoders = nn.ModuleDict({
            name: configs[name].build(shape, vector_dim=vector_dim, group=name, obs_keys=obs_keys, env=env)
            for name, shape in shapes.items()
        })
        self.width = sum(configs[name].features for name in self.names)

    def fuse(
        self,
        vector: torch.Tensor,
        spatial: TensorDict | None,
        mirrors: Mapping[str, "SymmetryTransform"] | None = None,
    ) -> torch.Tensor:
        """Concatenate ``vector`` with each group's features: [*batch, D + width].

        Reflect raw coordinates before subtracting the channel means.
        """
        if not self.names:
            return vector
        batch = vector.shape[:-1]
        parts = [vector]
        for name in self.names:
            raw = spatial[name]
            if mirrors is not None:
                raw = mirrors[name](raw)
            norm = self.norms[name]
            if raw.is_cuda:
                mean, std = norm.mean_std()
                values = _normalize_spatial(raw, mean, std, norm.count)
            else:
                values = norm.normalize(raw.float())
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=raw.is_cuda, cache_enabled=False):
                grid = values.reshape(-1, *values.shape[-3:])
                features = self.encoders[name](grid, vector.reshape(grid.shape[0], vector.shape[-1]))
            parts.append(features.float().reshape(*batch, -1))
        return torch.cat(parts, dim=-1)

    @torch.no_grad()
    def update(self, spatial: TensorDict, *, distributed: bool = False) -> None:
        """Record per-channel statistics from raw spatial observations."""
        for name in self.names:
            self.norms[name].update(spatial[name], distributed=distributed)
