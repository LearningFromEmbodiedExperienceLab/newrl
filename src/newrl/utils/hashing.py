"""Counter-based random numbers: values are pure functions of their inputs, with no RNG state."""

import torch

_MASK32 = 0xFFFFFFFF


def mix32(x: torch.Tensor) -> torch.Tensor:
    """Avalanche 32-bit values held in int64 tensors."""
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & _MASK32
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & _MASK32
    return x ^ (x >> 16)


def hashed_normal(key: torch.Tensor, step: torch.Tensor, stream: int, channels: torch.Tensor) -> torch.Tensor:
    """Standard normal samples determined by (key, step, stream, channel), without RNG state.

    ``key`` and ``step`` are int64 ``[*batch, 1]``; ``channels`` holds integer
    channel ids ``[C]``. The result is ``[*batch, C]`` and repeats exactly for
    equal inputs, so replayed or branched states see identical noise.
    """
    h = mix32((key + 0x9E3779B9 * (stream + 1)) & _MASK32)
    h = mix32((h ^ (step & _MASK32)) & _MASK32)
    h = mix32((h + 0x85EBCA6B * (channels + 1)) & _MASK32)
    uniform = (h.to(torch.float64) + 0.5) / 2.0**32
    return (2.0**0.5 * torch.erfinv(2 * uniform - 1)).to(torch.float32)


def advance_key(key: torch.Tensor) -> torch.Tensor:
    """Next per-world key in a stream, e.g. once per episode."""
    return mix32((key + 0x632BE5AB) & _MASK32)


def initial_keys(seed: int, worlds: int, device: torch.device) -> torch.Tensor:
    """Distinct per-world keys ``[worlds, 1]`` from one seed."""
    ids = torch.arange(worlds, device=device, dtype=torch.long).unsqueeze(-1)
    return mix32((mix32(torch.full_like(ids, seed & _MASK32)) + 0x9E3779B9 * (ids + 1)) & _MASK32)
