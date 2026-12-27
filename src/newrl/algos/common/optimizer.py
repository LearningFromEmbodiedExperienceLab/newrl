"""Optimizers with an optional Muon update for hidden weight matrices."""

from collections import defaultdict
import math
from typing import override, Any

import torch
from torch import nn
from torch.optim import Optimizer

_COMPILED_NS = None


def _newton_schulz_bmm(
    grad: torch.Tensor,
    steps: int,
    a: float,
    b: float,
    c: float,
    eps: float,
) -> torch.Tensor:
    x = grad.bfloat16()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.transpose(-2, -1)
    # A norm over both matrix dimensions compiles to a Triton reduction several times slower.
    x = x / (x.flatten(1).norm(dim=1).view(-1, 1, 1) + eps)
    for _ in range(steps):
        a_mat = torch.bmm(x, x.transpose(-2, -1))
        b_mat = b * a_mat + c * torch.bmm(a_mat, a_mat)
        x = a * x + torch.bmm(b_mat, x)
    if tall:
        x = x.transpose(-2, -1)
    return x


def _compiled_newton_schulz():
    global _COMPILED_NS
    if _COMPILED_NS is None:
        _COMPILED_NS = torch.compile(
            _newton_schulz_bmm, dynamic=True, options={"triton.cudagraphs": False},
        )
    return _COMPILED_NS


class BatchedMuon(Optimizer):
    """CUDA Muon that batches same-shape matrices through one bmm Newton-Schulz pass.

    Shares ``torch.optim.Muon``'s state layout (``momentum_buffer``) and defaults so
    checkpoints remain interchangeable between CPU and CUDA.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = (3.4445, -4.775, 2.0315),
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: str | None = "match_rms_adamw",
    ) -> None:
        if adjust_lr_fn not in (None, "original", "match_rms_adamw"):
            raise ValueError(f"Unknown Muon adjust_lr_fn {adjust_lr_fn!r}")
        defaults = dict(
            lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov,
            ns_coefficients=ns_coefficients, eps=eps, ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    @override
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        ns_fn = _compiled_newton_schulz()
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            a, b, c = group["ns_coefficients"]
            eps = group["eps"]
            steps = group["ns_steps"]
            adjust_lr_fn = group["adjust_lr_fn"]
            by_shape: dict[torch.Size, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = defaultdict(list)
            for param in group["params"]:
                if param.grad is None:
                    continue
                state = self.state[param]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(param)
                    state["momentum_buffer"] = buf
                by_shape[param.shape].append((param, param.grad, buf))
            for (rows, cols), items in by_shape.items():
                params, grads, bufs = (list(seq) for seq in zip(*items, strict=True))
                torch._foreach_lerp_(bufs, grads, 1.0 - momentum)
                updates = torch._foreach_lerp(grads, bufs, momentum) if nesterov else bufs
                orth = ns_fn(torch.stack(updates, dim=0), steps, a, b, c, eps)
                if adjust_lr_fn == "match_rms_adamw":
                    adjusted_lr = lr * 0.2 * math.sqrt(max(rows, cols))
                elif adjust_lr_fn == "original":
                    adjusted_lr = lr * math.sqrt(max(1.0, rows / cols))
                else:
                    adjusted_lr = lr
                if wd != 0.0:
                    torch._foreach_mul_(params, 1.0 - lr * wd)
                torch._foreach_add_(params, orth.to(params[0].dtype).unbind(0), alpha=-adjusted_lr)
        return loss


class MuonAdamW:
    """Step the two disjoint parameter sets together."""

    def __init__(self, adamw: Optimizer, muon: Optimizer) -> None:
        self.adamw = adamw
        self.muon = muon

    @property
    def optimizers(self) -> tuple[Optimizer, Optimizer]:
        return (self.adamw, self.muon)

    @property
    def state(self) -> dict[torch.Tensor, dict[str, Any]]:
        return {**self.adamw.state, **self.muon.state}

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return [*self.adamw.param_groups, *self.muon.param_groups]

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adamw.zero_grad(set_to_none=set_to_none)
        self.muon.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        self.adamw.step()
        self.muon.step()

    def state_dict(self) -> dict[str, Any]:
        return {"adamw": self.adamw.state_dict(), "muon": self.muon.state_dict()}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        adamw_state, muon_state = state_dict["adamw"], state_dict["muon"]
        self.adamw.load_state_dict(adamw_state)
        self.muon.load_state_dict(muon_state)


def build_optimizer(
    *modules: nn.Module,
    lr: float,
    kind: str = "adamw",
    weight_decay: float | None = None,
    muon_weight_decay: float | None = None,
    adam_betas: tuple[float, float] = (0.9, 0.999),
    capturable: bool = False,
) -> Optimizer | MuonAdamW:
    """Build Adam/AdamW, optionally with Muon on hidden matrices.

    Each module gets its own param groups so a joint actor/critic optimizer can
    retune only the actor. Matrices marked ``_non_muon``, biases, and other
    non-2D tensors stay on Adam or AdamW.

    Omitted decays use the SuperMimic split: Muon 0.1, AdamW 0.01, Adam 0.0.
    Pass both decays to apply one value to the whole optimizer, as PPO does.
    """
    if kind not in ("adam", "adamw", "muon", "muon_adam"):
        raise ValueError(f"Unknown optimizer {kind!r}")
    if not modules:
        raise ValueError("Optimizer requires at least one module")
    use_muon = kind.startswith("muon")
    use_adam = kind in ("adam", "muon_adam")
    if weight_decay is None:
        weight_decay = 0.0 if use_adam else 0.01
    if muon_weight_decay is None:
        muon_weight_decay = 0.1

    adam_groups: list[dict[str, list[nn.Parameter]]] = []
    muon_groups: list[dict[str, list[nn.Parameter]]] = []
    for module in modules:
        matrices, other = [], []
        for parameter in module.parameters():
            if not parameter.requires_grad:
                continue
            if use_muon and parameter.ndim == 2 and not getattr(parameter, "_non_muon", False):
                matrices.append(parameter)
            else:
                other.append(parameter)
        if other:
            adam_groups.append({"params": other})
        if matrices:
            muon_groups.append({"params": matrices})
    if not adam_groups and not muon_groups:
        raise ValueError("Optimizer requires trainable parameters")

    adam_params = [parameter for group in adam_groups for parameter in group["params"]]
    muon_params = [parameter for group in muon_groups for parameter in group["params"]]
    adam_on_cuda = bool(adam_params) and all(parameter.is_cuda for parameter in adam_params)
    muon_on_cuda = bool(muon_params) and all(parameter.is_cuda for parameter in muon_params)
    adam = None
    if adam_groups:
        adam_type = torch.optim.Adam if use_adam else torch.optim.AdamW
        adam = adam_type(
            adam_groups, lr=lr, betas=adam_betas, weight_decay=weight_decay,
            fused=adam_on_cuda, capturable=capturable and adam_on_cuda,
        )
    muon_type = BatchedMuon if muon_on_cuda else torch.optim.Muon
    muon = muon_type(
        muon_groups, lr=lr, weight_decay=muon_weight_decay, adjust_lr_fn="match_rms_adamw",
    ) if muon_groups else None
    if adam is None:
        return muon
    if muon is None:
        return adam
    return MuonAdamW(adam, muon)
