"""Former kan2 KAN layers -- thin wrappers over ``minimal_kan.nn`` (deprecated, use nn.KANLayer/nn.KAN).

``KANLayer2(n_in, n_out, edges, residual)`` is ``nn.KANLayer`` with the former kan2 options
(docs/migration/nn.md): base term silu of the raw input (no clamp) when ``residual``, its weight
drawn N(0, sigma^2), coefficients drawn per edge group. The former attribute names ``w`` and
``residual`` and the signatures ``reset_parameters(generator, scale)`` and
``init_from_function(fn, zero_residual)`` are kept.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from minimal_kan.nn.edge_spec import EdgeSpec
from minimal_kan.nn.init import InitConfig
from minimal_kan.nn.layer import KANLayer

__all__ = ["EdgeSpec", "KANLayer2", "KAN2"]


class _SiLU(nn.SiLU):
    """x * sigmoid(x) exactly as the former kan2 code computed it (bitwise-equal outputs)."""

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(x)


class KANLayer2(KANLayer):
    def __init__(self, n_in: int, n_out: int, edges, residual: bool = False):
        self.residual = bool(residual)
        super().__init__(n_in, n_out, edges, base=_SiLU() if residual else None,
                         base_clamp=False, base_init="normal",
                         init=InitConfig(scheme="coef", sigma=0.1, layout="group"))

    @property
    def w(self):
        """Former name of the base weights (``w_base``)."""
        return self.w_base

    @torch.no_grad()
    def reset_parameters(self, generator=None, scale: float = 0.1):
        """N(0, scale^2) for c / v and the residual w (shape parameters untouched)."""
        self.init = InitConfig(scheme="coef", sigma=float(scale), layout="group")
        super().reset_parameters(generator)

    @torch.no_grad()
    def init_from_function(self, fn, zero_residual: bool = True):
        super().init_from_function(fn, zero_base=zero_residual)

    def extra_repr(self) -> str:
        return (f"n_in={self.n_in}, n_out={self.n_out}, bases={len(self.bases)}, "
                f"groups={len(self._meta)}, residual={self.residual}")


class KAN2(nn.Module):
    """Stack of KANLayer2; no normalisation between layers (grid of layer l+1 is set by
    its EdgeSpec). edges_per_layer: EdgeSpec (all layers) or sequence of len(widths)-1
    items, item l passed to layer l as `edges`. residual: bool or per-layer sequence."""

    def __init__(self, widths, edges_per_layer, residual=False):
        super().__init__()
        L = len(widths) - 1
        if L < 1:
            raise ValueError("widths: at least two entries")
        E = [edges_per_layer] * L if isinstance(edges_per_layer, EdgeSpec) else list(edges_per_layer)
        R = [residual] * L if isinstance(residual, bool) else list(residual)
        if len(E) != L or len(R) != L:
            raise ValueError("edges_per_layer / residual: one item per layer")
        self.widths = list(widths)
        self.layers = nn.ModuleList(KANLayer2(widths[i], widths[i + 1], E[i], R[i])
                                    for i in range(L))

    def forward(self, z: Tensor) -> Tensor:
        for layer in self.layers:
            z = layer(z)
        return z

    def reset_parameters(self, generator=None, scale: float = 0.1):
        for layer in self.layers:
            layer.reset_parameters(generator, scale)

    def n_trainable(self) -> int:
        return sum(P.numel() for P in self.parameters() if P.requires_grad)
