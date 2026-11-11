"""Thin wrappers around pykan ``KANLayer`` and efficient-kan ``KANLinear`` (extra ``bench``).

The libraries are imported lazily, only when a wrapper is built.

pykan: layers of ``kan.KANLayer`` stacked directly (the MultKAN node affine and symbolic branches
are not used; grid update is never called). Trainable per edge: coef (num + k), scale_sp,
scale_base (base branch only).
efficient-kan: ``efficient_kan.KANLinear`` stacked; trainable per edge: spline_weight (G + k),
spline_scaler, base_weight (base branch only).
"No base branch" = base weight set to zero and frozen.
The caller must set ``torch.set_default_dtype(torch.float64)`` before building.
"""
from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn

__all__ = ["PykanNet", "EffKANNet"]


def _zero(x):
    return torch.zeros_like(x)


class PykanNet(nn.Module):
    def __init__(self, widths: Sequence[int], num: int, k: int = 3,
                 grid_range=(-1.0, 1.0), base: bool = True):
        super().__init__()
        from kan.KANLayer import KANLayer
        layers = []
        for i in range(len(widths) - 1):
            lay = KANLayer(in_dim=widths[i], out_dim=widths[i + 1], num=num, k=k,
                           grid_range=list(grid_range),
                           base_fun=torch.nn.SiLU() if base else _zero,
                           sb_trainable=bool(base), save_plot_data=False)
            if not base:
                with torch.no_grad():
                    lay.scale_base.zero_()
            layers.append(lay)
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for lay in self.layers:
            x = lay(x)[0]
        return x


class EffKANNet(nn.Module):
    def __init__(self, widths: Sequence[int], grid_size: int, spline_order: int = 3,
                 grid_range=(-1.0, 1.0), base: bool = True):
        super().__init__()
        from efficient_kan import KANLinear
        layers: List[nn.Module] = []
        for i in range(len(widths) - 1):
            lay = KANLinear(widths[i], widths[i + 1], grid_size=grid_size,
                            spline_order=spline_order, grid_range=list(grid_range))
            if not base:
                with torch.no_grad():
                    lay.base_weight.zero_()
                lay.base_weight.requires_grad_(False)
            layers.append(lay)
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for lay in self.layers:
            x = lay(x)
        return x
