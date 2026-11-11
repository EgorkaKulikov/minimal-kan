"""Former external reference: cubic B-spline KAN (efficient-kan type) -- thin wrappers over
``minimal_kan.baselines`` (deprecated; docs/migration/baselines.md).

Same signatures, defaults, random draws and values as before: Cox-de Boor recursion on a uniform
extended grid, input clamped to [a, b] (running clamped fraction), coefficients ~ N(0, sigma_c^2),
base branch silu of the clamped input with the Xavier bound. Per edge: G + k coefficients.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from minimal_kan.baselines import bspline as _bs
from minimal_kan.baselines import layers as _L

__all__ = ["BSplineBasis", "BSplineKANLayer", "BSplineKAN"]


class BSplineBasis(_bs.BSplineBasis):
    """B-splines of order k on a uniform extended grid (Cox-de Boor); n_basis = G + k."""

    def __init__(self, grid_size: int = 5, order: int = 3,
                 a: float = -1.0, b: float = 1.0,
                 dtype: torch.dtype = torch.float64):
        super().__init__(grid_size, order, a, b, clamp=True, dtype=dtype)


class BSplineKANLayer(_L.EdgeKANLayer):
    """phi_{q,p}(x) = w_b silu(clamp(x)) + sum_i c_{q,p,i} B_i(x)."""

    def __init__(self, n_in: int, n_out: int,
                 grid_size: int = 5, order: int = 3,
                 a: float = -1.0, b: float = 1.0,
                 use_base: bool = True, sigma_c: float = 0.1,
                 dtype: torch.dtype = torch.float64,
                 basis: Optional[BSplineBasis] = None):
        bs = basis if basis is not None else BSplineBasis(grid_size, order, a, b, dtype)
        super().__init__(n_in, n_out, bs, init="normal", init_std=float(sigma_c),
                         base="silu_clamped" if use_base else None, base_bound="xavier",
                         dtype=dtype)
        self.use_base, self.sigma_c = bool(use_base), float(sigma_c)
        self.a, self.b = float(a), float(b)


class _BaselineCfgShim:
    """BasisConfig-like description for the common training harness."""

    def __init__(self, grid_size: int, order: int, a: float, b: float, dtype: torch.dtype):
        self.family = f"Bspline-k{order}"
        self.grid_size, self.order = grid_size, order
        self.a, self.b, self.dtype = a, b, dtype

    def describe(self) -> str:
        return (f"external baseline: cubic B-spline G={self.grid_size} "
                f"k={self.order} [{self.a:g},{self.b:g}] n_basis="
                f"{self.grid_size + self.order}")


class BSplineKAN(_L.EdgeKAN):
    """Multi-layer B-spline KAN (interface of MinimalSplineKAN); per edge G + k coefficients."""

    def __init__(self, widths: Sequence[int],
                 grid_size: int = 5, order: int = 3,
                 a: float = -1.0, b: float = 1.0,
                 use_base: bool = True, sigma_c: float = 0.1,
                 dtype: torch.dtype = torch.float64,
                 share_basis: bool = True):
        widths = list(widths)
        if len(widths) < 2:
            raise ValueError(f"widths must have >= 2 entries, got {widths}")
        shared = BSplineBasis(grid_size, order, a, b, dtype) if share_basis else None
        layers = [BSplineKANLayer(widths[i], widths[i + 1], grid_size, order, a, b,
                                  use_base=use_base, sigma_c=sigma_c, dtype=dtype, basis=shared)
                  for i in range(len(widths) - 1)]
        super().__init__(layers, _BaselineCfgShim(grid_size, order, a, b, dtype), widths)
        self.grid_size, self.order = int(grid_size), int(order)
        self.use_base, self.share_basis = bool(use_base), bool(share_basis)

    def extra_repr(self) -> str:
        return (f"widths={self.widths}, G={self.grid_size}, k={self.order}, "
                f"use_base={self.use_base}, params={self.n_trainable()}")
