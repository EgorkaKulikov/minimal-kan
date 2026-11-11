"""efficient-kan-compatible ``KANLinear`` with ``regularization_loss`` and ``refine``.

``KANLinear(in_features, out_features, grid_size=5, spline_order=2, ...)`` mirrors the positional
signature of ``efficient_kan.KANLinear``, so a minimal-spline layer replaces it by changing one import.
It is a thin wrapper around :class:`minimal_kan.nn.KANLayer` (one generating space on a uniform grid).

Differences from efficient-kan (documented, not hidden):
* ``spline_order`` must be 2 (minimal splines here are quadratic, C^1, support of three cells).
* ``grid_size`` is the number of intervals n on ``grid_range``; an edge has n + 2 coefficients.
* ``update_grid`` is intentionally not provided (data-driven grid adaptation is a separate factor,
  docs/implementation-notes.md); ``refine`` refines a uniform grid exactly.
* ``family``/``gamma``/``p``/``q`` select the generating space (docs/math.md); 'B' is polynomial.
* scale_base, scale_spline, enable_standalone_scale_spline, grid_eps are accepted for signature
  compatibility only; ``scale_noise`` is the std of the coefficient initialisation.

``refine(new_grid_size)``: for a fixed generating function and nested grids the spline spaces are
nested (Dem'yanovich, Matem. modelirovanie 18(10), 2006, Theorem 4), so every edge function is
represented on the finer grid exactly; the coefficients are found by least squares on a dense sample
and the residual is checked.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from minimal_kan.basis import Hyp, LocalHyp, LocalTrig, Poly

from .edge_spec import EdgeSpec
from .init import InitConfig
from .layer import KANLayer

__all__ = ["KANLinear", "make_generating"]

_REFINE_TOL = 1e-10


def make_generating(family: str, gamma: Optional[float] = None, p: Optional[float] = None,
                    q: Optional[float] = None):
    """Generating function by family name: 'B' polynomial, 'T' (gamma), 'H' (p, q; q defaults to p)."""
    if family == "B":
        return Poly()
    if family == "T":
        if gamma is None:
            raise ValueError("family 'T' needs gamma")
        return LocalTrig(float(gamma))
    if family == "H":
        if p is None:
            raise ValueError("family 'H' needs p (and optionally q >= p)")
        q = p if q is None else q
        return LocalHyp(float(p)) if float(p) == float(q) else Hyp(float(p), float(q))
    raise ValueError(f"family must be 'B', 'T' or 'H', got {family!r}")


class KANLinear(nn.Module):
    """Minimal-spline KAN layer with the constructor signature of ``efficient_kan.KANLinear``."""

    def __init__(self, in_features: int, out_features: int, grid_size: int = 5,
                 spline_order: int = 2, scale_noise: float = 0.1, scale_base: float = 1.0,
                 scale_spline: float = 1.0, enable_standalone_scale_spline: bool = True,
                 base_activation=nn.SiLU, grid_eps: float = 0.02,
                 grid_range: Sequence[float] = (-1, 1), *, family: str = "B",
                 gamma: Optional[float] = None, p: Optional[float] = None,
                 q: Optional[float] = None, use_base: bool = True):
        super().__init__()
        if int(spline_order) != 2:
            raise ValueError(f"minimal splines are quadratic: spline_order must be 2, got {spline_order}")
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.grid_size, self.spline_order = int(grid_size), 2
        self.grid_range = (float(grid_range[0]), float(grid_range[1]))
        self.scale_noise = float(scale_noise)
        self.base_activation = base_activation
        self.use_base = bool(use_base)
        self.family = family
        self.generating = make_generating(family, gamma, p, q)
        self.layer = self._make_layer(self.grid_size)

    def _make_layer(self, n: int) -> KANLayer:
        spec = EdgeSpec(self.generating, n=int(n), a=self.grid_range[0], b=self.grid_range[1])
        return KANLayer(self.in_features, self.out_features, spec,
                        base=self.base_activation() if self.use_base else None,
                        base_clamp=True, base_init="xavier",
                        init=InitConfig(scheme="coef", sigma=self.scale_noise))

    def forward(self, x: Tensor) -> Tensor:
        """x: (..., in_features) -> (..., out_features)."""
        return self.layer(x)

    def regularization_loss(self, regularize_activation: float = 1.0,
                            regularize_entropy: float = 1.0) -> Tensor:
        """L1 + entropy regulariser on the spline coefficients, as in efficient-kan."""
        l1 = self.layer.coefficients().abs().mean(-1)          # (out, in)
        total = l1.sum()
        prob = l1 / total
        entropy = -torch.sum(prob * prob.log())
        return regularize_activation * total + regularize_entropy * entropy

    @torch.no_grad()
    def refine(self, new_grid_size: int, n_sample: Optional[int] = None) -> float:
        """Refine the uniform grid exactly; returns the max residual of the representation.

        ``new_grid_size`` must be a multiple of ``grid_size`` (nested grids); otherwise ValueError.
        """
        n_old, n_new = self.grid_size, int(new_grid_size)
        if n_new < n_old or n_new % n_old != 0:
            raise ValueError(f"grid {n_old} -> {n_new} is not nested: new_grid_size must be a "
                             f"multiple of grid_size={n_old}")
        if n_new == n_old:
            return 0.0
        a, b = self.grid_range
        m = int(n_sample) if n_sample is not None else 8 * (n_new + 2)
        t = torch.linspace(a, b, m, dtype=torch.float64)
        coef = self.layer.coefficients().reshape(-1, n_old + 2)        # (out*in, n_old+2)
        old_vals = self.layer.bases[0].dense(t) @ coef.T               # (m, out*in)
        new_layer = self._make_layer(n_new)
        W = new_layer.bases[0].dense(t)                                # (m, n_new+2)
        sol = torch.linalg.lstsq(W, old_vals).solution                 # (n_new+2, out*in)
        resid = float((W @ sol - old_vals).abs().max())
        if resid > _REFINE_TOL * max(1.0, float(old_vals.abs().max())):
            raise ValueError(f"refinement is not exact (residual {resid:.2e}); "
                             "the generating space or the grid is not nested")
        new_c = sol.T.reshape(self.out_features, self.in_features, n_new + 2)
        for (qq, pp), (g, r) in new_layer._where.items():      # rows of a group are in (p, q) order
            new_layer.params[g][r].copy_(new_c[qq, pp])
        if self.use_base:
            new_layer.w_base.copy_(self.layer.w_base)
        self.layer, self.grid_size = new_layer, n_new
        return resid

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"grid_size={self.grid_size}, spline_order=2, family={self.family}")
