"""efficient-kan-compatible adapter: ``KANLinear`` with ``regularization_loss`` and ``refine``.

``KANLinear(in_features, out_features, grid_size=5, spline_order=2, ...)`` mirrors the constructor
signature of ``efficient_kan.KANLinear`` so that a minimal-spline layer can replace it by changing
one import. Internally it is a thin wrapper around :class:`MinimalSplineKANLayer`.

Differences from efficient-kan (documented, not hidden):

* ``spline_order`` must be 2: minimal splines in this package are quadratic (C^1, support of three
  cells). Any other value raises ``ValueError``.
* ``grid_size`` is the number of grid intervals ``n`` on ``grid_range``; an edge has ``n + 2``
  coefficients (efficient-kan: ``grid_size + spline_order``, the same count).
* ``update_grid`` is intentionally not provided: data-driven grid adaptation is a separate factor
  that would be confounded with the effect of the generating space (docs/implementation-notes.md).
  Use :meth:`KANLinear.refine` for exact refinement of a uniform grid.
* ``family``/``gamma``/``p``/``q`` select the generating space (docs/math.md); the default
  ``family="B"`` is the polynomial (quadratic B-spline) case.

``refine(new_grid_size)`` is exact: for a fixed generating function and nested grids the spline
spaces are nested (Dem'yanovich, Matem. modelirovanie 18(10), 2006, Theorem 4), so every edge
function on the old grid is represented on the new grid without approximation error. The new
coefficients are obtained by least squares on a dense sample and the residual is checked.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from minimal_kan.core.kan_layer import MinimalSplineKANLayer
from minimal_kan.core.minimal_spline_basis import BasisConfig

__all__ = ["KANLinear"]

_REFINE_TOL = 1e-10


class KANLinear(nn.Module):
    """Minimal-spline KAN layer with the constructor signature of ``efficient_kan.KANLinear``."""

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 grid_size: int = 5,
                 spline_order: int = 2,
                 scale_noise: float = 0.1,
                 scale_base: float = 1.0,
                 scale_spline: float = 1.0,
                 enable_standalone_scale_spline: bool = True,
                 base_activation=nn.SiLU,
                 grid_eps: float = 0.02,
                 grid_range: Sequence[float] = (-1, 1),
                 *,
                 family: str = "B",
                 gamma: Optional[float] = None,
                 p: Optional[float] = None,
                 q: Optional[float] = None,
                 use_base: bool = True):
        super().__init__()
        if int(spline_order) != 2:
            raise ValueError(f"minimal splines are quadratic: spline_order must be 2, got {spline_order}")
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.grid_size, self.spline_order = int(grid_size), 2
        self.grid_range = (float(grid_range[0]), float(grid_range[1]))
        # scale_base/scale_spline/enable_standalone_scale_spline/grid_eps are accepted for signature
        # compatibility only; scale_noise is the std of the coefficient initialisation.
        self.scale_noise = float(scale_noise)
        self.base_activation = base_activation
        self._shape = dict(family=family, gamma=gamma, p=p, q=q)
        self.cfg = self._make_cfg(self.grid_size)
        self.layer = MinimalSplineKANLayer(self.in_features, self.out_features, self.cfg,
                                           use_base=bool(use_base), base_fun=base_activation(),
                                           sigma_c=self.scale_noise)

    def _make_cfg(self, n: int) -> BasisConfig:
        s = self._shape
        kw = {k: v for k, v in (("gamma", s["gamma"]), ("p", s["p"]), ("q", s["q"])) if v is not None}
        shift = not (s["family"] == "H" and s["p"] != s["q"])
        return BasisConfig(s["family"], n=int(n), a=self.grid_range[0], b=self.grid_range[1],
                           shift=shift, **kw)

    def forward(self, x: Tensor) -> Tensor:
        """x: (..., in_features) -> (..., out_features)."""
        return self.layer(x)

    def regularization_loss(self, regularize_activation: float = 1.0,
                            regularize_entropy: float = 1.0) -> Tensor:
        """L1 + entropy regulariser on the spline coefficients, as in efficient-kan."""
        l1 = self.layer.coef.abs().mean(-1)            # (out, in)
        total = l1.sum()
        prob = l1 / total
        entropy = -torch.sum(prob * prob.log())
        return regularize_activation * total + regularize_entropy * entropy

    @torch.no_grad()
    def refine(self, new_grid_size: int, n_sample: Optional[int] = None) -> float:
        """Refine the grid exactly; returns the max residual of the representation.

        The new uniform grid must contain the old one (``new_grid_size`` a multiple of
        ``grid_size``); otherwise the spaces are not nested and ``ValueError`` is raised.
        """
        n_old, n_new = self.grid_size, int(new_grid_size)
        if n_new < n_old or n_new % n_old != 0:
            raise ValueError(f"grid {n_old} -> {n_new} is not nested: new_grid_size must be a "
                             f"multiple of grid_size={n_old}")
        if n_new == n_old:
            return 0.0
        a, b = self.grid_range
        m = int(n_sample) if n_sample is not None else 8 * (n_new + 2)
        t = torch.linspace(a, b, m, dtype=self.cfg.dtype)
        coef = self.layer.coef.reshape(-1, n_old + 2)                  # (out*in, n_old+2)
        old_vals = self.layer.basis.basis(t) @ coef.T                  # (m, out*in)

        cfg_new = self._make_cfg(n_new)
        new_layer = MinimalSplineKANLayer(self.in_features, self.out_features, cfg_new,
                                          use_base=self.layer.use_base,
                                          base_fun=self.layer.base_fun,
                                          sigma_c=self.scale_noise)
        W = new_layer.basis.basis(t)                                   # (m, n_new+2)
        sol = torch.linalg.lstsq(W, old_vals).solution                 # (n_new+2, out*in)
        resid = float((W @ sol - old_vals).abs().max())
        scale = max(1.0, float(old_vals.abs().max()))
        if resid > _REFINE_TOL * scale:
            raise ValueError(f"refinement is not exact (residual {resid:.2e}); "
                             "the generating space or the grid is not nested")
        new_layer.coef.copy_(sol.T.reshape(self.out_features, self.in_features, n_new + 2))
        if self.layer.use_base:
            new_layer.w_base.copy_(self.layer.w_base)
        self.layer, self.cfg, self.grid_size = new_layer, cfg_new, n_new
        return resid

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"grid_size={self.grid_size}, spline_order=2, family={self._shape['family']}")
