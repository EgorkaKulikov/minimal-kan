"""efficient-kan-compatible ``KANLinear`` with ``regularization_loss`` and ``refine``.

``KANLinear(in_features, out_features, grid_size=5, spline_order=2, ...)`` mirrors the positional
signature of ``efficient_kan.KANLinear``, so a minimal-spline layer replaces it by changing one import.
It is a thin wrapper around :class:`minimal_kan.nn.KANLayer` (one generating space on a uniform grid).

Differences from efficient-kan (documented, not hidden):
* Polynomial edges support any positive integer ``spline_order``. Other families require 2.
* ``grid_size`` is the number of intervals n on ``grid_range``; an edge has n + spline_order coefficients.
* ``update_grid`` is intentionally not provided (data-driven grid adaptation is a separate factor,
  see docs/math.md); ``refine`` refines a uniform grid exactly.
* ``family``/``gamma``/``p``/``q`` select the generating space (docs/math.md); 'B' is polynomial.
* scale_base, scale_spline, enable_standalone_scale_spline, grid_eps are accepted for signature
  compatibility only; ``scale_noise`` is the std of the coefficient initialisation.
* the parameters and all computations are float64 (the basis needs it); ``forward`` accepts input of
  any floating dtype, computes in float64 and returns the dtype of the input, so the layer fits into a
  float32 pipeline (``.float()`` / ``.half()`` on the module are ignored: it stays float64).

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

from minimal_kan.fit.refine import _refine_to_basis, refine_residual

from .edge_spec import EdgeSpec
from .init import InitConfig
from .layer import KANLayer

__all__ = ["KANLinear", "make_generating"]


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
        if family != "B" and spline_order != 2:
            raise ValueError(f"T and H families are quadratic: spline_order must be 2, got {spline_order}")
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.grid_size, self.spline_order = int(grid_size), spline_order
        self.grid_range = (float(grid_range[0]), float(grid_range[1]))
        self.scale_noise = float(scale_noise)
        self.base_activation = base_activation
        self.use_base = bool(use_base)
        self.family = family
        self.generating = Poly(spline_order) if family == "B" else make_generating(family, gamma, p, q)
        self.layer = self._make_layer(self.grid_size)

    def _make_layer(self, n: int) -> KANLayer:
        spec = EdgeSpec(self.generating, n=int(n), a=self.grid_range[0], b=self.grid_range[1])
        return KANLayer(self.in_features, self.out_features, spec,
                        base=self.base_activation() if self.use_base else None,
                        base_clamp=True, base_init="xavier",
                        init=InitConfig(scheme="coef", sigma=self.scale_noise))

    def forward(self, x: Tensor) -> Tensor:
        """x: (..., in_features) -> (..., out_features), in the dtype of x (computed in float64)."""
        x = torch.as_tensor(x)
        out_dtype = x.dtype if x.is_floating_point() else torch.float64
        return self.layer(x.to(torch.float64)).to(out_dtype)

    def _apply(self, fn, recurse=True):
        """Device moves apply; dtype casts (``.float()``, ``.half()``, ``.to(dtype)``) are ignored."""
        def keep_dtype(t):
            out = fn(t)
            # Use the original values when a dtype change was requested.
            # Casting the rounded result back to float64 cannot recover lost bits.
            return t.to(device=out.device) if out.dtype != t.dtype and t.is_floating_point() else out
        return super()._apply(keep_dtype, recurse)

    def regularization_loss(self, regularize_activation: float = 1.0,
                            regularize_entropy: float = 1.0) -> Tensor:
        """L1 + entropy regulariser on the spline coefficients, as in efficient-kan."""
        l1 = self.layer.coefficients().abs().mean(-1)          # (out, in)
        total = l1.sum()
        # The continuous extension of -p*log(p) is zero at p=0.
        # Use safe arguments before log/division so backward is finite as well.
        prob = l1 / torch.where(total > 0, total, torch.ones_like(total))
        log_arg = torch.where(prob > 0, prob, torch.ones_like(prob))
        entropy = -torch.sum(prob * log_arg.log())
        return regularize_activation * total + regularize_entropy * entropy

    @torch.inference_mode(False)
    @torch.no_grad()
    def refine(self, new_grid_size: int, n_sample: Optional[int] = None) -> float:
        """Refine the uniform grid exactly (``minimal_kan.fit.refine``); returns the max residual.

        ``new_grid_size`` must be a multiple of ``grid_size`` (nested grids); otherwise ValueError.
        ``n_sample`` is accepted for compatibility and ignored (``fit.refine`` samples every interval).
        Spline parameters are replaced; recreate an optimizer that holds them. The residual module,
        its weights, training mode and parameter freeze flags are preserved.
        """
        n_old, n_new = self.grid_size, int(new_grid_size)
        if n_new < n_old or n_new % n_old != 0:
            raise ValueError(f"grid {n_old} -> {n_new} is not nested: new_grid_size must be a "
                             f"multiple of grid_size={n_old}")
        if n_new == n_old:
            return 0.0
        new_layer = self._make_layer(n_new)
        old_basis, new_basis = self.layer.edge_basis(0, 0), new_layer.edge_basis(0, 0)
        coef = self.layer.coefficients()                               # (out, in, n_old+2)
        new_c = _refine_to_basis(old_basis, coef, new_basis)
        # The solve used to evaluate a temporary basis, not the layer's basis.
        new_basis.reset_clip_stats()
        resid = refine_residual(old_basis, coef, new_basis, new_c)
        for pp in range(self.in_features):
            for qq in range(self.out_features):
                new_layer.set_edge_coefficients(qq, pp, new_c[qq, pp], basis=new_basis)
        # Refinement replaces only the spline parameters. Keep the learned
        # residual module (including its state and mode) and weights intact.
        new_layer.train(self.layer.training)
        for old_param, new_param in zip(self.layer.params, new_layer.params):
            new_param.requires_grad_(old_param.requires_grad)
        if self.use_base:
            new_layer.base_fun = self.layer.base_fun
            new_layer.w_base = self.layer.w_base
        self.layer, self.grid_size = new_layer, n_new
        return resid

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"grid_size={self.grid_size}, spline_order={self.spline_order}, family={self.family}")
