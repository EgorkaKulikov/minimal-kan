"""Edge layers timed by the edge-evaluation-cost study (former T-ML-12c ``compute12c.make``).

K = number of basis functions per edge (as in param-efficiency).  All layers have one output and no base
branch; float64 unless the mode says float32.  Former -> new code (docs/migration/baselines.md):
  phi_hat      fused sparse minimal-spline edge (former grant_bench.ms_fused.MSFusedLayer): basis
               ``minimal_kan.basis.MinimalSplineBasis`` (three nonzero values per input, evaluated in
               float64), contraction ``minimal_kan.baselines._local_fused``; n = max(3, K - 2) intervals
  phi_hat_lib  library layer ``minimal_kan.nn.KANLayer`` on the same space (former core.kan_layer sparse)
  bspl2_s/3_s  ``baselines.SparseBSplineLayer`` (fused, k + 1 nonzero values per input)
  bspl3_effkan ``efficient_kan.KANLinear`` (extra ``bench``)
  cheb_loop    ``baselines.cheb_layer`` (ChebyKAN, s = tanh(x), recurrence)
  cheb_vec     ``baselines.cheb_vec_layer`` (cos(k arccos s), s = tanh(x) clamped; former ChebVecLayer)
  fourier      ``baselines.fourier_layer`` (G = (K - 1) // 2 harmonics, w0 = pi, plain init)
  rbf          ``baselines.rbf_layer`` (m = max(2, K) centres on [-1, 1], no base, no LayerNorm)
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn

from minimal_kan import basis as MB
from minimal_kan.baselines import (SparseBSplineLayer, cheb_layer, cheb_vec_layer, fourier_layer,
                                   rbf_layer)
from minimal_kan.baselines._local_fused import local_fused

from ._t12c_plan import DEFAULT_SHAPE


def generating(fam: str, shape: Dict[str, float]) -> MB.GeneratingFunction:
    """Generating space of a phi_hat edge (H means H_{p,p}; T and H in the stable local frames)."""
    if fam == "B":
        return MB.Poly()
    if fam == "T":
        return MB.LocalTrig(float(shape["gamma"]))
    if fam == "H":
        return MB.LocalHyp(float(shape["p"]))
    if fam == "EP":
        return MB.ExpRates(float(shape["l1"]), float(shape["l2"]))
    if fam == "ET":
        return MB.DampedTrig(float(shape["mu"]), float(shape["gamma"]))
    raise ValueError(f"unknown minimal-spline family {fam!r}")


class FusedMSLayer(nn.Module):
    """Minimal-spline edge layer with the fused sparse forward/backward (coef ~ coef_std N(0, 1))."""

    def __init__(self, n_in: int, n_out: int, basis: MB.MinimalSplineBasis, coef_std: float = 0.1,
                 dtype=torch.float64):
        super().__init__()
        self.basis = basis
        self.coef = nn.Parameter(coef_std * torch.randn(n_out, n_in, basis.n_basis, dtype=torch.float64))
        self.to(dtype)

    def _eval(self, x, need_d: bool = True):
        xd = x if x.dtype == torch.float64 else x.to(torch.float64)
        idx, v = self.basis.sparse(xd)
        d = self.basis.sparse(xd, 1)[1] if need_d else None
        if x.dtype != torch.float64:
            v = v.to(x.dtype)
            d = d.to(x.dtype) if d is not None else None
        return v, d, idx

    def forward(self, x):
        return local_fused(x, self.coef, self._eval)


def make(method: str, K: int, d_in: int, dtype, family: Optional[str] = None,
         shape: Optional[Dict[str, float]] = None) -> nn.Module:
    if method in ("phi_hat", "phi_hat_lib"):
        fam = family or "T"
        kw = dict(DEFAULT_SHAPE[fam] if shape is None else shape)
        n = max(3, K - 2)
        if method == "phi_hat":
            B = MB.MinimalSplineBasis.uniform(n, -1.0, 1.0, generating(fam, kw))
            return FusedMSLayer(d_in, 1, B, dtype=dtype)
        from minimal_kan.nn import EdgeSpec, KANLayer
        return KANLayer(d_in, 1, EdgeSpec(generating(fam, kw), n=n, a=-1.0, b=1.0))
    if method in ("bspl2_s", "bspl3_s"):
        k = int(method[4])
        return SparseBSplineLayer(d_in, 1, max(1, K - k), k, dtype=dtype)
    if method == "bspl3_effkan":
        from efficient_kan import KANLinear
        old = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            return KANLinear(d_in, 1, grid_size=max(1, K - 3), spline_order=3, grid_range=[-1, 1])
        finally:
            torch.set_default_dtype(old)
    if method == "cheb_loop":
        return cheb_layer(d_in, 1, max(1, K - 1), 1.0, True, 1.0).to(dtype)
    if method == "cheb_vec":
        return cheb_vec_layer(d_in, 1, max(1, K - 1), dtype=dtype)
    if method in ("fourier", "fourier_per"):
        return fourier_layer(d_in, 1, max(1, (K - 1) // 2), math.pi, False).to(dtype)
    if method == "rbf":
        return rbf_layer(d_in, 1, max(2, K), 1.0, (-1.0, 1.0), False, layernorm=False).to(dtype)
    raise ValueError(method)


def n_params(layer: nn.Module) -> int:
    return int(sum(p.numel() for p in layer.parameters() if p.requires_grad))
