"""Minimal-spline edge layer with a fused sparse forward and backward (protocol T-ML-12c).

Basis values and derivatives come from the library kernel ``MinimalSplineBasis.basis_sparse``
(three nonzero values per input); only the contraction with the coefficients and its backward are
replaced by ``local_fused``. Numerically identical to ``MinimalSplineKANLayer`` (use_base=False).
p2 (critic m1): derivatives in x are evaluated only when the input gradient is needed.

The library evaluates the basis in float64 only (BasisConfig, precondition P4). For float32 inputs the
basis values are cast to float32 after evaluation; the float32 timing of this layer therefore includes a
float64 evaluation (conservative against the minimal-spline edge; float32 is a descriptive mode only).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis

from minimal_kan.baselines._local_fused import local_fused


class MSFusedLayer(nn.Module):
    def __init__(self, n_in: int, n_out: int, cfg: BasisConfig, coef_std: float = 0.1):
        super().__init__()
        self.n_in, self.n_out, self.cfg = n_in, n_out, cfg
        self.basis = MinimalSplineBasis(cfg)
        self.coef = nn.Parameter(coef_std * torch.randn(n_out, n_in, cfg.n_basis, dtype=cfg.dtype))

    def _eval(self, x, need_d: bool = True):
        xd = x if x.dtype == torch.float64 else x.to(torch.float64)
        v, i = self.basis.basis_sparse(xd)
        d = self.basis.basis_sparse(xd, deriv=1)[0] if need_d else None
        if x.dtype != torch.float64:
            v = v.to(x.dtype)
            d = d.to(x.dtype) if d is not None else None
        return v, d, i

    def forward(self, x):
        return local_fused(x, self.coef, self._eval)
