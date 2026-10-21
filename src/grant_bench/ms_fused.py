"""Minimal-spline edge layer with a fused sparse forward and backward (protocol T-ML-12c-p1).

Basis values and derivatives come from the library kernel ``MinimalSplineBasis.basis_sparse``
(three nonzero values per input); only the contraction with the coefficients and its backward are
replaced by ``local_fused``. Numerically identical to ``MinimalSplineKANLayer`` (use_base=False).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from minimal_spline_basis import BasisConfig, MinimalSplineBasis

from .local_fused import local_fused


class MSFusedLayer(nn.Module):
    def __init__(self, n_in: int, n_out: int, cfg: BasisConfig, coef_std: float = 0.1):
        super().__init__()
        self.n_in, self.n_out, self.cfg = n_in, n_out, cfg
        self.basis = MinimalSplineBasis(cfg)
        self.coef = nn.Parameter(coef_std * torch.randn(n_out, n_in, cfg.n_basis, dtype=cfg.dtype))

    def _eval(self, x):
        v, i = self.basis.basis_sparse(x)
        d, _ = self.basis.basis_sparse(x, deriv=1)
        return v, d, i

    def forward(self, x):
        return local_fused(x, self.coef, self._eval)
