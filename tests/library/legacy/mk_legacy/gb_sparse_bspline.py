"""Sparse uniform B-spline edge layer of degree 2 or 3 (control of protocol T-ML-12c-p1).

Knots as in efficient-kan: t_i = a + (i - k) h, h = (b - a) / G, columns K = G + k; column i is the
cardinal B-spline N_k((x - a)/h - i + k). For x in interval s (clamped to 0..G-1) the nonzero columns
are s..s+k with explicit cardinal formulas in u = (x - a)/h - s: O(1) per input. Inputs are clipped to
[a, b] (the input derivative is zero outside), as in ``edges12._bspl``. No base branch.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from mk_legacy.gb_local_fused import local_fused


def bspline_sparse(x: torch.Tensor, G: int, k: int, a: float = -1.0, b: float = 1.0, need_d: bool = True):
    """(vals, dvals, idx), each (..., k+1); dvals = d/dx (None when need_d is False)."""
    h = (b - a) / G
    inside = (x >= a) & (x <= b)
    y = (x.clamp(a, b) - a) / h
    s = torch.floor(y).to(torch.long).clamp(0, G - 1)
    u = y - s.to(y.dtype)
    w = 1.0 - u
    if k == 2:
        v = [0.5 * w * w, 0.5 * (1.0 + 2.0 * u - 2.0 * u * u), 0.5 * u * u]
        d = [-w, 1.0 - 2.0 * u, u]
    elif k == 3:
        u2, u3 = u * u, u * u * u
        v = [w * w * w / 6.0, (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0,
             (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0, u3 / 6.0]
        d = [-0.5 * w * w, (9.0 * u2 - 12.0 * u) / 6.0, (-9.0 * u2 + 6.0 * u + 3.0) / 6.0, 0.5 * u2]
    else:
        raise ValueError("k must be 2 or 3")
    vals = torch.stack(v, -1)
    dvals = torch.stack(d, -1) / h * inside.unsqueeze(-1).to(vals.dtype) if need_d else None
    idx = s.unsqueeze(-1) + torch.arange(k + 1, device=x.device)
    return vals, dvals, idx


class SparseBSplineLayer(nn.Module):
    def __init__(self, n_in: int, n_out: int, grid: int, k: int = 3, a: float = -1.0, b: float = 1.0,
                 coef_std: float = 0.1, dtype=torch.float64):
        super().__init__()
        self.n_in, self.n_out, self.G, self.k, self.a, self.b = n_in, n_out, grid, k, a, b
        self.coef = nn.Parameter(coef_std * torch.randn(n_out, n_in, grid + k, dtype=dtype))

    def _eval(self, x, need_d: bool = True):
        return bspline_sparse(x, self.G, self.k, self.a, self.b, need_d)

    def forward(self, x):
        return local_fused(x, self.coef, self._eval)
