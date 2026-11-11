"""B-spline edge bases (the KAN reference basis) and the sparse B-spline edge layer.

``BSplineBasis(grid_size, order)`` -- G + k functions on the uniform extended grid
t_i = a + (i - k) h, h = (b - a)/G (as in pykan / efficient-kan):

* method="cox_de_boor": Cox-de Boor recursion from the indicator [t_i <= x < t_{i+1}], any order,
  values only (former bench.baseline_kan.BSplineBasis);
* method="cardinal": closed-form centred cardinal cubic, order 3 only, derivatives 1 and 2
  (former kan2.competitors.CubicBSplineBasis, ``n`` intervals = grid_size).

``bspline_sparse`` / ``SparseBSplineLayer``: the k + 1 nonzero columns per input in closed form
(degree 2 or 3), O(1) per input, fused sparse forward/backward (former
bench.grant_bench.sparse_bspline).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ._edge import EdgeBasis
from ._local_fused import local_fused

__all__ = ["BSplineBasis", "bspline_sparse", "SparseBSplineLayer"]


class BSplineBasis(EdgeBasis):
    """Uniform B-splines of order k on [a, b] with G intervals; n_basis = G + k (see module doc).

    The input is not mapped (knots are in t). ``clamp=True`` reproduces the former
    bench.baseline_kan behaviour (clamp to [a, b] with a running clamped fraction).
    """

    def __init__(self, grid_size: int = 5, order: int = 3, a: float = -1.0, b: float = 1.0, *,
                 method: str = "cox_de_boor", **kw):
        if kw.get("input_map", "identity") != "identity":
            raise ValueError("BSplineBasis: the input is not mapped (input_map='identity')")
        kw["input_map"] = "identity"
        super().__init__(a, b, **kw)
        if grid_size < 1:
            raise ValueError(f"grid_size >= 1 required, got {grid_size}")
        if order < 1:
            raise ValueError(f"order >= 1 required, got {order}")
        if method not in ("cox_de_boor", "cardinal"):
            raise ValueError("method must be 'cox_de_boor' or 'cardinal'")
        if method == "cardinal" and order != 3:
            raise ValueError("method='cardinal' is implemented for order 3 only")
        self.grid_size, self.order, self.method = int(grid_size), int(order), method
        self.h = (self.b - self.a) / self.grid_size
        if method == "cox_de_boor":
            h = (b - a) / grid_size
            g = torch.arange(-self.order, self.grid_size + self.order + 1, dtype=self.dtype) * h + a
            self.register_buffer("grid", g)

    @property
    def n_basis(self) -> int:
        return self.grid_size + self.order

    def _eval(self, t, d):
        if self.method == "cardinal":
            return self._cardinal(t, d)
        if d != 0:
            raise ValueError("BSplineBasis(method='cox_de_boor'): only deriv=0")
        g = self.grid
        xu = t.unsqueeze(-1)
        bases = ((xu >= g[:-1]) & (xu < g[1:])).to(t.dtype)
        for k in range(1, self.order + 1):
            left = (xu - g[: -(k + 1)]) / (g[k:-1] - g[: -(k + 1)]) * bases[..., :-1]
            right = (g[k + 1:] - xu) / (g[k + 1:] - g[1:-k]) * bases[..., 1:]
            bases = left + right
        return bases.contiguous()

    def _cardinal(self, t, d):
        j = torch.arange(self.grid_size + 3, dtype=self.dtype)
        y = ((t - self.a) / self.h)[..., None] - j + 1.0
        r = y.abs()
        w = (2.0 - r).clamp(min=0.0)
        if d == 0:
            vi, vo = 2.0 / 3.0 - y * y + 0.5 * r ** 3, w ** 3 / 6.0
        elif d == 1:
            vi, vo = -2.0 * y + 1.5 * y * r, -torch.sign(y) * w * w / 2.0
        else:
            vi, vo = -2.0 + 3.0 * r, w
        z = torch.zeros_like(y)
        out = torch.where(r < 1.0, vi, torch.where(r < 2.0, vo, z))
        return out / self.h ** d


def bspline_sparse(x: torch.Tensor, G: int, k: int, a: float = -1.0, b: float = 1.0,
                   need_d: bool = True):
    """(vals, dvals, idx), each (..., k+1); dvals = d/dx (None when need_d is False).

    Column i is N_k((x - a)/h - i + k); x is clamped to [a, b] (derivative zero outside).
    """
    h = (b - a) / G
    inside = (x >= a) & (x <= b)
    y = (x.clamp(a, b) - a) / h
    s = torch.floor(y).to(torch.long).clamp(0, G - 1)
    u = y - s.to(y.dtype)
    w = 1.0 - u
    if k == 2:
        v = [0.5 * w * w, 0.5 * (1.0 + 2.0 * u - 2.0 * u * u), 0.5 * u * u]
        dv = [-w, 1.0 - 2.0 * u, u]
    elif k == 3:
        u2, u3 = u * u, u * u * u
        v = [w * w * w / 6.0, (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0,
             (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0, u3 / 6.0]
        dv = [-0.5 * w * w, (9.0 * u2 - 12.0 * u) / 6.0, (-9.0 * u2 + 6.0 * u + 3.0) / 6.0, 0.5 * u2]
    else:
        raise ValueError("k must be 2 or 3")
    vals = torch.stack(v, -1)
    dvals = torch.stack(dv, -1) / h * inside.unsqueeze(-1).to(vals.dtype) if need_d else None
    idx = s.unsqueeze(-1) + torch.arange(k + 1, device=x.device)
    return vals, dvals, idx


class SparseBSplineLayer(nn.Module):
    """Edge layer y_q = sum_p sum_i c[q, p, i] N_k(...) on the sparse B-spline basis (no base branch).

    coef ~ coef_std * N(0, 1) from the global RNG at construction.
    """

    def __init__(self, n_in: int, n_out: int, grid: int, k: int = 3, a: float = -1.0,
                 b: float = 1.0, coef_std: float = 0.1, dtype=torch.float64):
        super().__init__()
        self.n_in, self.n_out, self.G, self.k, self.a, self.b = n_in, n_out, grid, k, a, b
        self.coef = nn.Parameter(coef_std * torch.randn(n_out, n_in, grid + k, dtype=dtype))

    def _eval(self, x, need_d: bool = True):
        return bspline_sparse(x, self.G, self.k, self.a, self.b, need_d)

    def forward(self, x):
        return local_fused(x, self.coef, self._eval)
