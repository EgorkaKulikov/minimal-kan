"""Helpers of kan2.layers: sparse contraction, silu derivatives, init/inspection mixin."""
from __future__ import annotations

import torch
from torch import Tensor

from minimal_kan.fit.qi import make_qi

__all__ = ["contract", "silu_d", "LayerInspectMixin"]

_OFF = torch.arange(3)


def contract(C: Tensor, k: Tensor, vals: Tensor) -> Tensor:
    """sum_i C[e, k[..., e] + i] vals[..., e, i]; C (E, N), k (..., E), vals (..., E, 3).
    Flat gather: memory O(... E), backward is index_add into E*N (no dense (B, E, N))."""
    E, N = C.shape
    flat = (k.unsqueeze(-1) + _OFF) + torch.arange(E).unsqueeze(-1) * N
    return (C.reshape(-1)[flat] * vals).sum(-1)


def silu_d(x: Tensor, d: int = 0) -> Tensor:
    s = torch.sigmoid(x)
    if d == 0:
        return x * s
    if d == 1:
        return s * (1 + x * (1 - s))
    if d == 2:
        return s * (1 - s) * (2 + x * (1 - 2 * s))
    raise ValueError("deriv must be 0, 1 or 2")


class LayerInspectMixin:
    """Needs: params, _meta[g] = (bi, param, qi_kind), _where[(q, p)] = (g, r), bases,
    buffers _lam{g}, _tau{g}, n_in, n_out, residual, w, _coef(g)."""

    @torch.no_grad()
    def reset_parameters(self, generator=None, scale: float = 0.1):
        """N(0, scale^2) for c / v and residual w (shape parameters untouched)."""
        for P in self.params:
            P.normal_(0.0, scale, generator=generator)
        if self.residual:
            self.w.normal_(0.0, scale, generator=generator)

    @torch.no_grad()
    def init_from_function(self, fn, zero_residual: bool = True):
        """fn(t) for all edges or fn[q][p](t). 'coef': c = theta-projection of fn;
        'nodal': v = fn(tau). For qi_kind 'theta' both give the same c."""
        theta = {}
        for (q, p), (g, r) in self._where.items():
            f = fn if callable(fn) else fn[q][p]
            bi, param, _ = self._meta[g]
            if param == "nodal":
                self.params[g][r] = f(getattr(self, f"_tau{g}"))
            else:
                if bi not in theta:
                    theta[bi] = make_qi("theta", self.bases[bi])
                Q = theta[bi]
                self.params[g][r] = Q.apply(f(Q.points()))
        if self.residual and zero_residual:
            self.w.zero_()

    def _grid_of(self, Ts) -> Tensor:
        W = max(T.shape[1] for T in Ts)
        out = Ts[0].new_zeros(self.n_out, self.n_in, W)
        for (q, p), (g, r) in self._where.items():
            out[q, p, :Ts[g].shape[1]] = Ts[g][r]
        return out

    def coefficients(self) -> Tensor:
        """Effective c, (n_out, n_in, N_max); zero-padded if N differs between edges."""
        return self._grid_of([self._coef(g) for g in range(len(self._meta))])

    def nodal_values(self) -> Tensor:
        """v, (n_out, n_in, M_max); only for layers with all edges param='nodal'."""
        if any(m[1] != "nodal" for m in self._meta):
            raise ValueError("nodal_values: all edges must have param='nodal'")
        return self._grid_of(list(self.params))

    def nodal_points(self, q: int, p: int) -> Tensor:
        g, _ = self._where[(q, p)]
        if self._meta[g][1] != "nodal":
            raise ValueError("nodal_points: edge is not 'nodal'")
        return getattr(self, f"_tau{g}")

    def lam_matrix(self, q: int, p: int) -> Tensor:
        g, _ = self._where[(q, p)]
        return getattr(self, f"_lam{g}")

    def n_trainable(self) -> int:
        return sum(P.numel() for P in self.parameters() if P.requires_grad)
