"""Basis of quadratic minimal splines omega_j, j=-2..n-1 (docs/kan2/algorithms/algorithm-spec.md §1).

On I_k=[x_k,x_{k+1}], k=0..n-1, only omega_{k-2}, omega_{k-1}, omega_k are nonzero:
  omega_k     = K_L(u) Q'_{k+1} / (P_k Q'_{k+1} + P'_k Q_{k+1}),  u = t - x_k,
  omega_{k-2} = K_R(v) P'_{k-1} / (Q_k P'_{k-1} + Q'_k P_{k-1}),  v = x_{k+1} - t,
  omega_{k-1} = 1 - omega_k - omega_{k-2},
P_k=K_L(h_k), Q_k=K_R(h_k) -- kernels of I_k (GeneratingFunction.kernels).
These are the formulas of minimal_kan.core.minimal_spline_basis (d_j = phi_j x phi'_j, a_j, wj_left/center/right):
d_k.phi ~ K_L(u) and d_{k+1}.phi ~ K_R(v) on I_k, a_j = phi(x_{j+1}) +
(Q_{j+1}/Q'_{j+1}) phi'(x_{j+1}). Kernels are evaluated only inside their own
interval; H_{p!=q} and non-invariant CUSTOM use global coordinates.
Library code.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from torch import Tensor

from .generating import GeneratingFunction
from .grids import check_nodes, extend_nodes
from .wronskian import check_wronskian

__all__ = ["MinimalSplineBasis"]

_DT = torch.float64


class MinimalSplineBasis(nn.Module):
    """omega_j for nodes x_0<...<x_n (float64); outer steps h_{-1}=h_0, h_n=h_{n-1}.

    Relation to ``minimal_kan.core.MinimalSplineBasis`` (same space, see docs/api.md): kan2 takes
    arbitrary nodes and generating function, ``eval(t)`` -> (..., n+2), ``eval_sparse(t)`` ->
    (k, vals); core takes a ``BasisConfig`` on a uniform grid, ``basis(t)`` -> (..., n+2),
    ``basis_sparse(t)`` -> (vals, idx). Values agree on a common uniform grid
    (tests/test_core_kan2_agreement.py).
    """

    def __init__(self, nodes: Tensor, generating: GeneratingFunction,
                 check: bool = True):
        super().__init__()
        check_nodes(nodes, 2)
        self.gen = generating
        self.n = int(nodes.numel()) - 1
        self.register_buffer("x", nodes.detach().clone())
        self.register_buffer("x_ext", extend_nodes(self.x, 1))  # x_{-1}..x_{n+1}
        self.a, self.b = float(nodes[0]), float(nodes[-1])
        self.wronskian_report = (check_wronskian(generating, extend_nodes(self.x, 2))
                                 if check else None)
        self._static = not generating.is_trainable()
        if self._static:
            cl, cr = self._build_cache()
            self.register_buffer("_cl", cl.detach())
            self.register_buffer("_cr", cr.detach())

    @property
    def n_basis(self) -> int:
        return self.n + 2

    # -- cache over intervals ---------------------------------------------
    def _edge_kernels(self):
        """P, P', Q, Q' of I_{-1}..I_n (array position i <-> k = i-1)."""
        l, r = self.x_ext[:-1], self.x_ext[1:]
        h = r - l
        P, Q = self.gen.kernels(l, r, h, h, 0)
        dP, dQ = self.gen.kernels(l, r, h, h, 1)
        return P, dP, Q, dQ

    def _build_cache(self) -> Tuple[Tensor, Tensor]:
        P, dP, Q, dQ = self._edge_kernels()
        n = self.n
        Pk, dPk, Qk, dQk = P[1:n + 1], dP[1:n + 1], Q[1:n + 1], dQ[1:n + 1]
        Qn, dQn = Q[2:n + 2], dQ[2:n + 2]      # Q_{k+1}
        Pp, dPp = P[0:n], dP[0:n]              # P_{k-1}
        cl = dQn / (Pk * dQn + dPk * Qn)
        cr = dPp / (Qk * dPp + dQk * Pp)
        return cl, cr

    def _cache(self) -> Tuple[Tensor, Tensor]:
        return (self._cl, self._cr) if self._static else self._build_cache()

    # -- evaluation ---------------------------------------------------------
    def interval_index(self, t: Tensor) -> Tensor:
        """k with t in [x_k, x_{k+1}); t=b -> n-1. Not part of the graph."""
        with torch.no_grad():
            inner = self.x[1:self.n].contiguous()
            return torch.searchsorted(inner, t.detach().contiguous(), right=True)

    def eval_on(self, t: Tensor, k: Tensor, deriv: int = 0) -> Tensor:
        """(omega_{k-2}, omega_{k-1}, omega_k)^{(deriv)} at t on the given I_k."""
        if deriv not in (0, 1, 2):
            raise ValueError("deriv must be 0, 1 or 2")
        cl, cr = self._cache()
        l, r = self.x[k], self.x[k + 1]
        KL, KR = self.gen.kernels(l, r, t - l, r - t, deriv)
        wk = KL * cl[k]
        wm2 = KR * cr[k] * (-1.0) ** deriv
        wm1 = (1.0 if deriv == 0 else 0.0) - wk - wm2
        return torch.stack([wm2, wm1, wk], dim=-1)

    def eval_sparse(self, t: Tensor, deriv: int = 0) -> Tuple[Tensor, Tensor]:
        """(k, vals): vals (..., 3) belong to columns k, k+1, k+2 (j = k-2..k)."""
        t = torch.as_tensor(t, dtype=_DT).clamp(self.a, self.b)
        k = self.interval_index(t)
        return k, self.eval_on(t, k, deriv)

    def scatter(self, k: Tensor, vals: Tensor) -> Tensor:
        idx = torch.stack([k, k + 1, k + 2], dim=-1)
        out = vals.new_zeros(*vals.shape[:-1], self.n_basis)
        return out.scatter(-1, idx, vals)

    def eval(self, t: Tensor = None, deriv: int = 0):
        """Dense (..., n+2) matrix; eval() without t is nn.Module.eval()."""
        if t is None:
            return super().eval()
        return self.scatter(*self.eval_sparse(t, deriv))

    def forward(self, t: Tensor, deriv: int = 0) -> Tensor:
        return self.eval(t, deriv)

    def chain_columns(self) -> Tuple[Tensor, Tensor]:
        """Local chain columns (A, c): A (n,3,3), A[k,i] = a_{k-2+i} in the frame
        with origin c[k]; on I_k: sum_i omega_{k-2+i}^{(d)}(t) A[k,i] = phi^{(d)}(t-c[k]).

        Shift-invariant families: c[k] = x_k, columns gen.chain_column(s0, g)
        (TE, EP: forms without e^{+rate*h}, docs/kan2/algorithms/stable-chain-columns.md).
        Otherwise (H_{p!=q}, CUSTOM): c = 0, global phi(x_{j+1}) (moderate rate*h).
        """
        n, xe = self.n, self.x_ext              # xe[i] <-> x_{i-1}
        j = torch.arange(n)[:, None] + torch.arange(-2, 1)[None, :]
        xj1 = xe[j + 2]                         # x_{j+1}
        if self.gen.shift_invariant:
            c = self.x[:n]
            return self.gen.chain_column(xj1 - c[:, None], xe[j + 3] - xj1), c
        _, _, Q, dQ = self._edge_kernels()      # position i <-> I_{i-1}
        beta = (Q / dQ)[j + 2].unsqueeze(-1)    # Q_{j+1}/Q'_{j+1}
        A = self.gen.phi(xj1, 0) + beta * self.gen.phi(xj1, 1)
        return A, torch.zeros(n, dtype=_DT)

    def extra_repr(self) -> str:
        return f"n={self.n}, [{self.a:g},{self.b:g}]"
