"""KAN layers on quadratic minimal splines, parametrisations 'coef' / 'nodal'.

y_q = sum_p f_{q,p}(z_p) [+ w_{q,p} silu(z_p)],  f_{q,p} = sum_j c_{q,p,j} omega_j.
'coef':  trainable c (E_g, N);  'nodal': trainable v (E_g, M), c = v Lambda^T, Lambda buffer
(QIOperator.matrix(), one per group of edges with equal spec). Each basis (key: generating
object + nodes) is evaluated once per input column it serves (eval_sparse); edges gather
3 coefficients per point (layer_ops.contract) -- no dense (n_out n_in N) matrix per point.
Inputs outside [a,b] are clamped by the basis (spline part constant beyond the ends).
'nodal' with a trainable shape parameter: Lambda (a buffer, no gradient through it) is
rebuilt automatically whenever the shape parameters of its basis have changed
(checked on every coefficient access, `_coef`); v is kept.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from minimal_kan.basis.spline import MinimalSplineBasis
from mk_legacy.kan2_edge_spec import EdgeSpec, edge_grid, group_edges
from mk_legacy.kan2_layer_ops import LayerInspectMixin, contract, silu_d
from minimal_kan.fit.qi import make_qi

__all__ = ["EdgeSpec", "KANLayer2", "KAN2"]

_DT = torch.float64
_OFF = torch.arange(3)


class KANLayer2(LayerInspectMixin, nn.Module):
    def __init__(self, n_in: int, n_out: int, edges, residual: bool = False):
        super().__init__()
        self.n_in, self.n_out, self.residual = n_in, n_out, bool(residual)
        self.grid = edge_grid(edges, n_in, n_out)
        bases, groups = group_edges(self.grid)
        bkeys = list(bases)
        self.bases = nn.ModuleList(MinimalSplineBasis(s.nodes, s.generating, s.check)
                                   for s, _ in bases.values())
        self._binp = [ps for _, ps in bases.values()]
        self.params = nn.ParameterList()
        self._meta, self._where, self._qi_key = [], {}, {}
        for g, (s, eg) in enumerate(groups.values()):
            bi = bkeys.index(s.basis_key())
            self._meta.append((bi, s.param, s.qi_kind))
            for r, qp in enumerate(eg):
                self._where[qp] = (g, r)
            self.register_buffer(f"_q{g}", torch.tensor([q for q, _ in eg]))
            self.register_buffer(f"_c{g}", torch.tensor([self._binp[bi].index(p) for _, p in eg]))
            self.register_buffer(f"_lam{g}", torch.zeros(0, dtype=_DT))
            self.register_buffer(f"_tau{g}", torch.zeros(0, dtype=_DT))
            self._set_qi(g)
            M = (getattr(self, f"_lam{g}").shape[1] if s.param == "nodal"
                 else self.bases[bi].n_basis)
            self.params.append(nn.Parameter(torch.zeros(len(eg), M, dtype=_DT)))
        self.w = nn.Parameter(torch.zeros(n_out, n_in, dtype=_DT)) if self.residual else None
        self.reset_parameters()

    def _shape_key(self, bi: int):
        """Current values of the trainable shape parameters of basis bi (None if static)."""
        gen = self.bases[bi].gen
        if not gen.is_trainable():
            return None
        return tuple(float(v.detach()) for v in gen.shape_params().values())

    def _set_qi(self, g: int):
        bi, param, kind = self._meta[g]
        if param != "nodal":
            return
        with torch.no_grad():
            Q = make_qi(kind, self.bases[bi])
            setattr(self, f"_lam{g}", Q.matrix().detach().clone())
            setattr(self, f"_tau{g}", Q.points().detach().clone())
        self._qi_key[g] = self._shape_key(bi)

    @torch.no_grad()
    def rebuild_qi(self):
        """Recompute Lambda, tau from current shape parameters (v kept)."""
        for g in range(len(self._meta)):
            self._set_qi(g)

    def _coef(self, g: int) -> Tensor:
        P = self.params[g]
        if self._meta[g][1] != "nodal":
            return P
        key = self._shape_key(self._meta[g][0])
        if key is not None and key != self._qi_key.get(g):
            self._set_qi(g)                       # shape parameter moved: Lambda is stale
        return P @ getattr(self, f"_lam{g}").T

    def _eval(self, z: Tensor, d: int) -> Tensor:
        z = torch.as_tensor(z, dtype=_DT)
        ev = [B.eval_sparse(z[..., self._binp[bi]], d) for bi, B in enumerate(self.bases)]
        y = z.new_zeros(*z.shape[:-1], self.n_out)
        for g, (bi, _, _) in enumerate(self._meta):
            k, vals = ev[bi]
            c = getattr(self, f"_c{g}")
            out = contract(self._coef(g), k[..., c], vals[..., c, :])
            y = y.index_add(y.dim() - 1, getattr(self, f"_q{g}"), out)
        if self.residual:
            y = y + silu_d(z, d) @ self.w.T
        return y

    def forward(self, z: Tensor) -> Tensor:
        """z (..., n_in) -> (..., n_out)."""
        return self._eval(z, 0)

    def edge_function(self, q: int, p: int, t: Tensor, deriv: int = 0) -> Tensor:
        """f_{q,p}^{(deriv)}(t), including the residual term w_{q,p} silu^{(deriv)}."""
        g, r = self._where[(q, p)]
        t = torch.as_tensor(t, dtype=_DT)
        k, vals = self.bases[self._meta[g][0]].eval_sparse(t, deriv)
        f = (self._coef(g)[r][k.unsqueeze(-1) + _OFF] * vals).sum(-1)
        if self.residual:
            f = f + self.w[q, p] * silu_d(t, deriv)
        return f

    def extra_repr(self) -> str:
        return (f"n_in={self.n_in}, n_out={self.n_out}, bases={len(self.bases)}, "
                f"groups={len(self._meta)}, residual={self.residual}")


class KAN2(nn.Module):
    """Stack of KANLayer2; no normalisation between layers (grid of layer l+1 is set by
    its EdgeSpec). edges_per_layer: EdgeSpec (all layers) or sequence of len(widths)-1
    items, item l passed to layer l as `edges`. residual: bool or per-layer sequence."""

    def __init__(self, widths, edges_per_layer, residual=False):
        super().__init__()
        L = len(widths) - 1
        if L < 1:
            raise ValueError("widths: at least two entries")
        E = [edges_per_layer] * L if isinstance(edges_per_layer, EdgeSpec) else list(edges_per_layer)
        R = [residual] * L if isinstance(residual, bool) else list(residual)
        if len(E) != L or len(R) != L:
            raise ValueError("edges_per_layer / residual: one item per layer")
        self.widths = list(widths)
        self.layers = nn.ModuleList(KANLayer2(widths[l], widths[l + 1], E[l], R[l])
                                    for l in range(L))

    def forward(self, z: Tensor) -> Tensor:
        for layer in self.layers:
            z = layer(z)
        return z

    def reset_parameters(self, generator=None, scale: float = 0.1):
        for layer in self.layers:
            layer.reset_parameters(generator, scale)

    def n_trainable(self) -> int:
        return sum(P.numel() for P in self.parameters() if P.requires_grad)
