"""ES5 networks (former es5_models.py) on minimal_kan.nn / baselines / fit: A1, A3-spec, A3-B, KAN-cub, MLP;
deterministic start points S6-a (A3-spec(i), A3-B(i)), A1-lsq; metrics. 8 coefficients per edge.

The A3 layers are ``nn.KANLayer`` with the options of the former kan2 ``KANLayer2`` (no base term,
coefficient init N(0, 0.1^2) per edge group); KAN-cub is ``baselines.EdgeKANLayer`` with one cubic
cardinal B-spline basis per input (former ``BasisKANLayer``); MLP is ``baselines.MLP`` with tanh.
"""
from __future__ import annotations

from ._lib_internals import edge_basis, edge_slot, group_basis

import numpy as np
import torch
import torch.nn as nn

from minimal_kan.baselines.bspline import BSplineBasis
from minimal_kan.baselines.layers import EdgeKANLayer
from minimal_kan.baselines.mlp import MLP, mlp_width_for_budget
from minimal_kan.basis import Poly
from minimal_kan.fit import lsq
from minimal_kan.nn import EdgeSpec, InitConfig, KANLayer

from .pde_problems import DT

N1 = N2 = 6        # intervals of quadratic edges (8 coefficients)
N_CUB = 5          # intervals of cubic edges (8 coefficients)
MARGIN = 0.2


def kan_layer(n_in, n_out, edges):
    return KANLayer(n_in, n_out, edges, base=None, base_clamp=False, base_init="normal",
                    init=InitConfig(scheme="coef", sigma=0.1, layout="group"))


def cubic(n, a, b):
    return BSplineBasis(n, 3, a, b, method="cardinal", cast_input=True, dtype=DT)


class Net(nn.Module):
    """Fixed affine input map z = s*X + o (reflection a+b-x; [-1,1] for MLP), then core."""

    def __init__(self, core, s, o):
        super().__init__()
        self.core = core
        self.register_buffer("s", torch.tensor(s, dtype=DT))
        self.register_buffer("o", torch.tensor(o, dtype=DT))

    def forward(self, X):
        return self.core(X * self.s + self.o)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def in_map(pb):
    s = [-1.0 if r else 1.0 for r in pb.refl]
    o = [lo + hi if r else 0.0 for (lo, hi), r in zip(pb.dom, pb.refl)]
    return s, o


def first_specs(pb, spec):
    gens = pb.gen if spec else (Poly(), Poly())
    return [EdgeSpec(gn, n=N1, a=lo, b=hi) for gn, (lo, hi) in zip(gens, pb.dom)]


def kan_a3(pb, spec, lo2, hi2):
    L1 = kan_layer(2, 2 * pb.R, first_specs(pb, spec))
    L2 = kan_layer(2 * pb.R, 1, EdgeSpec(Poly(), n=N2, a=lo2, b=hi2))
    return Net(nn.Sequential(L1, L2), *in_map(pb))


def kan_a1(pb):
    return Net(kan_layer(2, 1, first_specs(pb, True)), *in_map(pb))


def kan_cub(pb, lo2, hi2, seed=0):
    L1 = EdgeKANLayer(2, 2 * pb.R, [cubic(N_CUB, lo, hi) for lo, hi in pb.dom],
                      init="randn_per_input", init_std=0.1, seed=seed)
    L2 = EdgeKANLayer(2 * pb.R, 1, cubic(N_CUB, lo2, hi2), init="randn_per_input", init_std=0.1,
                      seed=seed + 1)
    return Net(nn.Sequential(L1, L2), *in_map(pb))


def mlp(pb, budget):
    w, _ = mlp_width_for_budget(2, 1, 2, budget)
    s = [2.0 / (hi - lo) for lo, hi in pb.dom]
    o = [-(hi + lo) / (hi - lo) for lo, hi in pb.dom]
    return Net(MLP([2, w, w, 1], "tanh"), s, o)


@torch.no_grad()
def set_edge(layer, q, p, fn, t):
    g, r = edge_slot(layer, q, p)
    c, _ = lsq.fit_edge(group_basis(layer, g), t, fn(t))
    layer.params[g][r] = c


@torch.no_grad()
def init_first(net, pb, X):
    """S6-a: node 2r = f_r(x) + g_r(y), node 2r+1 = f_r(x) - g_r(y); edge LSQ on X columns."""
    L1, (s0, s1), (o0, o1) = net.core[0], net.s.tolist(), net.o.tolist()
    Z = X * net.s + net.o
    for r in range(pb.R):
        def fx(z, fr=pb.f[r]):
            return fr((z - o0) / s0)
        for q, sg in ((2 * r, 1.0), (2 * r + 1, -1.0)):
            set_edge(L1, q, 0, fx, Z[:, 0])
            set_edge(L1, q, 1, lambda z, gr=pb.g[r], sg=sg: sg * gr((z - o1) / s1), Z[:, 1])


@torch.no_grad()
def init_second(net, pb):
    L2 = net.core[1]
    sp = L2.grid[0][0]
    tz = torch.linspace(sp.a, sp.b, 401, dtype=DT)
    for q in range(2 * pb.R):
        set_edge(L2, 0, q, lambda z, c=(0.25 if q % 2 == 0 else -0.25): c * z * z, tz)


@torch.no_grad()
def interval2(pb, X):
    """Common second-layer interval: image of A3-spec(i) first layer on X, +20 % each side."""
    net = kan_a3(pb, True, -1.0, 1.0)
    init_first(net, pb, X)
    Z = net.core[0](X * net.s + net.o)
    zl, zh = float(Z.min()), float(Z.max())
    d = zh - zl
    return zl - MARGIN * d, zh + MARGIN * d


def s6a(pb, spec, X, lo2, hi2):
    net = kan_a3(pb, spec, lo2, hi2)
    init_first(net, pb, X)
    init_second(net, pb)
    return net


@torch.no_grad()
def fit_a1(pb, X):
    """A1-lsq: joint LSQ of f_x(x) + f_y(y) on X (rank-deficient by 1: lstsq min-norm)."""
    net = kan_a1(pb)
    L, Z = net.core, X * net.s + net.o
    A = [lsq.design(edge_basis(L, 0, p), Z[:, p]) for p in (0, 1)]
    c, *_ = np.linalg.lstsq(np.hstack(A), pb.u(X).numpy(), rcond=1e-13)
    n0 = A[0].shape[1]
    for p, cc in ((0, c[:n0]), (1, c[n0:])):
        g, r = edge_slot(L, 0, p)
        L.params[g][r] = torch.from_numpy(cc.copy())
    return net
