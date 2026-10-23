"""ES5 models (plan §2, §5): A1, A3-spec, A3-B, KAN-cub, MLP; deterministic points S6-a
(A3-spec(i), A3-B(i)), A1-lsq; metrics §4. 8 coefficients per edge = 6 intervals (n+2)."""
import numpy as np
import torch
import torch.nn as nn

from es5_problems import DT
from minimal_kan.kan2.layers import KANLayer2, EdgeSpec
from minimal_kan.kan2.generating import Poly
from minimal_kan.kan2.competitors import CubicBSplineBasis
from minimal_kan.kan2.competitor_nets import BasisKANLayer, MLP, mlp_width_for_budget
from minimal_kan.kan2 import lsq

N1 = N2 = 6        # intervals of quadratic edges (8 coefficients)
N_CUB = 5          # intervals of cubic edges (8 coefficients)
MARGIN = 0.2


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
    L1 = KANLayer2(2, 2 * pb.R, first_specs(pb, spec))
    L2 = KANLayer2(2 * pb.R, 1, EdgeSpec(Poly(), n=N2, a=lo2, b=hi2))
    return Net(nn.Sequential(L1, L2), *in_map(pb))


def kan_a1(pb):
    return Net(KANLayer2(2, 1, first_specs(pb, True)), *in_map(pb))


def kan_cub(pb, lo2, hi2, seed=0):
    L1 = BasisKANLayer(2, 2 * pb.R, [CubicBSplineBasis(N_CUB, lo, hi) for lo, hi in pb.dom],
                       seed=seed)
    L2 = BasisKANLayer(2 * pb.R, 1, CubicBSplineBasis(N_CUB, lo2, hi2), seed=seed + 1)
    return Net(nn.Sequential(L1, L2), *in_map(pb))


def mlp(pb, budget):
    w, _ = mlp_width_for_budget(2, 1, 2, budget)
    s = [2.0 / (hi - lo) for lo, hi in pb.dom]
    o = [-(hi + lo) / (hi - lo) for lo, hi in pb.dom]
    return Net(MLP([2, w, w, 1]), s, o)


@torch.no_grad()
def set_edge(layer, q, p, fn, t):
    g, r = layer._where[(q, p)]
    c, _ = lsq.fit_edge(layer.bases[layer._meta[g][0]], t, fn(t))
    layer.params[g][r] = c


@torch.no_grad()
def init_first(net, pb, X):
    """S6-a: node 2r = f_r(x) + g_r(y), node 2r+1 = f_r(x) - g_r(y); edge LSQ on X columns."""
    L1, (s0, s1), (o0, o1) = net.core[0], net.s.tolist(), net.o.tolist()
    Z = X * net.s + net.o
    for r in range(pb.R):
        fx = lambda z, fr=pb.f[r]: fr((z - o0) / s0)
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
    A = [lsq.design(L.bases[L._meta[L._where[(0, p)][0]][0]], Z[:, p]) for p in (0, 1)]
    c, *_ = np.linalg.lstsq(np.hstack(A), pb.u(X).numpy(), rcond=1e-13)
    n0 = A[0].shape[1]
    for p, cc in ((0, c[:n0]), (1, c[n0:])):
        g, r = L._where[(0, p)]
        L.params[g][r] = torch.from_numpy(cc.copy())
    return net


def metrics(net, pb, Xte, Xtr, lohi=None):
    X = Xte.clone().requires_grad_(True)
    uh = net(X).reshape(-1)
    du = torch.autograd.grad(uh.sum(), X)[0]
    Xe = Xte.clone().requires_grad_(True)
    ue = pb.u(Xe)
    de = torch.autograd.grad(ue.sum(), Xe)[0]
    uh, ue = uh.detach(), ue.detach()

    def rl2(a, b):
        return float(torch.linalg.norm(a - b) / torch.linalg.norm(b))

    out = dict(E=rl2(uh, ue), E_inf=float((uh - ue).abs().max() / ue.abs().max()),
               E_dx=rl2(du[:, 0], de[:, 0]), E_dy=rl2(du[:, 1], de[:, 1]),
               n_params=n_params(net), oor_frac=None)
    if lohi is not None:
        with torch.no_grad():
            Z = net.core[0](torch.cat([Xtr, Xte]) * net.s + net.o)
        out["oor_frac"] = float(((Z < lohi[0]) | (Z > lohi[1])).double().mean(0).max())
    return out
