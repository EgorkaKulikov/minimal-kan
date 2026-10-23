"""EC3 networks (plan experiment-plan-EC-p3.md v4): n=8 intervals per edge (10 coefficients);
[2,1] joint LSQ; [2,R,1] first layer spec theta*(1+delta) | B | CB3 n=7 | CHEB deg 9 | RBF m=10
(equal N_par per edge, rule of p2), second layer B on a common interval; 'oracle': spec theta*,
second layer TE(1) (sepE) | T(1) (comp); 'spec-i': S6-a start with (f; g), calibration (i)."""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import es5_models as M                                   # noqa: E402
import es5_train as T                                    # noqa: E402
import ec3_common as C                                   # noqa: E402
from minimal_kan.kan2.layers import KANLayer2, EdgeSpec              # noqa: E402
from minimal_kan.kan2.generating import Poly, Trig                   # noqa: E402
from minimal_kan.kan2.families import TExp                           # noqa: E402
from minimal_kan.kan2 import competitors as K, lsq                   # noqa: E402
from minimal_kan.kan2.competitor_nets import BasisKANLayer           # noqa: E402

VARS = {"spec": ("spec", 0.0), "spec+0.05": ("spec", 0.05), "spec-0.05": ("spec", -0.05),
        "B": ("B", 0.0), "CB3": ("CB3", 0.0), "CHEB": ("CHEB", 0.0), "RBF": ("RBF", 0.0),
        "oracle": ("oracle", 0.0), "spec-i": ("spec-i", 0.0)}
COMP = {"CB3": lambda lo, hi: K.CubicBSplineBasis(C.N_INT - 1, lo, hi),
        "CHEB": lambda lo, hi: K.ChebyshevBasis(C.N_INT + 1, lo, hi),
        "RBF": lambda lo, hi: K.GaussianRBFBasis(C.N_INT + 2, lo, hi)}


class PB:
    """ES5-like problem object for es5_models: no reflection, R = width/2 S6-a pairs."""

    def __init__(self, tg, w, delta=0.0, comps=None):
        self.task, self.par, self.dom, self.refl = "EC3-" + tg, w, C.DOM, (False, False)
        self.R = max(1, w // 2)
        self.gen = (Trig(C.GAM * (1 + delta)), TExp(C.LAM * (1 + delta)))
        self.f, self.g = comps or ([C.F] * self.R, [C.G] * self.R)
        sc = C.u_scale(tg)
        self.u = lambda X: C.raw_u(tg, X) / sc


def specs(pb, spec):
    gens = pb.gen if spec else (Poly(), Poly())
    return [EdgeSpec(gn, n=C.N_INT, a=lo, b=hi) for gn, (lo, hi) in zip(gens, pb.dom)]


@torch.no_grad()
def rand_init(net, seed):
    """N(0, 0.1^2) as es5_train.rand_init; parameters of competitor bases are not touched."""
    g = torch.Generator().manual_seed(int(seed))
    for nm, p in net.named_parameters():
        if p.requires_grad and "basis" not in nm:
            p.copy_(T.INIT_STD * torch.randn(p.shape, generator=g, dtype=p.dtype))


@torch.no_grad()
def interval(tg, w, X):
    """Common second-layer interval: image on X of the S6-a start (spec theta*) of the exact
    structure Q (sep, sepE) or A (comp), +20 % each side (as es5_models.interval2)."""
    S = {s[0]: s for s in C.structures(tg, w)}["Q" if tg in ("sep", "sepE") else "A"]
    R = max(1, w // 2)
    net, _ = build(tg, w, "spec-i", 0, X, -1.0, 1.0, ([S[1][0][0]] * R, [S[1][1][0]] * R))
    Z = net.core[0](X * net.s + net.o)
    zl, zh = float(Z.min()), float(Z.max())
    return zl - M.MARGIN * (zh - zl), zh + M.MARGIN * (zh - zl)


@torch.no_grad()
def fit21(pb, spec, X):
    """[2,1] joint LSQ (es5_models.fit_a1, B allowed)."""
    net = M.Net(KANLayer2(2, 1, specs(pb, spec)), *M.in_map(pb))
    L, Z = net.core, X * net.s + net.o
    A = [lsq.design(L.bases[L._meta[L._where[(0, p)][0]][0]], Z[:, p]) for p in (0, 1)]
    c, *_ = np.linalg.lstsq(np.hstack(A), pb.u(X).numpy(), rcond=1e-13)
    n0 = A[0].shape[1]
    for p, cc in ((0, c[:n0]), (1, c[n0:])):
        g, r = L._where[(0, p)]
        L.params[g][r] = torch.from_numpy(cc.copy())
    return net


def build(tg, w, var, seed, X, lo2=None, hi2=None, comps=None):
    kind, d = VARS[var]
    pb = PB(tg, w, d, comps)
    if w == 1:
        return fit21(pb, kind != "B", X), pb
    L1 = (BasisKANLayer(2, w, [COMP[kind](lo, hi) for lo, hi in C.DOM], seed=seed)
          if kind in COMP else KANLayer2(2, w, specs(pb, kind != "B")))
    g2 = {"sepE": TExp(1.0), "comp": Trig(1.0)}[tg] if kind == "oracle" else Poly()
    net = M.Net(nn.Sequential(L1, KANLayer2(w, 1, EdgeSpec(g2, n=C.N_INT, a=lo2, b=hi2))),
                *M.in_map(pb))
    if kind == "spec-i":
        M.init_first(net, pb, X)
        M.init_second(net, pb)
    else:
        rand_init(net, seed)
    return net, pb
