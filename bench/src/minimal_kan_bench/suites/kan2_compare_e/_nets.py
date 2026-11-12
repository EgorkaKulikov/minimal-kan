"""Networks of the kan2 network comparisons (former experiments/kan2/scripts/ec2_nets.py) on minimal_kan.nn /
minimal_kan.baselines: [1,1] one edge (n = 10, 12 coefficients) and [2,R,1] as ES5 A3 (n = 6, 8 coefficients).

Variants: B (Poly, coef), nodal theta / interp (Poly, param='nodal'), spec (theta*) / spec_hat (theta-hat,
[1,1] only), competitors CB3, CHEB, RBF, FOURIER (both layers at [2,R,1]), MLP (ES5, [2,R,1] only).
Init ml-13: coef/nodal share c in the B coefficient space (nodal v = values of the same coef edge at the QI
points); all other variants N(0, 0.1^2) from one generator per seed (common.pde_train.rand_init, the former
es5-style draw over the trainable parameters in order).
"""
from __future__ import annotations

from ...common._lib_internals import edge_slots, group_tau

import math
import statistics

import torch.nn as nn

from minimal_kan.baselines import factories as F
from minimal_kan.basis import Poly
from minimal_kan.nn import EdgeSpec, KANLayer

from ...common import pde_models as M
from ...common import pde_train as T5
from . import _targets as G

FAIL, FLOOR = 0.5, 1e-13       # A-17 failure threshold; ml-8 resolution of the max/min spread
NINT = {1: 10, 2: M.N1}        # 12 / 8 coefficients per edge
COMP = {1: dict(CB3=lambda a, b: F.kan2_cubic_bspline(9, a, b), CHEB=lambda a, b: F.kan2_chebyshev(11, a, b),
                RBF=lambda a, b: F.kan2_rbf(12, a, b), FOURIER=lambda a, b: F.kan2_fourier(6, a, b)),
        2: dict(CB3=lambda a, b: F.kan2_cubic_bspline(5, a, b), CHEB=lambda a, b: F.kan2_chebyshev(7, a, b),
                RBF=lambda a, b: F.kan2_rbf(8, a, b), FOURIER=lambda a, b: F.kan2_fourier(3, a, b))}
NODAL = ("theta", "interp")


def nodal_from(net, ref):
    """v of every nodal edge := values of the corresponding edge of ``ref`` at the QI points."""
    import torch
    with torch.no_grad():
        def ls(n):
            return [n.core] if isinstance(n.core, KANLayer) else list(n.core)
        for L, R in zip(ls(net), ls(ref)):
            for (q, p), (g, r) in edge_slots(L):
                L.params[g][r] = R.edge_function(q, p, group_tau(L, g))


def specs(gens, doms, n, var):
    pm = "nodal" if var in NODAL else "coef"
    return [EdgeSpec(g, n=n, a=lo, b=hi, param=pm, qi_kind=var if pm == "nodal" else "theta")
            for g, (lo, hi) in zip(gens, doms)]


def gens(S, var, th_hat=None):
    if var in ("B",) + NODAL:
        return [Poly()] * S["d"]
    if S["d"] == 2:
        return list(S["pb"].gen)
    th = th_hat if var == "spec_hat" else S["T"]["th"]
    return [G.generating(S["T"], th)]


def build(S, var, seed, th_hat=None, scale=1.0):
    """Network of variant ``var`` for setup ``S``; ``scale`` = 1 + eps multiplies the initial weights
    (rule 3g perturbation; for nodal variants it scales the coefficient net before the QI image)."""
    d, n = S["d"], NINT[S["d"]]
    if var == "mlp":
        return T5.build("mlp", S["pb"], S["Xtr"], *S["lohi"], seed, scale)
    if d == 1:
        a, b = S["T"]["a"], S["T"]["b"]
        io = ([-1.0], [a + b]) if S["cfg"].startswith("f2") and var.startswith("spec") else ([1.0], [0.0])
        core = (F.basis_kan_layer(1, 1, COMP[1][var](a, b), seed=seed) if var in COMP[1]
                else M.kan_layer(1, 1, specs(gens(S, var, th_hat), [(a, b)], n, var)))
    else:
        pb, (lo2, hi2) = S["pb"], S["lohi"]
        io, w = M.in_map(pb), 2 * pb.R
        if var in COMP[2]:
            mk = COMP[2][var]
            core = nn.Sequential(F.basis_kan_layer(2, w, [mk(lo, hi) for lo, hi in pb.dom], seed=seed),
                                 F.basis_kan_layer(w, 1, mk(lo2, hi2), seed=seed + 1))
        else:
            core = nn.Sequential(M.kan_layer(2, w, specs(gens(S, var), pb.dom, n, var)),
                                 M.kan_layer(w, 1, specs([Poly()], [(lo2, hi2)], n, var)[0]))
    net = M.Net(core, *io)
    if var in NODAL:
        nodal_from(net, build(S, "B", seed, scale=scale))
    else:
        T5.rand_init(net, seed, scale)
    return net


def n_params(net):
    return M.n_params(net)


def summary(recs):
    """Per-part summary of the former raw files (ec2_nets.summary)."""
    E = [r["E"] for r in recs if math.isfinite(r["E"])]
    ok, n = [r["E"] for r in recs if not r["fail"]], len(recs)
    hit = sum(r["reached"] for r in recs)
    return dict(n=n, S_tol_frac=hit / n, fail_frac=sum(r["fail"] for r in recs) / n,
                E_median=statistics.median(E) if E else None, E_min=min(E, default=None),
                E_max=max(E, default=None),
                spread_maxmin=max(ok) / max(min(ok), FLOOR) if ok else None, spread_resolution=FLOOR,
                unreached=None if hit else "unreachable within the budget (ml-16)")
