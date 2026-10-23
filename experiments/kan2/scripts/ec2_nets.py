"""EC2 networks (plan p2): [1,1] one edge, n=10 (12 coefficients); [2,R,1] as ES5 A3 (n=6, 8 coefficients).
B, QI theta / interp (layers.py, param='nodal', Poly), spec theta* | theta-hat ([1,1]), CB3, CHEB, RBF, FOURIER
(both layers at [2,R,1]), MLP (ES5). Init ml-13: coef/nodal share c in the B coefficient space, nodal v =
values of the same coef edge at the QI points (QI image of c); others: N(0, 0.1^2) of the same seed."""
import math, statistics
import torch
import torch.nn as nn
import ec2_common as C
from minimal_kan.kan2.layers import KANLayer2, EdgeSpec
from minimal_kan.kan2.generating import Poly
from minimal_kan.kan2 import competitors as K
from minimal_kan.kan2.competitor_nets import BasisKANLayer
M, T5, G = C.M, C.T5, C.G
FAIL, FLOOR = 0.5, 1e-13       # A-17 failure threshold; ml-8 resolution of the max/min spread
COMP = {1: dict(CB3=lambda a, b: K.CubicBSplineBasis(9, a, b), CHEB=lambda a, b: K.ChebyshevBasis(11, a, b),
                RBF=lambda a, b: K.GaussianRBFBasis(12, a, b), FOURIER=lambda a, b: G.FOU(6, a, b)),
        2: dict(CB3=lambda a, b: K.CubicBSplineBasis(5, a, b), CHEB=lambda a, b: K.ChebyshevBasis(7, a, b),
                RBF=lambda a, b: K.GaussianRBFBasis(8, a, b), FOURIER=lambda a, b: G.FOU(3, a, b))}


@torch.no_grad()
def rand_init(net, seed):
    g = torch.Generator().manual_seed(int(seed))
    for nm, p in net.named_parameters():
        if p.requires_grad and "basis" not in nm:
            p.copy_(T5.INIT_STD * torch.randn(p.shape, generator=g, dtype=p.dtype))


@torch.no_grad()
def nodal_from(net, ref):
    ls = lambda n: [n.core] if isinstance(n.core, KANLayer2) else list(n.core)  # noqa: E731
    for L, R in zip(ls(net), ls(ref)):
        for (q, p), (g, r) in L._where.items():
            L.params[g][r] = R.edge_function(q, p, getattr(L, "_tau%d" % g))


def specs(gens, doms, n, var):
    pm = "nodal" if var in ("theta", "interp") else "coef"
    return [EdgeSpec(g, n=n, a=lo, b=hi, param=pm, qi_kind=var if pm == "nodal" else "theta")
            for g, (lo, hi) in zip(gens, doms)]


def gens(S, cfg, var):
    if var in ("B", "theta", "interp"):
        return [Poly()] * S["d"]
    if S["d"] == 2:
        return list(S["pb"].gen)
    th = C.theta_hat(cfg) if var == "spec_hat" else S["T"]["th"]
    return [G.E.FAM[S["T"]["fam"]](*map(float, th))]


def build(S, cfg, var, seed):
    d, n = S["d"], C.NINT[S["d"]]
    if var == "mlp":
        return T5.build("mlp", S["pb"], S["Xtr"], *S["lohi"], seed)
    if d == 1:
        a, b = S["T"]["a"], S["T"]["b"]
        io = ([-1.0], [a + b]) if cfg.startswith("f2") and var.startswith("spec") else ([1.0], [0.0])
        core = (BasisKANLayer(1, 1, COMP[1][var](a, b), seed=seed) if var in COMP[1]
                else KANLayer2(1, 1, specs(gens(S, cfg, var), [(a, b)], n, var)))
    else:
        pb, (lo2, hi2) = S["pb"], S["lohi"]
        io, w = M.in_map(pb), 2 * pb.R
        if var in COMP[2]:
            mk = COMP[2][var]
            core = nn.Sequential(BasisKANLayer(2, w, [mk(lo, hi) for lo, hi in pb.dom], seed=seed),
                                 BasisKANLayer(w, 1, mk(lo2, hi2), seed=seed + 1))
        else:
            core = nn.Sequential(KANLayer2(2, w, specs(gens(S, cfg, var), pb.dom, n, var)),
                                 KANLayer2(w, 1, specs([Poly()], [(lo2, hi2)], n, var)[0]))
    net = M.Net(core, *io)
    if var in ("theta", "interp"):
        nodal_from(net, build(S, cfg, "B", seed))
    else:
        rand_init(net, seed)
    return net


def summary(recs):
    E = [r["E"] for r in recs if math.isfinite(r["E"])]
    ok, n = [r["E"] for r in recs if not r["fail"]], len(recs)
    hit = sum(r["reached"] for r in recs)
    return dict(n=n, S_tol_frac=hit / n, fail_frac=sum(r["fail"] for r in recs) / n,
                E_median=statistics.median(E) if E else None, E_min=min(E, default=None), E_max=max(E, default=None),
                spread_maxmin=max(ok) / max(min(ok), FLOOR) if ok else None, spread_resolution=FLOOR,
                unreached=None if hit else "unreachable within the budget (ml-16)")


def protocol(d, every):
    return dict(adam_steps=T5.ADAM_STEPS, adam_lr=T5.ADAM_LR, lbfgs=T5.LBFGS_KW, lbfgs_step_calls=T5.LBFGS_CALLS,
                init_std=T5.INIT_STD, checkpoint_every_adam=every, n_tr=C.N_TR, seed_data=C.SEED_DATA,
                intervals=C.NINT[d], init="ml-13 (ec2_nets docstring); mlp as ES5",
                failure="A-17: E>=0.5 or non-finite", torch_num_threads=torch.get_num_threads())
