# -*- coding: utf-8 -*-
"""EX2 = EC5 common (plan -EX-p3.md, -p4.md; A-41): ET(1,5) on [0,4], [1,1], 12 coefficients per edge (EC2 [1,1]).
Variants: B, CB3, CHEB, RBF (c=1), RBFw (m=12, c* by validation, +1 in report), spec+-0.05, spec_hat_n (A-21 search on
noisy data sigma=0.01, n=4, A-30; data seed = (train seed-1)%5+1; n=10, +dim theta in report), FOURIER (K=6, control),
mlp (training only), spec (theta*, upper bound). S['tau'] = 2 min E_lsq(12) non-special (A-44 b): reached flag only, descriptive; outcome: pairwise tau (A-45).
interp: STLSQ-oracle (es2_stlsq, A-22/23) on the model function (fit grid tf, validation grid tv): cls_ok, e_theta =
|theta~-theta*|/|theta*|, theta~ = (k, m) of the largest |coef| cos/sin term of the refined stage."""
import statistics, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ec2_common as C, ec2_nets as N, ec1_dense as D, ex1_rbfw as X, es2_stlsq as ST   # noqa: E401,E402
from minimal_kan.kan2 import lsq                                                      # noqa: E402
from minimal_kan.kan2.layers import KANLayer2                                         # noqa: E402
from minimal_kan.kan2.generating import Poly                                          # noqa: E402
from minimal_kan.kan2.competitor_nets import BasisKANLayer, MLP, mlp_width_for_budget  # noqa: E402
G, M = C.G, C.M
TS, NB = "ET:1,5", 12
VARS = ["B", "CB3", "CHEB", "RBF", "RBFw", "spec+0.05", "spec-0.05", "spec_hat_n", "FOURIER", "mlp", "spec"]
LSQV = [v for v in VARS if v != "mlp"]
DSEED = lambda s: (s - 1) % 5 + 1                                         # noqa: E731


class Scale(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b

    def forward(self, x):
        return (2 * x - self.a - self.b) / (self.b - self.a)


def theta_n(T, tf, seed):
    x = G.grids.uniform(4, T["a"], T["b"])
    ys = D.noisy(T["f"](tf), seed)
    return np.asarray(G.E.search(lambda z: G.resid(T["mk"](z, x), tf, ys), T["fam"])[0], float)


def th(S, v, seed=1):
    t0 = S["T"]["th"]
    return S["thn"][DSEED(seed)] if v == "spec_hat_n" else {"spec": t0, "spec+0.05": 1.05 * t0, "spec-0.05": .95 * t0}[v]


def basis(S, v, seed=1):
    T = S["T"]
    if v in N.COMP[1]:
        return N.COMP[1][v](T["a"], T["b"])
    if v == "RBFw":
        return X.basis(T, NB, S["c12"])
    return G.make("B" if v == "B" else "spec", NB, T, None if v == "B" else th(S, v, seed))[0]


def fit(S, v, seed=1):
    T, B = S["T"], basis(S, v, seed)
    c, _ = lsq.fit_edge(B, S["tf"], T["f"](S["tf"]))
    ev = lambda t: np.asarray(lsq.evaluate(B, c, t), float).reshape(-1)  # noqa: E731
    return dict(E=float(lsq.rel_l2(ev(S["tt"]), T["f"](S["tt"]))[0]), yf=ev(S["tf"]), yv=ev(S["tv"]))


def setup(ts=TS, ds=D.SEEDS):
    T = G.target(ts)
    tf, tt = G.grids_for(T)
    tv = X.val_grid(T)
    X.check_grids(tv, tf, tt)
    a, b = T["a"], T["b"]
    t = a + (b - a) * torch.rand(C.N_TR, generator=torch.Generator().manual_seed(C.SEED_DATA), dtype=C.DT)
    f = lambda z: torch.as_tensor(np.asarray(T["f"](z.numpy()), float), dtype=C.DT)  # noqa: E731
    te = torch.as_tensor(tt, dtype=C.DT)
    S = dict(d=1, ts=ts, T=T, tf=tf, tv=tv, tt=tt, Xtr=t[:, None], ytr=f(t), Xte=te[:, None], yte=f(te))
    S["c12"] = X.select_c(T, NB, tf, tv)[0]
    S["thn"] = {s: theta_n(T, tf, s) for s in ds}
    S["lsq"] = {v: fit(S, v) for v in LSQV if v != "spec_hat_n"}
    S["lsq"]["spec_hat_n"] = {s: fit(S, "spec_hat_n", s) for s in ds}
    src = {v: S["lsq"][v]["E"] for v in ("B", "CB3", "CHEB", "RBF", "RBFw")}          # A-44 (b): non-special
    S["tau_pre"] = max(2 * statistics.median(r["E"] for r in S["lsq"]["spec_hat_n"].values()), 1e-12)
    S["tau"], S["tau_src"] = max(2 * min(src.values()), 1e-12), src
    return S


def build(S, v, seed):
    a, b = S["T"]["a"], S["T"]["b"]
    if v == "mlp":
        torch.manual_seed(seed)
        w = mlp_width_for_budget(1, 1, 1, NB)
        w = int(w[0] if isinstance(w, tuple) else w)
        return nn.Sequential(Scale(a, b), MLP([1, w, 1])).to(C.DT)
    if v in N.COMP[1] or v == "RBFw":
        core = BasisKANLayer(1, 1, basis(S, v, seed), seed=seed)
    else:
        gen = Poly() if v == "B" else G.E.FAM["ET"](*map(float, th(S, v, seed)))
        core = KANLayer2(1, 1, N.specs([gen], [(a, b)], NB - 2, "coef"))
    net = M.Net(core, [1.0], [0.0])
    N.rand_init(net, seed)
    return net


def interp(S, yf, yv):
    T = S["T"]
    o = ST.stlsq_variant(dict(T, df=T["d1"]), ((S["tf"], yf), (S["tv"], yv), (S["tt"], None)), True)["refined"]
    cs = [q for q in o["terms"] if q[0] in "cs"]
    k, m = max(cs, key=lambda q: abs(q[3]))[1:3] if cs else (None, None)
    e = None if k is None else float(np.hypot(k - T["th"][0], m - T["th"][1]) / np.linalg.norm(T["th"]))
    return dict(cls_ok=bool(o["cls_ok"]), e_theta=e, n_terms=o["n_terms"], val_err=o["val_err"], terms=o["terms"])
