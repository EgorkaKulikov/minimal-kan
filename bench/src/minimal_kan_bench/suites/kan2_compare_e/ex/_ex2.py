"""EX2 = EC5 (former run_ex2.py, ex2_common.py, ex2_interp.py): ET(1,5) on [0, 4], [1,1], 12 coefficients per edge.

Variants: B, CB3, CHEB, RBF (c=1), RBFw (m=12, c* by validation), spec+-0.05, spec_hat_n (A-21 search on noisy
data sigma=0.01, n=4; data seed = (train seed-1)%5+1), FOURIER (K=6), mlp (training only), spec (theta*).
Training: Adam 3000 + LBFGS 25 with E_test checkpoints (suite module _train, the EC2 protocol); interpretability:
e_theta^fit (continuous formula fit), direct reading (spec only), STLSQ-oracle (secondary). Numerics verbatim.
Step times t_train / t_wall are recorded, never compared (EX2 timing goes to suite timing_e).
"""
from __future__ import annotations

import math
import statistics
import time

import numpy as np
import torch
import torch.nn as nn

from minimal_kan.baselines import basis_kan_layer
from minimal_kan.baselines.mlp import MLP, mlp_width_for_budget
from minimal_kan.basis import grid as grids
from minimal_kan.fit import lsq

from ....common import pde_models as M
from ....common import pde_train as T5
from ....common.pde_problems import DT, N_TR, SEED_DATA
from .. import _nets as N
from .. import _train as TR
from ..ec1 import _base as E
from ..ec1 import _cell as G
from ..ec1 import _pair as PR
from . import _rbfw as X
from . import _interp as XI

TS, NB = "ET:1,5", 12
VARS = ["B", "CB3", "CHEB", "RBF", "RBFw", "spec+0.05", "spec-0.05", "spec_hat_n", "FOURIER", "mlp", "spec"]
LSQV = [v for v in VARS if v != "mlp"]


def DSEED(s):
    return (s - 1) % 5 + 1


class Scale(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b

    def forward(self, x):
        return (2 * x - self.a - self.b) / (self.b - self.a)


def theta_n(T, tf, seed):
    x = grids.uniform(4, T["a"], T["b"])
    ys = PR.noisy(T["f"](tf), seed)
    return np.asarray(E.search(lambda z: G.resid(T["mk"](z, x), tf, ys), T["fam"])[0], float)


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

    def ev(t):
        return np.asarray(lsq.evaluate(B, c, t), float).reshape(-1)
    return dict(E=float(lsq.rel_l2(ev(S["tt"]), T["f"](S["tt"]))[0]), yf=ev(S["tf"]), yv=ev(S["tv"]))


def setup(ts=TS, ds=PR.SEEDS):
    T = G.target(ts)
    tf, tt = G.grids_for(T)
    tv = X.val_grid(T)
    X.check_grids(tv, tf, tt)
    a, b = T["a"], T["b"]
    t = a + (b - a) * torch.rand(N_TR, generator=torch.Generator().manual_seed(SEED_DATA), dtype=DT)

    def f(z):
        return torch.as_tensor(np.asarray(T["f"](z.numpy()), float), dtype=DT)
    te = torch.as_tensor(tt, dtype=DT)
    S = dict(d=1, cfg="ET15", ts=ts, T=T, tf=tf, tv=tv, tt=tt, Xtr=t[:, None], ytr=f(t), Xte=te[:, None], yte=f(te))
    S["c12"] = X.select_c(T, NB, tf, tv)[0]
    S["thn"] = {s: theta_n(T, tf, s) for s in ds}
    S["lsq"] = {v: fit(S, v) for v in LSQV if v != "spec_hat_n"}
    S["lsq"]["spec_hat_n"] = {s: fit(S, "spec_hat_n", s) for s in ds}
    src = {v: S["lsq"][v]["E"] for v in ("B", "CB3", "CHEB", "RBF", "RBFw")}          # A-44 (b): non-special
    S["tau_pre"] = max(2 * statistics.median(r["E"] for r in S["lsq"]["spec_hat_n"].values()), 1e-12)
    S["tau"], S["tau_src"] = max(2 * min(src.values()), 1e-12), src
    return S


def build(S, v, seed, scale=1.0):
    """Network of variant v; ``scale`` = 1 + eps multiplies the initial weights (rule 3g)."""
    a, b = S["T"]["a"], S["T"]["b"]
    if v == "mlp":
        torch.manual_seed(seed)
        w = mlp_width_for_budget(1, 1, 1, NB)
        w = int(w[0] if isinstance(w, tuple) else w)
        net = nn.Sequential(Scale(a, b), MLP([1, w, 1], "tanh")).to(DT)
        if scale != 1.0:
            T5.scale_params(net, scale)
        return net
    if v == "RBFw":
        net = M.Net(basis_kan_layer(1, 1, basis(S, v, seed), seed=seed), [1.0], [0.0])
        T5.rand_init(net, seed, scale)
        return net
    if v in N.COMP[1] or v == "B":
        return N.build(S, v, seed, scale=scale)
    return N.build(S, "spec_hat", seed, th_hat=th(S, v, seed), scale=scale)


def interp(S, yf, yv, v, seed):
    return XI.interp(S, yf, yv, v, th(S, v, seed) if v in XI.SPECV else None)


def s_at(cp, tau):
    c = next((c for c in cp if c[2] <= tau), None)
    return None if c is None else ([c[1], 0] if c[0] == "adam" else [T5.ADAM_STEPS, c[1]])


def lsq_records(S, vs=LSQV):
    """Former lsq_part: one record per variant (spec_hat_n: per data seed)."""
    out = []
    for v in [v for v in vs if v in S["lsq"]]:
        for s in (sorted(S["thn"]) if v == "spec_hat_n" else [None]):
            r = S["lsq"][v][s] if s else S["lsq"][v]
            out.append(dict(variant=v, data_seed=s, E_lsq=r["E"], **interp(S, r["yf"], r["yv"], v, s or 1)))
    return out


def train_record(S, v, s, scale=1.0):
    """Former train_part, one (variant, seed) record."""
    t0, r = time.time(), dict(variant=v, seed=s, data_seed=DSEED(s) if v == "spec_hat_n" else None)
    try:
        net = build(S, v, s, scale)
        r["n_params"] = sum(p.numel() for p in net.parameters() if p.requires_grad)
        cp, st, tt, status = TR.train(net, S)
        with torch.no_grad():
            def ev(t):
                return net(torch.as_tensor(t, dtype=DT)[:, None]).reshape(-1).numpy()
            yf, yv = ev(S["tf"]), ev(S["tv"])
        r.update(E=cp[-1][2] if cp else math.nan, status=status, reached=st is not None, s_adam=st and st[0],
                 k_lbfgs=st and st[1], s_pre=s_at(cp, S["tau_pre"]), t_train=tt, checkpoints=cp,
                 **interp(S, yf, yv, v, s))
    except Exception as e:                                # noqa: BLE001
        r.update(status="error", error=repr(e)[:200], E=math.nan, reached=False)
    r["t_wall"] = time.time() - t0
    return r


def doc_fields(S):
    """Run-level fields of the former EX2 json (e_fit_exact, tau_t, tau_pre, c12, theta_n)."""
    return dict(e_fit_exact=XI.formula(S, S["T"]["f"](S["tf"]))["e_theta_fit"], tau_t=S["tau"], tau_src=S["tau_src"],
                tau_pre=S["tau_pre"], c12=S["c12"], theta_n={str(k): v.tolist() for k, v in S["thn"].items()})
