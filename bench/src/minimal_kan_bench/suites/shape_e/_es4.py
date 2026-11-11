"""ES4 shape-parameter regimes (former experiments/kan2/scripts/es4_lib.py + run_es4.run_config).

Regime 1: detuned shape parameter (deltas) in collocation; S4-a slopes. Regime 2: estimate from data
by validation (ES2 scheme, n=4). Regime 3: estimate from the collocation residual by variable
projection J(th) (+ data rows weighted mu). Negative control: residual only (mu=0, no data).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from minimal_kan.fit import lsq

from ...common import ode as C
from ...common.ode import solve as _solve
from ...common.ode_exact import WD, ZETA, es1_exact, problem
from . import _core as E

N_TE, N_ET, N_EST, W_BC = 32, 16, 4, 10.0
KEEP = ("E", "E_layer", "E0", "E0_layer", "cond")
K, SIGS, MUS = 200, [0., .01], [1., 100.]
DELTAS = [-.15, -.05, -.01, 0., .01, .05, .15]


def prob(pid, eps=None, gname="uniform"):
    if pid in ("f1", "f2"):
        u, du, f = es1_exact(pid, eps)
        tl = max(0.0, 1 - 3 * eps * math.log(1 / eps))
        P = dict(a=0., b=1., co=lambda t: (0., 1., -eps), f=f, bc=[(0., 0, 0.), (1., 0, 0.)],
                 u=u, du=du, d2u=None, fam="TE", th=np.array([1 / eps]), layers=[(tl, 1.)], tl=tl)
        x = C.grid(gname, N_TE, eps)
    else:   # ES3(b): u''+2 zeta u'+w0^2 u=0 on [0,4], u in V_ET(zeta, w_d)
        P = dict(problem("b"), fam="ET", th=np.array([ZETA, WD]), layers=[], tl=None)
        x = C.grid("uniform", N_ET, None, 0., 4.)
    g, T = P["fam"], C.test_grid(P["a"], P["b"], P["layers"])
    prm = lambda th: {"lam": th[0]} if g == "TE" else {"alpha": th[0], "beta": th[1]}  # noqa: E731
    xe = C.grid("uniform", N_EST, None, P["a"], P["b"])      # regime 2: ES2 scheme, n=4
    P.update(x=x, T=T, cp=C.colloc(x, "quarter"),
             masks={"E_layer": T >= P["tl"]} if P["tl"] is not None else {},
             mk=lambda th: C.basis(g, x, prm(th)), mk_est=lambda th: C.basis(g, xe, prm(th)))
    return P


def solve(P, th):
    r = _solve(P["mk"](th), P["co"], lambda t: P["f"](C.np_(t)), P["bc"], P["cp"],
               P["u"], P["du"], P["d2u"], P["T"], P["masks"])
    return {k: r[k] for k in KEEP if k in r}


def vp(P, th, dat, mu):
    """J(th) = min_c ||R c - y||^2; rows: collocation (unit l2)/sqrt(M), BC (unit)*W_BC, data*sqrt(mu/K_fit)."""
    B, cp = P["mk"](th), P["cp"]
    a = [np.broadcast_to(C.np_(v), (len(cp),)) for v in P["co"](torch.as_tensor(cp))]
    A = sum(a[k][:, None] * lsq.design(B, cp, k) for k in range(3))
    r = np.broadcast_to(P["f"](cp), (len(cp),)).astype(float)
    nr = np.linalg.norm(A, axis=1) * math.sqrt(len(cp))
    Ab = np.stack([lsq.design(B, [t0], k)[0] for t0, k, _ in P["bc"]])
    nb = np.linalg.norm(Ab, axis=1) / W_BC
    rows, rhs = [A / nr[:, None], Ab / nb[:, None]], [r / nr, np.array([v for *_, v in P["bc"]]) / nb]
    if mu > 0:
        s = math.sqrt(mu / len(dat[0]))
        rows.append(lsq.design(B, dat[0]) * s)
        rhs.append(dat[1] * s)
    R, y = np.vstack(rows), np.concatenate(rhs)
    c = np.linalg.lstsq(R, y, rcond=1e-13)[0]
    return float(np.sum((R @ c - y) ** 2)), c, B


def errs(P, B, c):
    uh, ue = lsq.evaluate(B, c, P["T"]), P["u"](P["T"])
    r = {"E": lsq.rel_l2(uh, ue)[0]}
    r.update({k: lsq.rel_l2(uh[m], ue[m])[0] for k, m in P["masks"].items()})
    return r


def mode1(P, deltas):
    out = []
    for i in range(len(P["th"])):
        for d in deltas:
            if d == 0 and i > 0:
                continue
            th = P["th"].copy()
            th[i] *= 1 + d
            out.append(dict(mode=1, axis=i, delta=d, th=th.tolist(), **solve(P, th)))
    return out


def slopes(m1):
    """S4-a: log|E(d)-E(0)| vs log|d| between |d|=1% and 5%, per axis and sign."""
    b, s = next(r for r in m1 if r["delta"] == 0), {}
    for i in sorted({r["axis"] for r in m1}):
        for sg, key in ((g, k) for g in (1, -1) for k in ("E", "E0")):
            e = {round(abs(r["delta"]), 4): abs(r[key] - b[key]) for r in m1
                 if r["axis"] == i and r["delta"] * sg > 0}
            ok = min(e.get(.01, 0), e.get(.05, 0)) > 1e-13
            s[f"ax{i}{'+-'[sg < 0]}_{key}"] = math.log(e[.05] / e[.01]) / math.log(5) if ok else None
    return s


def est(P, th, **kw):
    return dict(th=th.tolist(), e_th=np.abs(th / P["th"] - 1).tolist(), **kw)


def run_config(pid, eps, gname, sigs=SIGS, seeds=E.SEEDS, mus=MUS, deltas=DELTAS):
    P = prob(pid, eps, gname)
    t0 = time.perf_counter()
    m1 = mode1(P, deltas)
    out = dict(exp="ES4", prob=pid, eps=eps, grid=gname, th_true=P["th"].tolist(), mode1=m1,
               slopes=slopes(m1), mode2=[], mode3=[])
    if pid != "f1":
        th, J, nev = E.search(lambda th: vp(P, th, None, 0.)[0], P["fam"])
        out["neg_control"] = est(P, th, J=J, J_true=vp(P, P["th"], None, 0.)[0],
                                 **E.ST.quality(lambda t: vp(P, t, None, 0.)[0], J, P["th"]),
                                 n_eval=nev, **solve(P, th))
        su = float(abs(P["u"](P["T"])).max())
        for sg in sigs:
            for sd in seeds:
                parts = E.data(P["u"], P["a"], P["b"], K, sg, sd, su)
                Lv = E.val_loss(P["mk_est"], *parts[:2])
                th, v, nev = E.search(Lv, P["fam"])
                out["mode2"].append(est(P, th, sigma=sg, seed=sd, val_err=v,
                                        **E.ST.quality(Lv, v, P["th"]), **solve(P, th)))
                for mu in mus:
                    Jm = lambda t, mu=mu: vp(P, t, parts[0], mu)[0]  # noqa: E731
                    th, J, nev = E.search(Jm, P["fam"])
                    q = E.ST.quality(Jm, J, P["th"])
                    J, c, B = vp(P, th, parts[0], mu)
                    rc = solve(P, th)
                    out["mode3"].append(est(P, th, mu=mu, sigma=sg, seed=sd, J=J, **q, **{
                        "joint_" + k: v for k, v in errs(P, B, c).items()},
                        colloc_E=rc["E"], colloc_E_layer=rc.get("E_layer")))
    out["t_sec"] = time.perf_counter() - t0
    return out


def configs(pid):
    """Former run_es4.main: ET -> one config; f1/f2 -> eps {1e-2,1e-3} x grid {uniform, shishkin_right}."""
    if pid == "ET":
        return [(None, "uniform")]
    return [(e, g) for e in (1e-2, 1e-3) for g in ("uniform", "shishkin_right")]
