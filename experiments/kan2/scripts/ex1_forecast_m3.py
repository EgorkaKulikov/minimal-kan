# -*- coding: utf-8 -*-
"""A-47 N3 (plan rule M3, A-45): EX1 forecast for theta-hat_n cells; c of RBF-w chosen on NOISY validation of the same
data seed q (fit values ec1_dense.noisy(f(tf), q), validation ec1_dense.noisy(f(tv), VOFF+q), sigma=0.01 ||f||_inf);
coefficients and E on exact data (as ex1_rbfw.record). Probe targets outside hypothesis cells (transfer as -EX-p2);
theta-hat_n per seed: raw/EC1-all.json; sign paired by q. Run: ex1_forecast.py --noisy"""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import sys, json, math, time
from pathlib import Path
import numpy as np
K2 = _P.REPO; sys.path[:0] = [str(_P.SCRIPTS), str(_P.SRC)]
import ec1_common as EC                                   # noqa: E402
import ec1_dense as D                                     # noqa: E402
from ex1_rbfw import VOFF                                 # noqa: E402
from minimal_kan.kan2 import lsq                                      # noqa: E402
from minimal_kan.kan2.competitors import GaussianRBFBasis as RBF      # noqa: E402
OUT = _P.RAW / "probe/EX1-forecast-M3.txt"; L = []; P = L.append; T0 = time.time()
LEV = sorted({int(4 * 64 ** (k / 15) + 1e-9) for k in range(16)}); CG = [.5, .75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16]
TA, INF = ((1e-4, "E@0.0001"), (1e-6, "E@1e-06")), math.inf
ev = lambda fn, t: np.asarray(fn(__import__("torch").as_tensor(t)), float).ravel()   # noqa: E731


def fit(m, a, b, w, tf, y):
    A = lsq.design(RBF(m, a, b, width=w), tf); co, _, rk, sv = np.linalg.lstsq(A, y, rcond=1e-13)
    return co, rk < m or sv[0] / sv[-1] > 1e12


def ntol(N, E, I, tau):                                   # A-28 (a), as ex1_forecast.ntol(..., a28=1)
    for i in range(len(N)):
        if E[i] <= tau and all(E[j] <= tau or I[j] for j in range(i + 1, len(N))):
            return N[i]


def scan(s, q):
    T = EC.target(s); a, b = T["a"], T["b"]; tf, tt = EC.grids_for(T)
    tv = np.unique(np.concatenate([a + (np.arange(1000) + 1 / 3) * (b - a) / 1000] +
                                  [l + (np.arange(500) + 1 / 3) * (r - l) / 500 for l, r in T["layers"]]))
    yf, yv, yt = ev(T["f"], tf), ev(T["f"], tv), ev(T["f"], tt)
    nf, nv = (yf, yv) if q is None else (D.noisy(yf, q), D.noisy(yv, VOFF + q))
    N, E, I, CS = [], [], [], []
    for Lv in LEV:
        m = Lv - 1
        if m < 3:
            continue
        ws = [cc * (b - a) / (m - 1) for cc in CG]
        rs = [lsq.rel_l2(lsq.evaluate(RBF(m, a, b, width=w), fit(m, a, b, w, tf, nf)[0], tv), nv)[0] for w in ws]
        e0 = min(rs); i = min(k for k, e in enumerate(rs) if e <= e0 * (1 + 1e-3))
        co, ill = fit(m, a, b, ws[i], tf, yf)
        N.append(Lv); E.append(lsq.rel_l2(lsq.evaluate(RBF(m, a, b, width=ws[i]), co, tt), yt)[0]); I.append(ill); CS.append(CG[i])
    return {k: ntol(N, E, I, tau) for tau, k in TA}, CS


def cen(ns, nx):                                          # as ex1_forecast.cen (EC1 censoring)
    if ns is None:
        return "н/с" if nx is None else "LOSS"
    if 2 * ns <= 256 and (nx is None or nx >= 2 * ns):
        return "WIN"
    return "н/с" if nx is None else f"A-4 ({nx}/{ns})" + (" плотн." if 1.5 <= nx / ns <= 2.5 else "")


def sgn(ps, px):                                          # A-47 n1: paired by data seed q, one-sided, ties dropped
    J = lambda v: INF if v is None else v                 # noqa: E731
    w = sum(J(a) < J(b) for a, b in zip(ps, px)); n = w + sum(J(a) > J(b) for a, b in zip(ps, px))
    return w, n, (sum(math.comb(n, k) for k in range(w, n + 1)) / 2 ** n if n >= 5 else None)


MAP = {"EP:2,7": "EP:1.5,5", "ET:1,5": "ET:0.7,4", "TE:20": "f2:0.03"}
G = {(p["target"], p["par"]): p for p in json.load(open(_P.RAW / "EC1-all.json"))["pairs"]}
P("# EX1 forecast, rule M3 (A-45, A-47 N3; before freeze): RBF-w c on noisy validation of data seed q (sigma=0.01, "
  "val seed %d+q); coefficients, E exact; N_tol A-28; theta-hat_n from EC1-all.json" % VOFF)
FC = {}
for s in sorted(set(MAP.values())):
    ex, ce = scan(s, None); ns = {q: scan(s, q) for q in D.SEEDS}; FC[s] = {k: [ns[q][0][k] for q in D.SEEDS] for _, k in TA}
    P(f"{s}: exact val {ex}; noisy per seed q={list(D.SEEDS)}: " + "; ".join(f"{k} {FC[s][k]}" for _, k in TA)
      + f"; c* exact {ce}; c* q=1 {ns[1][1]}")
P("| цель | τ | θ̂ₙ по зёрнам (мед.) | RBF-w_n по зёрнам (мед.) | r | знак (поб./неничейн., p) | прогноз |")
P("|---|---|---|---|---|---|---|")
for tg, s in MAP.items():
    for tau, k in TA:
        h = G[(tg, "spec_hat_n")]["summary"][k]; ps, px = h["per_seed"], FC[s][k]; nh, nx = h["N_tol"], D.med(px)
        w, n, p = sgn(ps, px); c = cen(nh, nx)
        o = c if c != "WIN" else "WIN" if p is not None and p <= .05 else "не проверяема (<5)" if p is None else f"A-4 (знак p={p:.3g})"
        r = "—" if nh is None or nx is None else f"{nx / nh:.2f}"
        P(f"| {tg} | {tau:g} | {ps} ({nh}) | {px} ({nx}) | {r} | {w}/{n}, p={'—' if p is None else f'{p:.3g}'} | {o} |")
P(f"TIME {time.time() - T0:.1f} s")
OUT.write_text("\n".join(L) + "\n", encoding="utf-8"); print(OUT.read_text())
