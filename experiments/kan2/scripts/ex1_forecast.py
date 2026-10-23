# -*- coding: utf-8 -*-
"""EX1 forecast (-EX-p2): RBF-w N_tol on probe targets (EC1-all.json sides) -> raw/probe/EX1-forecast.txt; --noisy: M3"""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import sys, json, time, statistics as st
from pathlib import Path
import numpy as np
K2 = _P.REPO; sys.path[:0] = [str(_P.SCRIPTS), str(_P.SRC)]
import ec1_common as EC                                   # noqa: E402
from minimal_kan.kan2 import lsq                                      # noqa: E402
from minimal_kan.kan2.competitors import GaussianRBFBasis as RBF      # noqa: E402
if "--noisy" in sys.argv:  # A-47 N3, rule M3
    import ex1_forecast_m3  # noqa: F401
    sys.exit(0)
OUT = _P.RAW / "probe/EX1-forecast.txt"; L = []; P = L.append; T0 = time.time()
LEV = sorted({int(4 * 64 ** (k / 15) + 1e-9) for k in range(16)}); CG = [.5, .75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16]
ev = lambda fn, t: np.asarray(fn(__import__("torch").as_tensor(t)), float).ravel()
def fit(m, a, b, w, tf, yf):
    A = lsq.design(RBF(m, a, b, width=w), tf); co, _, rk, sv = np.linalg.lstsq(A, yf, rcond=1e-13)
    return co, rk < m or sv[0] / sv[-1] > 1e12
def ntol(N, E, I, tau, a28):
    for i in range(len(N)):
        if E[i] <= tau and all(E[j] <= tau or (a28 and I[j]) for j in range(i + 1, len(N))):
            return N[i]
TA = [1e-2, 1e-4, 1e-6, 1e-8]; FC = {}
P("# EX1 forecast (draft). RBF-w, N_par=m+1, c grid %s, val grid a+(i+1/3)h (1000 + 500/layer)" % CG)
for s in ("f2:0.03", "ET:0.7,4", "EP:1.5,5"):
    T = EC.target(s); a, b = T["a"], T["b"]; tf, tt = EC.grids_for(T)
    tv = np.unique(np.concatenate([a + (np.arange(1000) + 1 / 3) * (b - a) / 1000] +
                                  [l + (np.arange(500) + 1 / 3) * (r - l) / 500 for l, r in T["layers"]]))
    yf, yv, yt = ev(T["f"], tf), ev(T["f"], tv), ev(T["f"], tt); N, E, I, CS = [], [], [], []
    for Lv in LEV:
        m = Lv - 1
        if m < 3: continue
        rs = []
        for cc in CG:
            w = cc * (b - a) / (m - 1); co, ill = fit(m, a, b, w, tf, yf); B_ = RBF(m, a, b, width=w)
            rs.append((lsq.rel_l2(lsq.evaluate(B_, co, tv), yv)[0], cc, co, ill, B_))
        e0 = min(r[0] for r in rs); sel = min((r for r in rs if r[0] <= e0 * (1 + 1e-3)), key=lambda r: r[1])
        Et = lsq.rel_l2(lsq.evaluate(sel[4], sel[2], tt), yt)[0]; N.append(Lv); E.append(Et); I.append(sel[3]); CS.append(sel[1])
        if s == "ET:0.7,4" and Lv == 16:
            yh = ev(lambda q: lsq.evaluate(sel[4], sel[2], q), tt); own = np.linalg.norm(yh - yt) / np.linalg.norm(yt)
            P(f"norm check ET:0.7,4 N=16: lsq.rel_l2 {Et:.6e}, own discrete L2 {own:.6e}, diff {abs(Et - own):.1e}")
    FC[s] = {tau: (ntol(N, E, I, tau, 0), ntol(N, E, I, tau, 1)) for tau in TA}
    P(f"{s}: c* {CS}; c_edge {sum(cc == CG[-1] for cc in CS)}/{len(CS)}; ill {sum(I)}/{len(I)}; Ntol strict/A-28 " +
      "; ".join(f"{tau:g}: {FC[s][tau][0]}/{FC[s][tau][1]}" for tau in TA))
D = json.load(open(_P.RAW / "EC1-all.json"))["pairs"]; G = {(q["target"], q["par"]): q for q in D}
r1 = [x for x in G[("ET:1,5", "RBF")]["records"] if x["N"] == 16 and not x["aux"]][0]
B1 = RBF(16, 0., 4.); T = EC.target("ET:1,5"); tf, tt = EC.grids_for(T)
co = lsq.fit_edge(B1, tf, ev(T["f"], tf))[0].numpy(); e1 = lsq.rel_l2(lsq.evaluate(B1, co, tt), ev(T["f"], tt))[0]
P(f"control RBF c=1 m=16 ET:1,5: recomputed {e1:.6e}, EC1-all.json {r1['E']:.6e}, rel diff {abs(e1 / r1['E'] - 1):.1e}")
MAP = {"f2:0.01": "f2:0.03", "f2:0.001": "f2:0.03", "TE:20": "f2:0.03", "ET:0.5,3": "ET:0.7,4", "ET:1,5": "ET:0.7,4",
       "es3b": "ET:0.7,4", "EP:2,7": "EP:1.5,5"}
def cen(ns, nx):
    if ns is None: return "н/с" if nx is None else "LOSS"
    if 2 * ns <= 256 and (nx is None or nx >= 2 * ns): return "WIN"
    if nx is None: return "н/с"
    return f"A-4 ({nx}/{ns})" + (" плотн." if 1.5 <= nx / ns <= 2.5 else "")
P("| цель | τ | RBF-w (проба) | δ=+0.05 | δ=−0.05 | θ̂/θ̂ₙ | против RBF-w δ+ / δ− / θ̂ |")
P("|---|---|---|---|---|---|---|")
for tg in sorted({q["target"] for q in D}):
    for tau, kk in ((1e-4, "E@0.0001"), (1e-6, "E@1e-06")):
        nx = FC[MAP[tg]][tau][1] if tg in MAP else None
        sd = [G[(tg, p)]["summary"][kk]["N_tol"] if (tg, p) in G else None for p in ("spec+0.05", "spec-0.05")]
        hp = "spec_hat" if tg.startswith("f2") else "spec_hat_n"; h = G.get((tg, hp)); nh = h["summary"][kk]["N_tol"] if h else None
        ps = h["summary"][kk].get("per_seed") if h else None
        out = " / ".join(cen(v, nx) for v in sd) + (" / " + cen(nh, nx) if h else "") if tg in MAP else "вне H-EC1, нет пробы"
        sg = f"; знак: {sum(1 for v in ps if v is not None and (nx is None or v < nx))}/5 зёрен" if ps else ""
        P(f"| {tg} | {tau:g} | {'>256' if tg in MAP and nx is None else (nx or '—')} | {sd[0] or '>256'} | {sd[1] or '>256'} | "
          f"{(nh or '>256') if h else '—'}{' ' + str(ps) if ps else ''} | {out}{sg} |")
P(f"TIME {time.time() - T0:.1f} s")
OUT.write_text("\n".join(L) + "\n", encoding="utf-8"); print(OUT.read_text())
