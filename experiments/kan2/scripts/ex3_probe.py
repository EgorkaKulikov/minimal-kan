# -*- coding: utf-8 -*-
"""EX3 probe (plan experiment-plan-EX-p5/-p6, draft): extended exact families for sepE, comp. Seed 11 (outside
hypothesis seeds 1-10), spec theta*, [2,2,1], [2,4,1]; edges from run_ec3.py --save-edges
(raw/probe/EC3x-EXprobe_<tg>.npz, 201 points per input). (i) exact members + synthetic exact representations,
(ii) informativeness vs alien functions, D^ext, S*, D^ext_all, D_plan(201 pts) vs JSON D (2001 pts)."""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import json, math
from pathlib import Path
import numpy as np
PR = (_P.RAW / "probe"); OUT = PR / "EX3-probe.txt"
L = []; P = L.append
x = np.linspace(0, math.pi, 201); t = np.linspace(0, 1, 201); f, g = np.sin(2 * x), np.exp(-4 * t)
TH = 1e-2; INF = 5 * TH; ex, sn, cs = np.exp, np.sin, np.cos
def d(phi, cols):
    phi = np.asarray(phi, float); den = np.linalg.norm(phi - phi.mean())
    A = np.column_stack([np.ones_like(phi)] + list(cols))
    return float(np.linalg.norm(phi - A @ np.linalg.lstsq(A, phi, rcond=None)[0]) / den)
FAM = {"sepE": {"A": {0: [f], 1: [g]}, "Q": {0: [ex(-f)], 1: [ex(-g)]},
                "QKt": {0: [ex(-f)], 1: [ex(-g), ex(g)]}, "QKx": {0: [ex(-f), ex(f)], 1: [ex(-g)]}},
       "comp": {"A": {0: [f], 1: [g]}, "P": {0: [sn(f), cs(f)], 1: [sn(g), cs(g)]},
                "PK": {0: [sn(f), cs(f), 1 / cs(f)]}}}          # PK: x only (A-41)
PLANF = {("sepE", "221"): ["A", "Q"], ("sepE", "241"): ["A", "Q"], ("comp", "221"): ["A"], ("comp", "241"): ["A", "Px"]}
PX = {"Px": {0: [sn(f), cs(f)]}}
AL = {0: {"x": x, "x2": x ** 2, "cosx": cs(x), "sin4x": sn(4 * x), "cos2x": cs(2 * x)},
      1: {"t": t, "t2": t ** 2, "sinpit": sn(np.pi * t), "cospit": cs(np.pi * t), "1/(1+t)": 1 / (1 + t), "e-2t": ex(-2 * t)}}
def live(arr, p):
    return [e for e in arr[:, p, :] if np.sqrt(np.mean((e - e.mean()) ** 2)) >= 1e-8]
def Dfam(arr, S):
    v = []
    for p, cols in S.items():
        es = live(arr, p); v.append(min(d(e, cols) for e in es) if es else 1.0)
    return max(v)
def Dall(arr, fams):
    v = [min(d(e, S[p]) for S in fams.values() if p in S) for p in (0, 1) for e in live(arr, p)]
    return max(v) if v else 1.0
rng = np.random.default_rng(0)
P("# EX3 probe (draft; seed 11 outside hypothesis seeds; theta* spec). grid 201 pts/input; theta_D=1e-2, 5theta_D=0.05")
P("## (i) exact members (max d over 5 random combos) and (ii) informativeness (min d over aliens)")
for tg, fams in FAM.items():
    for nm, S in fams.items():
        for p, cols in S.items():
            m = max(d(rng.normal() + sum(rng.normal() * c for c in cols), cols) for _ in range(5))
            al = {k: d(v, cols) for k, v in AL[p].items()}; k0 = min(al, key=al.get)
            P(f"{tg} {nm:3s} {'xt'[p]}: exact {m:.0e} {'OK' if m < 1e-12 else 'FAIL'}; alien min {al[k0]:.3f} ({k0}) "
              f"-> {'admitted' if al[k0] >= INF else 'NOT admitted'}")
P("## (i') synthetic exact representations: D(family), D^ext_all over admitted families")
a, c, K, mu, ph = .8, .6, .3, .7, .4
pp, qq = ex(-f), ex(-g); U = lambda z, k: (c * z + k / z) / 2; V = lambda z, k: (k / z - c * z) / 2
R = np.array([[cs(ph), -sn(ph)], [sn(ph), cs(ph)]]); A = math.sqrt(mu) * R; B = .5 * np.array([[0, 1], [1, 0]]) @ np.linalg.inv(A).T
SYN = {("sepE", "A"): [[.7 * f + .1, .7 * g], [-.3 * f + .2, -.3 * g]],
       ("sepE", "QKt"): [[a * pp, U(qq, K)], [a * pp, V(qq, K)]], ("sepE", "QKx"): [[U(pp, K), a * qq], [V(pp, K), a * qq]],
       ("comp", "A"): [[.7 * f, .7 * g], [-.4 * f + .1, -.4 * g]],
       ("comp", "P"): [[A[0, j] * sn(f) + A[1, j] * cs(f), B[0, j] * sn(g) + B[1, j] * cs(g)] for j in range(2)],
       ("comp", "PK"): [[U(cs(f), K), a * sn(g)], [V(cs(f), K), a * sn(g)], [a * sn(f), U(cs(g), 0)], [a * sn(f), V(cs(g), 0)]]}
for (tg, nm), arr in SYN.items():
    arr = np.array(arr); P(f"{tg} {nm}: D {Dfam(arr, FAM[tg][nm]):.1e}; D^ext_all {Dall(arr, FAM[tg]):.1e}")
P("## probe trainings: E, D_json (plan, 2001 pts), D_plan(201), D per family, D^ext, S*, D^ext_all, ratio (iii)")
for tg in FAM:
    z = np.load(PR / f"EC3x-EXprobe_{tg}.npz"); recs = json.load(open(PR / f"EC3x-EXprobe_{tg}.json"))["records"]
    for r in recs:
        arch = r["arch_key"]; arr = z[r["edges_key"]]
        Fall = dict(FAM[tg], **PX); dp = min(Dfam(arr, Fall[s]) for s in PLANF[(tg, arch)])
        Ds = {nm: Dfam(arr, S) for nm, S in FAM[tg].items()}; s_ = min(Ds, key=Ds.get)
        alien = min(d(v, cols) for p, cols in FAM[tg][s_].items() for v in AL[p].values())
        P(f"{tg} {arch} E={r['E']:.2e} D_json={r['D']:.2e} D_plan201={dp:.2e} | " + " ".join(f"{k} {v:.1e}" for k, v in Ds.items())
          + f" | D^ext {Ds[s_]:.1e} S*={s_}{' (t not checked)' if s_ == 'PK' else ''} D^ext_all {Dall(arr, FAM[tg]):.1e}"
          f" ratio {alien / Ds[s_]:.0f}")
OUT.write_text("\n".join(L) + "\n", encoding="utf-8"); print(OUT.read_text())
