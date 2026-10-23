"""ES2: share of theta_hat on the search-box boundary (validation r2, M1); reads raw JSON only.

Edge = some component within 1e-6 (relative) of an end of GRID[fam] (es24_common.py);
EP additionally: feasibility edge q = 1.15 p (same tolerance), reported separately.
python3 experiments/kan2/scripts/es24_boundary_stats.py > raw/ES24-boundary-A22.txt
"""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

RAW = _P.RAW
R = [r for p in sorted(RAW.glob("ES2-*.json")) for r in json.loads(p.read_text())["records"]]
# GRID ends copied from es24_common.GRID (no torch import needed)
ENDS = {"ET": ((.1, 3.), (1., 12.)), "EP": ((.5, 60.), (.5, 60.)), "TE": ((.5, 5000.),)}
TOL = 1e-6
near = lambda x, a: abs(x - a) <= TOL * abs(a)
g_edge = lambda r: any(near(x, lo) or near(x, hi) for x, (lo, hi) in zip(r["th"], ENDS[r["fam"]]))
q_edge = lambda r: r["fam"] == "EP" and near(r["th"][1], 1.15 * r["th"][0])
a_edge = lambda r: g_edge(r) or q_edge(r)
tgt = lambda r: f"{r['fam']}{tuple(r['th_true'])}"
et = lambda r: max(r["e_th"])
F = lambda x: "-" if x is None else f"{x:.3g}"
md = lambda v: float(np.median(v)) if len(v) else None
print(f"== ES2 records: {len(R)}; tol {TOL} rel; grid ends {ENDS}")

print("== by fam x sigma: grid-edge / q=1.15p-edge / any-edge of N")
for f in ("EP", "ET", "TE"):
    for s in sorted({r["sigma"] for r in R}):
        X = [r for r in R if r["fam"] == f and r["sigma"] == s]
        print(f"  {f} s={s}: grid {sum(map(g_edge, X))} q {sum(map(q_edge, X))} any {sum(map(a_edge, X))} / {len(X)}")

print("== by target x sigma, any-edge/N at n=4 | n=8 | n=16 (all K)")
T = sorted({tgt(r) for r in R})
for t in T:
    for s in sorted({r["sigma"] for r in R}):
        cells = []
        for n in (4, 8, 16):
            X = [r for r in R if tgt(r) == t and r["sigma"] == s and r["n"] == n]
            cells.append(f"n={n}: {sum(map(a_edge, X))}/{len(X)}")
        print(f"  {t} s={s}: " + " | ".join(cells))

print("== sec5 slice (K>=200, s<=0.02): any-edge/N; rec s2b/dir; med max e_th all | interior only")
sel = {}
for t in T:
    cells, ok = [], True
    for n in (4, 8, 16):
        X = [r for r in R if tgt(r) == t and r["n"] == n and r["K"] >= 200 and r["sigma"] <= .02]
        E = sum(map(a_edge, X))
        ok &= E <= .1 * len(X)
        I = [et(r) for r in X if not a_edge(r)]
        c = lambda m: sum(r[m]["recovered"] for r in X)
        cells.append(f"n={n}: edge {E}/{len(X)} rec {c('s2b')}/{c('dir')} med {F(md([et(r) for r in X]))} | {F(md(I))}")
    sel[t] = ok
    print(f"  {t} " + " ; ".join(cells))
print("== targets with any-edge share <=10% at every n in sec5 slice:", [t for t in T if sel[t]])
print("== by n (all K, sigma): any-edge/N")
for n in (4, 8, 16):
    X = [r for r in R if r["n"] == n]
    print(f"  n={n}: any {sum(map(a_edge, X))} / {len(X)}")
