# -*- coding: utf-8 -*-
import json, glob, math, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "..", "T-ML-12", "raw")
T = json.load(open("raw/scoutC_time_8-16-32-64-128-256-512-1024.json"))
cost = {}
for m in sorted(set(r["method"] for r in T)):
    Ks = sorted(set(r["K"] for r in T if r["method"] == m))
    cost[m] = (np.array(Ks, float), np.array([np.median([r["cpu_s"] for r in T if r["method"] == m and r["K"] == K]) for K in Ks]))
def c(m, K):
    Ks, v = cost[m]
    return float(np.exp(np.interp(np.log(max(K, Ks[0])), np.log(Ks), np.log(v)))) if K <= Ks[-1] else float(v[-1] * K / Ks[-1])
MAP = {"ms_select": "ms_sparse", "ms": "ms_sparse", "ms_B": "ms_sparse", "bspl3": "bspl_effkan", "cheb": "cheb",
       "fourier": "fourier", "fourier_ext": "fourier", "fourier_per": "fourier", "rbf": "rbf"}
out = {"cost_ms_per_call": {m: {int(k): float(v) for k, v in zip(*cost[m])} for m in cost}, "targets": []}
def peps_rows(d, dim):
    return d
rows = []
for f in sorted(glob.glob(R + "/scout/*.json")):
    d = json.load(open(f)); dim = 2 if os.path.basename(f).startswith(("add2d", "sep2d", "comp2d")) else 1
    rows.append((os.path.basename(f)[:-5], dim, d["p_eps"], "ms_select"))
S2 = json.load(open(os.environ.get("SCOUT2_SUMMARY", os.path.join(HERE, "raw", "scout2-summary.json"))))
for e in S2:
    rows.append((e["name"], 1, e["pe"], "ms"))
for name, dim, pe, msk in rows:
    for eps in ("0.001", "1e-05"):
        P_ms = pe.get(msk, {}).get(eps)
        K = lambda P: P if dim == 1 else (P + 1) / 2
        rec = {"target": name, "eps": eps, "P_ms": P_ms}
        if P_ms is None:
            rec["note"] = "ms does not reach eps"; out["targets"].append(rec); continue
        cms = dim * c("ms_sparse", K(P_ms))
        bases = {}
        for m, v in pe.items():
            if m == msk or v.get(eps) is None: continue
            bases[m] = {"P": v[eps], "cost": dim * c(MAP[m], K(v[eps]))}
        rec["cost_ms"] = cms
        rec["bases"] = bases
        glob_b = {m: b for m, b in bases.items() if m in ("cheb", "fourier", "fourier_ext", "fourier_per", "rbf")}
        if glob_b:
            bm = min(glob_b, key=lambda m: glob_b[m]["cost"])
            rec["best_global"] = bm; rec["ratio_global"] = glob_b[bm]["cost"] / cms
            rec["P_ratio_global"] = glob_b[bm]["P"] / P_ms
        if bases:
            bm = min(bases, key=lambda m: bases[m]["cost"])
            rec["best_any"] = bm; rec["ratio_any"] = bases[bm]["cost"] / cms
        out["targets"].append(rec)
json.dump(out, open("raw/scoutC_analysis.json", "w"), indent=1)
for r in out["targets"]:
    if "ratio_global" in r:
        print(f'{r["target"]:18s} {r["eps"]:6s} Pms={r["P_ms"]:5d} best_glob={r["best_global"]:11s} Pglob/Pms={r["P_ratio_global"]:.2f} cost_glob/cost_ms={r["ratio_global"]:.2f} best_any={r["best_any"]} {r["ratio_any"]:.2f}')
    else:
        print(f'{r["target"]:18s} {r["eps"]:6s} {r.get("note","no base reaches eps")}')
