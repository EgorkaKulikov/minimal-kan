"""ES2/ES4 extra counts for results-ES2-ES4.md v2 (A-21..A-23); reads raw JSON only.

python3 experiments/scripts/kan2/es24_extra_stats.py > raw/ES24-extra-A22.txt
"""
import _paths as _P  # noqa: E402  repository paths (experiments/scripts/kan2/_paths.py)
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

RAW = _P.RAW
R = [r for p in sorted(RAW.glob("ES2-*.json")) for r in json.loads(p.read_text())["records"]]
et = lambda r: max(r["e_th"])
md = lambda v: float(np.median(v)) if len(v) else None
F = lambda x: "-" if x is None else f"{x:.2e}"
tgt = lambda r: f"{r['fam']}{tuple(r['th_true'])}"
reg = lambda r: "OUT" if r.get("in_proven_region") is False else "IN"
print(f"== ES2 records: {len(R)}")


def rate(sel, key):
    G = defaultdict(list)
    for r in sel:
        G[key(r)].append(r)
    for k in sorted(G, key=str):
        X = G[k]
        c = lambda m: sum(r[m]["recovered"] for r in X)
        f = lambda m: sum(r[m]["E_test"] >= .5 for r in X)
        print(f"  {k}: rec s2b {c('s2b')}/{len(X)} dir {c('dir')}/{len(X)}; A-17 s2b {f('s2b')} dir {f('dir')}")


print("== recovered by sigma (all records)"); rate(R, lambda r: r["sigma"])
print("== recovered by K (all records)"); rate(R, lambda r: r["K"])
print("== recovered by n (all records)"); rate(R, lambda r: r["n"])
print("== ET by (target, n, region)"); rate([r for r in R if r["fam"] == "ET"], lambda r: (tgt(r), r["n"], reg(r)))
print("== ET by (region, sigma)"); rate([r for r in R if r["fam"] == "ET"], lambda r: (reg(r), r["sigma"]))

print("== search_ok (ES2) by sigma; not-ok split by max e_th<1e-8; crit_hat/crit_true")
for s in sorted({r["sigma"] for r in R}):
    X = [r for r in R if r["sigma"] == s]
    B = [r for r in X if not r["search_ok"]]
    q = [r["crit_hat"] / r["crit_true"] for r in B if r["crit_true"] > 0]
    print(f"  s={s}: search_ok {len(X) - len(B)}/{len(X)}; not-ok with e_th<1e-8 {sum(et(r) < 1e-8 for r in B)}/{len(B)}"
          f"; not-ok med crit_hat={F(md([r['crit_hat'] for r in B]))} med crit_true={F(md([r['crit_true'] for r in B]))}"
          f" ratio med={F(md(q))} max={F(max(q) if q else None)}")

S = [r for r in R if "stlsq" in r]
print(f"== STLSQ records: {len(S)} (n={sorted({r['n'] for r in S})})")
for g in ("stlsq_grid", "stlsq_oracle"):
    for v in ("coarse", "refined"):
        for lab, f in (("s=0", lambda r: r["sigma"] == 0), ("s>0", lambda r: r["sigma"] > 0)):
            X = [r["stlsq"][g][v] for r in S if f(r)]
            T = np.array([x["n_terms"] for x in X])
            q = np.percentile(T, [0, 25, 50, 75, 100]).tolist()
            print(f"  {g}-{v} {lab}: N={len(X)} n_terms min/q25/med/q75/max={q} T<=3: {int((T <= 3).sum())}"
                  f" cls_ok={sum(x['cls_ok'] for x in X)}")
c = Counter((tgt(r), r["sigma"]) for r in S if r["stlsq"]["stlsq_oracle"]["refined"]["cls_ok"])
print("  oracle-refined cls_ok by (target, sigma):", dict(sorted(c.items(), key=str)))

print("== ES4: neg control and search_ok")
for p in ("f1", "f2", "ET"):
    for o in json.loads((RAW / f"ES4-{p}.json").read_text())["records"]:
        g = o.get("neg_control") or {}
        so = [r.get("search_ok") for k in ("mode2", "mode3") for r in o[k]]
        print(f"  {p} eps={o['eps']} {o['grid']} th*={o['th_true']}: neg th={g.get('th')} J={F(g.get('J'))}"
              f" J*={F(g.get('J_true'))} J<=J*:{None if not g else g['J'] <= g['J_true']} search_ok={g.get('search_ok')}"
              f"; mode2/3 search_ok {sum(x is True for x in so)}/{len(so)} (None {sum(x is None for x in so)})")
