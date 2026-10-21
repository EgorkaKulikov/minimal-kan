#!/usr/bin/env python3
"""Analysis of mode L of T-ML-12 r9 (pilot or full): P_eps (M4), ratios and censoring (M3),
K_eff (M2), cond2 (M8), stage-2 sensitivity curve (m1). Reads raw/L/<mode>.jsonl, writes
raw/L/<mode>-analysis.json and prints a compact table. Both cond definitions are reported
(declared 'cond2' and 'cond2_nz' with structurally zero columns removed)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "src")))
from grant_bench import modeL12 as ML    # noqa: E402
from grant_bench import peps12 as PE     # noqa: E402

BASES = ("B", "bspl3", "cheb", "fourier", "fourier_per", "rbf")   # r10: fourier_per declared
EPS = (1e-3, 1e-5)


def load(path):
    rows = [json.loads(l) for l in open(path)]
    by = defaultdict(list)
    for r in rows:
        by[(r["target"], r["method"])].append(r)
    for k in by:
        by[k].sort(key=lambda r: r["P_budget"])
    return by


def curves(nodes, eps, cond_key, dim):
    """Per final seed: list of (P_budget, E or None), and whether the grid is complete."""
    grid = ML.p_grid(dim)
    complete = len(nodes) == len(grid) or (nodes and nodes[-1]["P_budget"] == grid[-1])
    stopped = not complete
    seeds = sorted({f["seed"] for n in nodes if n.get("status") == "ok" for f in n["final"]})
    out = {}
    for s in seeds:
        cv = []
        for n in nodes:
            f = next((x for x in n.get("final", []) if x["seed"] == s), None)
            ok = f is not None and f.get("status") == "ok"     # r10 (N1): no cond gate
            cv.append((n["P_budget"], f["rmse"] if ok else None))
        # a stopped sweep held eps=1e-5 at its last three nodes: treat the remaining grid as holding
        out[s] = (cv, complete or stopped)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="pilot")
    a = ap.parse_args()
    path = os.path.join(HERE, "..", "raw", "L", f"{a.mode}.jsonl")
    by = load(path)
    targets = sorted({t for t, _ in by})
    res = {"cells": {}, "ratios": {}, "k_eff": {}, "cond": {}, "m1": {}}
    for cond_key in ("cond2_nz",):            # r10 (N1(d)): one declared metric, printed only
        for t in targets:
            for m in {mm for tt, mm in by if tt == t}:
                nodes = by[(t, m)]
                dim = 2 if nodes[0]["cls"] == "additive" else 1
                for eps in EPS:
                    cv = curves(nodes, eps, cond_key, dim)
                    pe = [PE.p_eps(c, eps, comp) for c, comp in cv.values()]
                    res["cells"][f"{cond_key}|{t}|{m}|{eps:g}"] = {
                        "median": PE.median([x.value for x in pe]),
                        "censored": sum(x.censored for x in pe), "n": len(pe),
                        "pe": [[x.value, x.p_low, x.p_high, x.censored] for x in pe]}
            pmax = ML.p_grid(2 if by[(t, "phi_hat")][0]["cls"] == "additive" else 1)[-1] \
                if (t, "phi_hat") in by else None
            for b in BASES:
                for eps in EPS:
                    kp, kb = f"{cond_key}|{t}|phi_hat|{eps:g}", f"{cond_key}|{t}|{b}|{eps:g}"
                    if kp in res["cells"] and kb in res["cells"]:
                        mk = lambda c: [PE.PEps(*v) for v in res["cells"][c]["pe"]]
                        r = PE.ratio(mk(kp), mk(kb), pmax)
                        res["ratios"][f"{cond_key}|{t}|{b}|{eps:g}"] = r.__dict__
    for (t, m), nodes in by.items():
        res["k_eff"][f"{t}|{m}"] = [(n["P_budget"], n.get("K_eff"), n.get("n_admissible"))
                                    for n in nodes]
        res["cond"][f"{t}|{m}"] = [(n["P_budget"], max((f.get("cond2") or 0) for f in n["final"]),
                                    max((f.get("cond2_nz") or 0) for f in n["final"]))
                                   for n in nodes if n.get("status") == "ok"]
        if m == "phi_hat":
            res["m1"][t] = [(n["P_budget"], [e["val"] for e in n["sel_log"]][-6:])
                            for n in nodes if n.get("status") == "ok"]
    json.dump(res, open(path.replace(".jsonl", "-analysis.json"), "w"), default=float, indent=0)
    for ck in ("cond2_nz",):
        print("==", ck)
        for t in targets:
            for eps in EPS:
                line = [f"{t:10s} {eps:g}"]
                for m in ("phi_hat",) + BASES + ("fourier_per",):
                    c = res["cells"].get(f"{ck}|{t}|{m}|{eps:g}")
                    line.append(f"{m}:{c['median']:.4g}({c['censored']}c)" if c else f"{m}:-")
                print(" ".join(line))
            for eps in EPS:
                rs = [f"{b}:rho={res['ratios'][k]['rho']:.3g},k={res['ratios'][k]['k_cons']}"
                      for b in BASES if (k := f"{ck}|{t}|{b}|{eps:g}") in res["ratios"]]
                print("   rho", eps, " ".join(rs))


if __name__ == "__main__":
    main()
