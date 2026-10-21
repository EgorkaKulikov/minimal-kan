#!/usr/bin/env python3
"""Analysis of mode L of T-ML-12 (r9 scheme, r11 amendments; pilot or full): P_eps (M4) with the
nearest grid node >= P_eps (m1), ratios and censoring (M3), ties (m-b), K_eff (M2), cond2_nz (the one
reported conditioning metric, N1), stage-2 sensitivity curve. Reads raw/L/<mode>.jsonl, writes
raw/L/<mode>-analysis.json and prints a compact table.

r11 (plan-critique-protocols-10): a censored base whose curve has a failed / not-computed node is
excluded (N1(c)); a Chebyshev cell where Chebyshev does not reach eps is excluded, no sign for
phi_hat (NB1); n(cheb, eps) = number of class-C cells with a Chebyshev ratio; if n < 7, H(cheb, eps)
is "not testable" and H12(eps) is stated against all bases except Chebyshev (declared in -p11)."""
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
N_CHEB_MIN = 7      # r11 (NB1): H(cheb, eps) testable only with >= 7 class-C cells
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
                    med = PE.median([x.value for x in pe])
                    res["cells"][f"{cond_key}|{t}|{m}|{eps:g}"] = {
                        "median": med, "node": ML.node_at_or_above(med, dim),   # m1
                        "censored": sum(x.censored for x in pe), "n": len(pe),
                        "has_fail": sum(x.has_fail for x in pe),
                        "pe": [[x.value, x.p_low, x.p_high, x.censored, x.at_first_node,
                                x.has_fail] for x in pe]}
            dim_t = 2 if (t, "phi_hat") in by and by[(t, "phi_hat")][0]["cls"] == "additive" else 1
            pmax = ML.P_MAX[dim_t] if (t, "phi_hat") in by else None     # r11 (NM4)
            for b in BASES:
                for eps in EPS:
                    kp, kb = f"{cond_key}|{t}|phi_hat|{eps:g}", f"{cond_key}|{t}|{b}|{eps:g}"
                    if kp in res["cells"] and kb in res["cells"]:
                        mk = lambda c: [PE.PEps(*v) for v in res["cells"][c]["pe"]]
                        r = PE.ratio(mk(kp), mk(kb), pmax, grid=ML.p_grid(dim_t),
                                     exclude_censored_base=(b == "cheb"))
                        res["ratios"][f"{cond_key}|{t}|{b}|{eps:g}"] = r.__dict__
    for (t, m), nodes in by.items():
        res["k_eff"][f"{t}|{m}"] = [(n["P_budget"], n.get("K_eff"), n.get("n_admissible"))
                                    for n in nodes]
        res["cond"][f"{t}|{m}"] = [(n["P_budget"], max((f.get("cond2_nz") or 0) for f in n["final"]))
                                   for n in nodes if n.get("status") == "ok"]   # N1: cond2_nz only
        if m == "phi_hat":
            res["m1"][t] = [(n["P_budget"], [e["val"] for e in n["sel_log"]][-6:])
                            for n in nodes if n.get("status") == "ok"]
    res["cheb_testable"] = cheb_testable(res["ratios"])
    json.dump(res, open(path.replace(".jsonl", "-analysis.json"), "w"), default=float, indent=0)
    for ck in ("cond2_nz",):
        print("==", ck)
        for t in targets:
            for eps in EPS:
                line = [f"{t:10s} {eps:g}"]
                for m in ("phi_hat",) + BASES:                       # r11: no duplicated column
                    c = res["cells"].get(f"{ck}|{t}|{m}|{eps:g}")
                    line.append(f"{m}:{c['median']:.4g}[{c['node']}]({c['censored']}c)" if c
                                else f"{m}:-")
                print(" ".join(line))
            for eps in EPS:
                rs = [f"{b}:rho={res['ratios'][k]['rho']:.3g},s={res['ratios'][k]['sign']},"
                      f"k={res['ratios'][k]['k_cons']}"
                      for b in BASES if (k := f"{ck}|{t}|{b}|{eps:g}") in res["ratios"]]
                print("   rho", eps, " ".join(rs))
    for eps, v in res["cheb_testable"].items():
        print(f"n(cheb, {eps}) = {v['n']}: {v['statement']}")


def cheb_testable(ratios):
    """r11 (NB1): n(cheb, eps) over class C (targets c_*); < N_CHEB_MIN -> not testable."""
    out = {}
    for eps in EPS:
        n = sum(1 for k, r in ratios.items()
                if k.split("|")[1].startswith("c_") and k.split("|")[2] == "cheb"
                and k.endswith(f"|{eps:g}") and r["sign"] != 0 and "excluded" not in r["note"])
        out[f"{eps:g}"] = {"n": n, "testable": n >= N_CHEB_MIN,
                           "statement": "H(cheb, eps) tested" if n >= N_CHEB_MIN else
                           "H(cheb, eps) not testable; H12(eps) stated against all bases except "
                           "Chebyshev"}
    return out


if __name__ == "__main__":
    main()
