#!/usr/bin/env python3
"""Analysis of the T-ML-12L-p1 addendum (error away from the singularity).

Reads the full-run rows of mode L written with --region-errors, takes the median over final seeds of
E_away(delta) (RMSE on {|x - c| > delta}) per (target, method, P), and reports
  * HL: phi_hat vs the best GLOBAL base (cheb, fourier, fourier_per, rbf) per class-C target at P_max
    (or the last computed node of a stopped sweep), delta = 0.1, intersection-union, two-sided sign test,
    one hypothesis without correction, common outcome rule (README r4);
  * descriptive: delta 0.05 / 0.2, L-infinity, each base separately, local bases B / bspl3 (no test),
    a2 / a3, and E_away at node_at_or_above(P_eps(phi_hat)) for eps in {1e-3, 1e-5}.
Usage: analyse_region12.py raw/L/full.jsonl [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "src")))
from grant_bench import stats as ST            # noqa: E402

GLOBAL = ("cheb", "fourier", "fourier_per", "rbf")
LOCAL = ("B", "bspl3")
DELTA = "0.1"
EQ_BAND = (0.8, 1.25)
EQ_MIN = 6
ALPHA = 0.05
MIN_OK_SEEDS = 6
REL_TIE = 1e-12


def cell_value(row, delta=DELTA, metric="rmse"):
    """Median over final seeds of E_away; None if fewer than MIN_OK_SEEDS ok seeds with the field."""
    vals = [f["away"][delta][metric] for f in row.get("final", [])
            if f.get("status") == "ok" and "away" in f and math.isfinite(f["away"][delta][metric])]
    if len(vals) < MIN_OK_SEEDS:
        return None
    v = sorted(vals)
    n = len(v)
    return (v[(n - 1) // 2] + v[n // 2]) / 2


def top_rows(rows):
    """Row of the last computed node per (target, method) (= P_max or the stop node)."""
    best = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        k = (r["target"], r["method"])
        if k not in best or r["P_budget"] > best[k]["P_budget"]:
            best[k] = r
    return best


def hl_cells(rows, delta=DELTA, metric="rmse", prefix="c_"):
    top = top_rows(rows)
    targets = sorted({t for (t, m) in top if t.startswith(prefix)})
    cells = {}
    for t in targets:
        phi = top.get((t, "phi_hat"))
        e_phi = cell_value(phi, delta, metric) if phi else None
        g = {b: cell_value(top[(t, b)], delta, metric) for b in GLOBAL if (t, b) in top}
        g = {b: v for b, v in g.items() if v is not None}
        if e_phi is None or not g:
            cells[t] = {"status": "no data"}
            continue
        rival = min(g, key=lambda b: g[b])
        rho = g[rival] / e_phi if e_phi > 0 else math.inf
        sign = 0 if abs(math.log(rho)) <= REL_TIE else (1 if rho > 1 else -1)
        cells[t] = {"status": "ok", "rival": rival, "rho": rho, "sign": sign, "E_phi": e_phi, "E_rival": g[rival],
                    "P_phi": phi["P_budget"], "P_rival": top[(t, rival)]["P_budget"]}
    return cells


def outcome(cells):
    ok = [c for c in cells.values() if c["status"] == "ok"]
    rhos = [c["rho"] for c in ok]
    sg = [c["rho"] for c in ok if c["sign"] != 0]
    pos, neg, p = ST.sign_test(sg)
    n = pos + neg
    if n <= 5:
        return {"n": n, "pos": pos, "neg": neg, "p": p, "outcome": "not testable"}
    if p <= ALPHA:
        res = "win" if pos > neg else "loss"
    else:
        ci = ST.median_ci_sign(rhos)
        if ci and len(rhos) >= EQ_MIN and EQ_BAND[0] <= ci[1] and ci[2] <= EQ_BAND[1]:
            res = "equivalence"
        else:
            res = "difference not established"
    return {"n": n, "pos": pos, "neg": neg, "p": p, "median_ci": ST.median_ci_sign(rhos), "outcome": res}


def descriptive_local(rows, delta=DELTA, metric="rmse", prefix="c_"):
    top = top_rows(rows)
    out = {}
    for b in LOCAL + GLOBAL:
        r = []
        for (t, m), row in top.items():
            if m != "phi_hat" or not t.startswith(prefix) or (t, b) not in top:
                continue
            a, c = cell_value(row, delta, metric), cell_value(top[(t, b)], delta, metric)
            if a and c is not None:
                r.append(c / a)
        out[b] = {"n": len(r), "median_ci": ST.median_ci_sign(r) if r else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = []
    for line in open(a.raw):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("region_addendum") == "T-ML-12L-p1":
            rows.append(r)
    cells = hl_cells(rows)
    res = {"HL": outcome(cells), "cells": cells,
           "descriptive": {f"{d}|{m}": descriptive_local(rows, d, m)
                           for d in ("0.05", "0.1", "0.2") for m in ("rmse", "max")},
           "additive": {p: hl_cells(rows, prefix=p) for p in ("a2", "a3")}}
    print(json.dumps(res["HL"], default=float))
    if a.json:
        json.dump(res, open(a.json, "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
