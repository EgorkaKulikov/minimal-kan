#!/usr/bin/env python3
"""Analysis of the T-ML-12L addendum (error away from the singularity), protocol p2.

Reads the full-run rows of mode L written with --region-errors (row tag region_addendum = "T-ML-12L-p1";
the data format is unchanged in p2), takes the median over the ok final seeds of E_away(delta)
(RMSE on {|x - c| > delta}) per (target, method, P) and reports
  * HL: phi_hat vs the best GLOBAL base (cheb, fourier, fourier_per, rbf) per class-C target, delta = 0.1,
    at the COMMON node of the cell = min over {phi_hat, every global base with an ok row} of their last
    computed nodes (p2, M1: all methods of a cell are compared at the same number of parameters);
    intersection-union, two-sided sign test, one hypothesis without correction, common outcome rule
    (README r4); a cell where both errors are < 1e-13 is a verification cell, excluded from signs (p2, M3);
  * descriptive (no test): delta 0.05 / 0.2, L-infinity, each base separately at the common node of
    {phi_hat} + its group (GLOBAL or LOCAL), kink / peak subgroups (p2, m5), a2 / a3.
Failed seeds drop from the median (p2, m7: unlike H12, where a failed seed blocks a node); a cell with
fewer than 6 ok seeds has no data.
Usage: analyse_region12.py raw/L/full.jsonl [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
# Load only the tracked stdlib-only stats module, not the bench package setup.
# These two functions retain the former grant_bench ratio/tuple conventions.
from pathlib import Path
import importlib.util
_stats_path = Path(__file__).resolve().parents[4] / "bench/src/minimal_kan_bench/stats.py"
_stats_spec = importlib.util.spec_from_file_location("locality_bench_stats", _stats_path)
ST = importlib.util.module_from_spec(_stats_spec)
_stats_spec.loader.exec_module(ST)
sign_test_ratios = ST.sign_test_ratios
median_ci_sign_tuple = ST.median_ci_sign_tuple

GLOBAL = ("cheb", "fourier", "fourier_per", "rbf")
LOCAL = ("B", "bspl3")
DELTA = "0.1"
EQ_BAND = (0.8, 1.25)
EQ_MIN = 6
ALPHA = 0.05
MIN_OK_SEEDS = 6
MIN_TESTABLE = 6          # nonzero signs needed for a win/loss (n = 6 -> 6/6, p = 0.031)
REL_TIE = 1e-12
VERIF = 1e-13             # README r4: both errors below -> verification cell (p2, M3)


def cell_value(row, delta=DELTA, metric="rmse"):
    """Median over ok final seeds of E_away; None if fewer than MIN_OK_SEEDS ok seeds with the field."""
    vals = []
    for f in (row or {}).get("final", []):
        if f.get("status") != "ok" or "away" not in f:
            continue
        v = f["away"].get(delta, {}).get(metric)
        if v is not None and math.isfinite(v):
            vals.append(v)
    if len(vals) < MIN_OK_SEEDS:
        return None
    v = sorted(vals)
    n = len(v)
    return (v[(n - 1) // 2] + v[n // 2]) / 2


def _kind(row):
    for f in (row or {}).get("final", []):
        s = f.get("sing")
        if s:
            return s.get("kind")
    return None


def node_rows(rows):
    """({(target, method): {P: ok row}}, {(target, method): last computed node}); the last computed node
    is the largest P_budget among all rows of the sweep (ok, no admissible configuration, ...)."""
    by, last = defaultdict(dict), {}
    for r in rows:
        k, P = (r["target"], r["method"]), r["P_budget"]
        last[k] = max(last.get(k, P), P)
        if r.get("status") == "ok":
            by[k][P] = r
    return by, last


def common_node(t, methods, by, last):
    """p2, M1: min over the methods with an ok row for target t of their last computed node."""
    have = [last[(t, m)] for m in methods if by.get((t, m))]
    return min(have) if have else None


def compare(e_phi, e_r):
    """(rho = e_r / e_phi, sign, verification); no log of zero (p2, m6)."""
    if e_phi < VERIF and e_r < VERIF:
        return None, 0, True
    if e_phi == 0:
        return math.inf, 1, False
    rho = e_r / e_phi
    if abs(e_r - e_phi) <= REL_TIE * max(e_r, e_phi):
        return rho, 0, False
    return rho, (1 if rho > 1 else -1), False


def hl_cells(rows, delta=DELTA, metric="rmse", prefix="c_"):
    """HL cells: phi_hat vs argmin over GLOBAL of the median E_away at the common node of the cell."""
    by, last = node_rows(rows)
    targets = sorted({t for (t, m) in by if t.startswith(prefix) and m == "phi_hat"})
    cells = {}
    for t in targets:
        node = common_node(t, ("phi_hat",) + GLOBAL, by, last)
        phi = by[(t, "phi_hat")].get(node)
        e_phi = cell_value(phi, delta, metric) if phi else None
        g = {}
        for b in GLOBAL:
            r = by.get((t, b), {}).get(node)
            v = cell_value(r, delta, metric) if r else None
            if v is not None:
                g[b] = v
        if e_phi is None or not g:
            cells[t] = {"status": "no data", "node": node}
            continue
        rival = min(g, key=lambda b: g[b])
        rho, sign, verif = compare(e_phi, g[rival])
        cells[t] = {"status": "verification" if verif else "ok", "node": node, "rival": rival,
                    "rho": rho, "sign": sign, "E_phi": e_phi, "E_rival": g[rival],
                    "kind": _kind(phi), "last_nodes": {m: last.get((t, m)) for m in ("phi_hat",) + GLOBAL
                                                       if (t, m) in last}}
    return cells


def outcome(cells):
    """Common outcome rule (README r4). p2, m6: with >= EQ_MIN cells equivalence is evaluated even when
    the nonzero signs are too few for a win/loss test."""
    ok = [c for c in cells.values() if c["status"] == "ok"]
    rhos = [c["rho"] for c in ok if c["rho"] is not None and math.isfinite(c["rho"]) and c["rho"] > 0]
    sg = [c["rho"] for c in ok if c["sign"] != 0]
    pos, neg, p = sign_test_ratios(sg)
    n = pos + neg
    ci = median_ci_sign_tuple(rhos) if rhos else None
    res = None
    if n >= MIN_TESTABLE and p <= ALPHA:
        res = "win" if pos > neg else "loss"
    elif ci and len(rhos) >= EQ_MIN and EQ_BAND[0] <= ci[1] and ci[2] <= EQ_BAND[1]:
        res = "equivalence"
    elif n < MIN_TESTABLE:
        res = "not testable"
    else:
        res = "difference not established"
    n_ver = sum(1 for c in cells.values() if c["status"] == "verification")
    return {"n": n, "pos": pos, "neg": neg, "p": p, "median_ci": ci, "n_cells": len(ok),
            "n_verification": n_ver, "outcome": res,
            "abstract_allowed": res == "win"}          # p2, m2: only a win may enter the abstract


def descriptive(rows, group, delta=DELTA, metric="rmse", prefix="c_", kind=None):
    """Ratios E_away(b) / E_away(phi_hat) per base b of `group`, each cell at the common node of
    {phi_hat} + group (p2, M1); no test. kind in {None, 'kink', 'peak'} (p2, m5)."""
    by, last = node_rows(rows)
    targets = sorted({t for (t, m) in by if t.startswith(prefix) and m == "phi_hat"})
    out = {}
    for b in group:
        r, n_ver = [], 0
        for t in targets:
            node = common_node(t, ("phi_hat",) + tuple(group), by, last)
            phi = by[(t, "phi_hat")].get(node)
            if kind is not None and _kind(phi) != kind:
                continue
            a = cell_value(phi, delta, metric) if phi else None
            rb = by.get((t, b), {}).get(node)
            c = cell_value(rb, delta, metric) if rb else None
            if a is None or c is None:             # p2, m6: 'if a' dropped a valid zero
                continue
            rho, _, verif = compare(a, c)
            if verif:
                n_ver += 1
            elif rho is not None and math.isfinite(rho) and rho > 0:
                r.append(rho)
        out[b] = {"n": len(r), "n_verification": n_ver, "median_ci": median_ci_sign_tuple(r) if r else None}
    return out


def local_wording(desc_b3):
    """Frozen wording for the descriptive comparison with cubic B-splines (p2, M2)."""
    ci = desc_b3.get("median_ci")
    if not ci:
        return "no data"
    med, lo, hi = ci
    if hi < 1:
        return "cubic B-spline edges are more accurate away from the singularity"
    return "cubic B-spline edges reach errors of the same order or smaller"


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
    desc = {f"{d}|{m}|{k or 'all'}": {"global": descriptive(rows, GLOBAL, d, m, kind=k),
                                       "local": descriptive(rows, LOCAL, d, m, kind=k)}
            for d in ("0.05", "0.1", "0.2") for m in ("rmse", "max") for k in (None, "kink", "peak")}
    res = {"HL": outcome(cells), "cells": cells, "descriptive": desc,
           "local_wording": local_wording(desc["0.1|rmse|all"]["local"]["bspl3"]),
           "additive": {p: hl_cells(rows, prefix=p) for p in ("a2", "a3")}}
    print(json.dumps(res["HL"], default=float))
    for t, c in cells.items():
        print(t, c.get("status"), "node", c.get("node"), "rival", c.get("rival"), "rho", c.get("rho"))
    print("local (B3):", res["local_wording"])
    if a.json:
        json.dump(res, open(a.json, "w"), default=float, indent=1)


if __name__ == "__main__":
    main()
