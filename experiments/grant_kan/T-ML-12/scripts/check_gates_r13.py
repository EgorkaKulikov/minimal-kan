#!/usr/bin/env python3
"""T-ML-12 r13: results-blind check of the pilot gates before the FULL run of mode L.

Reads ONLY gate quantities:
  * pilot-r13-gates.txt: Traceback; the m3 line; n(cheb, eps) lines; the "== rank / K" section
    (rcond, sweep state, rank-deficient nodes). The "== cond2_nz" section (P_eps medians, rho) and the
    "remaining Chebyshev cell signs" line are never parsed or echoed.
  * pilot-r13.jsonl: only the keys status, final[*].status and isfinite(final[*].rmse) (divergences).
  * pilot-r13-times.json: seconds per node at P >= 768 per edge (m5).

Budget projection (CPU-h, stop 250, T-ML-12e-p11):
  tasks = run_tml12.plan(full names, all methods, raw/L/full.jsonl)   (the driver's own task builder,
          imported read-only; 24 targets x 7 methods = 168 tasks when full.jsonl does not exist)
  for each task (target, method, dim d) and each remaining node P of p_grid(d) with P/d >= 768:
    t(P) = median seconds of key "method|[d,1]" at P in times.json, if measured;
         = t(P_hi) * (P / P_hi)^3  for P above the largest measured node P_hi (cost ~ P^3, -e-p11);
         = t(P_lo) * (P / P_lo)    for P below the smallest measured node P_lo;
    if "method|[d,1]" is absent: the max over methods with the same [d,1] (conservative).
  nodes with P/d < 768 (not timed by the pilot, m5): their total per task is bounded by
    SMALL_FRAC * (sum over the timed nodes of the task); SMALL_FRAC = 0.5, because the cost grows as P^3
    and the top node is ~2/3 of the grid (-e-p11): sum_{P/d<768} t <= (1/3)/(2/3) of the timed part.
  L_cpuh = RATIO * (1 + SMALL_FRAC) * sum_tasks sum_{timed nodes} t(P) / 3600   (no early stop: upper bound)
  total  = L_cpuh + OTHER, OTHER = 74 (A) + 26 (L2) + 3 (quiet queue) = 103 CPU-h (central, -e-p11).
  RATIO (full/pilot ratio of per-node cost) = 1.0: the protocol files (-e-p11, -p12, -p13, -p14,
  README-p14) declare no separate multiplier; the full/pilot scale enters through the full task list.
  Pilot seconds are wall time under load, i.e. >= single-thread CPU time, so no load correction.

Stop gates: non-ok pilot rows, divergences (non-finite rmse), total > 250 CPU-h; plus file integrity
(GATES PRINTED, no Traceback, m3 / rank / K / n(cheb, eps) lines present, projection computable).
m3 (failed / not-computed nodes in non-censored cells) is print-only per T-ML-12-p12 m3: logged, not a stop.

Exit codes: 0 all gates pass and total <= 250 (launch); 2 total > 250 (cut order printed, no launch);
1 any other gate fails or the projection cannot be computed (no launch).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
LDIR = os.path.abspath(os.path.join(HERE, "..", "raw", "L"))
STOP_CPUH = 250.0
OTHER_CPUH = 74.0 + 26.0 + 3.0
RATIO = 1.0
SMALL_FRAC = 0.5
P_EDGE_MIN = 768
CUT_ORDER = [
    "(i) A - only classes C and P;",
    "(ii) A - P in {16, 64};",
    "(iii) A - final seeds 1-5 for the libraries;",
    "(iv) L2 - P in {200};",
    "(v) L [2,1] - stage 2 of the selection only for the coordinate with the largest error.",
    "Mode L [1,1] and the P grid (P_max) are not cut (T-ML-12e-p11; T-ML-12-launch.md s.1).",
]

RE_M3 = re.compile(r"^failed / not-computed nodes in non-censored cells \(m3\):\s*(\d+)\s*$")
RE_CHEB = re.compile(r"^n\(cheb, ([^)]+)\) = (\d+): (.*)$")
RE_RANK_HDR = re.compile(r"^== rank / K .*rcond = ([^)\s;]+)\)")
RE_RANK = re.compile(r"^\s+(\S+)\s+(complete|stopped|partial)\s+rank-deficient nodes: (.*)$")


def parse_gates(text):
    """Gate sections only; lines of the cond2_nz section are never kept."""
    g = {"printed": "GATES PRINTED" in text, "traceback": "Traceback" in text,
         "m3": None, "cheb": [], "rcond": None, "states": Counter(), "partial": [], "rank_def": []}
    in_rank = False
    for line in text.splitlines():
        if line.startswith("=="):
            m = RE_RANK_HDR.match(line)
            in_rank = bool(m)
            if m:
                g["rcond"] = m.group(1)
            continue
        if in_rank:
            m = RE_RANK.match(line)
            if m:
                key, state, nodes = m.groups()
                g["states"][state] += 1
                if state == "partial":
                    g["partial"].append(key)
                if nodes.strip() != "none":
                    g["rank_def"].append(f"{key}: {nodes.strip()}")
                continue
            in_rank = False
        m = RE_M3.match(line)
        if m:
            g["m3"] = int(m.group(1))
            continue
        m = RE_CHEB.match(line)
        if m:
            g["cheb"].append((m.group(1), int(m.group(2)), m.group(3)))
    return g


def count_nonok(path):
    """Status-only scan of the pilot rows: non-ok rows, non-ok seeds, non-finite rmse (divergences)."""
    c = {"rows": 0, "nonok_rows": Counter(), "nonok_seeds": Counter(), "nonfinite": Counter()}
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            c["nonok_rows"]["unparseable line"] += 1
            continue
        c["rows"] += 1
        if r.get("status") != "ok":
            c["nonok_rows"][f"{r.get('method')}: {r.get('status')}"] += 1
            continue
        for f in r.get("final", []):
            if f.get("status") != "ok":
                c["nonok_seeds"][f"{r.get('method')}: {f.get('status')}"] += 1
            else:
                try:
                    ok = math.isfinite(float(f.get("rmse")))
                except (TypeError, ValueError):
                    ok = False
                if not ok:
                    c["nonfinite"][str(r.get("method"))] += 1
    return c


def node_seconds(times, key, P):
    """Seconds of one node (method|[d,1], P) from the pilot times: measured, else extrapolated."""
    v = {int(k): float(x["median"]) for k, x in times.get(key, {}).items()}
    if not v:
        return None
    if P in v:
        return v[P]
    hi, lo = max(v), min(v)
    if P > hi:
        return v[hi] * (P / hi) ** 3
    if P < lo:
        return v[lo] * (P / lo)
    below = max(k for k in v if k < P)
    return v[below] * (P / below) ** 3


def project(tasks, times, p_grid):
    """tasks: iterable of (target, method, dim, start). Returns (total CPU-h, L CPU-h, details)."""
    sec, missing, used_fallback = 0.0, [], set()
    for t, m, d, start in tasks:
        key = f"{m}|[{d},1]"
        part = 0.0
        for P in p_grid(d)[start:]:
            if P // d < P_EDGE_MIN:
                continue
            s = node_seconds(times, key, P)
            if s is None:
                alt = [node_seconds(times, k, P) for k in times if k.endswith(f"|[{d},1]")]
                alt = [x for x in alt if x is not None]
                if not alt:
                    missing.append(f"{key} P={P}")
                    continue
                s = max(alt)
                used_fallback.add(key)
            part += s
        sec += part * (1.0 + SMALL_FRAC)
    l_cpuh = RATIO * sec / 3600.0
    return l_cpuh + OTHER_CPUH, l_cpuh, {"missing": missing, "fallback": sorted(used_fallback)}


def full_tasks():
    """The driver's own task builder (imported read-only): plan(full names, all methods, full.jsonl)."""
    sys.path.insert(0, HERE)
    import run_tml12 as R
    names = [n for c in R.L1_CLASSES for n in R.T.r9_names(c)]
    out = os.path.join(LDIR, "full.jsonl")
    jobs = R.plan(names, list(R.C.METHODS) + list(R.C.OPTIONAL), out)
    return [(n, m, R.T.get(n).dim, start) for n, m, _o, start, _h in jobs], R.ML.p_grid


def decide(g, nonok, total, l_cpuh, det, n_tasks):
    """Returns (exit code, report lines)."""
    rep = [f"tasks of the full mode: {n_tasks}",
           f"rcond (rank / K section): {g['rcond']}",
           "sweep states: " + ", ".join(f"{k}={v}" for k, v in sorted(g["states"].items())),
           f"partial sweeps: {len(g['partial'])} {g['partial']}",
           f"rank-deficient (rank/K < 1) cells: {len(g['rank_def'])}"]
    rep += [f"   {x}" for x in g["rank_def"]]
    rep += [f"n(cheb, {e}) = {n}: {s}" for e, n, s in g["cheb"]]
    rep.append(f"pilot rows: {nonok['rows']}; non-ok rows: {sum(nonok['nonok_rows'].values())} "
               f"{dict(nonok['nonok_rows'])}; non-finite rmse (divergences): "
               f"{sum(nonok['nonfinite'].values())} {dict(nonok['nonfinite'])}; "
               f"non-ok final seeds (logged): {dict(nonok['nonok_seeds'])}")
    rep.append(f"m3 failed / not-computed nodes in non-censored cells: {g['m3']} "
               "(logged, not a stop gate: T-ML-12-p12 m3)")
    fail = []
    if not g["printed"]:
        fail.append("gates file has no 'GATES PRINTED' line")
    if g["traceback"]:
        fail.append("Traceback in the gates file (analysis error)")
    if g["m3"] is None:
        fail.append("m3 line not found in the gates file")
    if g["rcond"] is None:
        fail.append("rank / K section not found in the gates file")
    if not g["cheb"]:
        fail.append("n(cheb, eps) lines not found in the gates file")
    if nonok["rows"] == 0:
        fail.append("pilot jsonl has no rows")
    if sum(nonok["nonok_rows"].values()):
        fail.append(f"non-ok pilot rows: {dict(nonok['nonok_rows'])}")
    if sum(nonok["nonfinite"].values()):
        fail.append(f"divergences (non-finite rmse): {dict(nonok['nonfinite'])}")
    if total is None or det.get("missing"):
        fail.append(f"budget projection not computable (missing times: {det.get('missing')})")
    else:
        rep.append(f"projection: L = {l_cpuh:.1f} CPU-h (RATIO {RATIO}, x{1 + SMALL_FRAC} for nodes "
                   f"P/d < {P_EDGE_MIN}) + other modes {OTHER_CPUH:.0f} = {total:.1f} CPU-h; stop {STOP_CPUH:.0f}"
                   + (f"; fallback times for {det['fallback']}" if det.get("fallback") else ""))
    if fail:
        return 1, rep + ["GATE FAILED: " + x for x in fail] + ["DECISION: NO LAUNCH (gate failed)"]
    if total > STOP_CPUH:
        return 2, rep + [f"BUDGET: projection {total:.1f} > {STOP_CPUH:.0f} CPU-h",
                         "declared cut order (apply in turn while the projection exceeds the stop):"] \
            + [f"   {x}" for x in CUT_ORDER] + ["DECISION: NO LAUNCH (budget; cuts to be applied by the human)"]
    return 0, rep + [f"BUDGET OK: {total:.1f} <= {STOP_CPUH:.0f} CPU-h", "DECISION: LAUNCH"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", default=os.path.join(LDIR, "pilot-r13-gates.txt"))
    ap.add_argument("--jsonl", default=os.path.join(LDIR, "pilot-r13.jsonl"))
    ap.add_argument("--times", default=os.path.join(LDIR, "pilot-r13-times.json"))
    ap.add_argument("--n-tasks-synthetic", type=int, default=None,
                    help="tests only: replace the driver task list by N [1,1] tasks of method B")
    a = ap.parse_args(argv)
    g = parse_gates(open(a.gates).read()) if os.path.exists(a.gates) else parse_gates("")
    nonok = count_nonok(a.jsonl) if os.path.exists(a.jsonl) else count_nonok(os.devnull)
    total, l_cpuh, det, n_tasks = None, None, {}, 0
    if os.path.exists(a.times):
        times = json.load(open(a.times))
        if a.n_tasks_synthetic is not None:
            grid = {1: [8, 16, 768, 1024, 1536], 2: [16, 1536, 3072]}
            tasks, p_grid = [("t", "B", 1, 0)] * a.n_tasks_synthetic, grid.__getitem__
        else:
            tasks, p_grid = full_tasks()
        n_tasks = len(tasks)
        total, l_cpuh, det = project(tasks, times, p_grid)
    else:
        det = {"missing": [f"times file {a.times} absent"]}
    code, rep = decide(g, nonok, total, l_cpuh, det, n_tasks)
    print("\n".join(rep))
    return code


if __name__ == "__main__":
    sys.exit(main())
