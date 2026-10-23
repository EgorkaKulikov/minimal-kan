#!/usr/bin/env python3
"""Mode L of T-ML-12 (r9 scheme, r11 amendments): P-sweep with the equal 10 + 6 selection, stop rule, final seeds 1-10.

One task = (target, method). For P along the declared grid (1-D: 8 ... 1536; 2-D: x2 up to
P_MAX[2] = 3072, one value in grid, protocol T-ML-12-p11 and budget T-ML-12e-p11)
the method is selected (modeL12.select) and refitted on final seeds (modeL12.final); one JSON line
per (target, method, P) is appended to the output. The sweep of a task stops when eps = 1e-5
holds at the last three nodes for every final seed (declared stop rule, T-ML-12c-p9) or at P_max. Every method, Chebyshev included, runs on the whole
grid (r11, NB1).
Resumable (r12, plan-critique-protocols-11, M-A): a (target, method) is done only if its sweep is
'complete' (last grid node computed) or 'stopped' by the declared rule on its last three nodes
(modeL12.sweep_state); a partial sweep (crash, kill) is resumed at the next grid node with its
history rebuilt from the rows already written. Unparseable (truncated) lines are skipped.

Usage:
  run_tml12.py --mode pilot --nproc 3          # pilot P-12: c_hk_mid, c_dp_mid, g_mid, p3
  run_tml12.py --mode full  --nproc 3          # all 24 L = 1 r9 targets (classes P, G, E, C, A)
  run_tml12.py --targets c_hk_low --methods phi_hat B --out raw/L/x.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

from minimal_kan.bench.grant_bench import modeL12 as ML          # noqa: E402
from minimal_kan.bench.grant_bench import modeL12_cfg as C       # noqa: E402
from minimal_kan.bench.grant_bench import targets12 as T         # noqa: E402
from minimal_kan.bench.grant_bench import edges12_stable as ES    # noqa: E402  (p13: stable T/H frames)
from minimal_kan.bench.grant_bench import region12 as RG          # noqa: E402  (T-ML-12L-p1: error away from the singularity)

PILOT = ("c_hk_mid", "c_dp_mid", "g_mid", "p3", "a2")   # r12 (m5): a2 measures [2,1] at P >= 1536
L1_CLASSES = ("polynomial", "harmonic", "exponential", "mixed", "additive")


def _enable_stable():
    """p13: every minimal-spline edge uses the well-conditioned T/H frames (generating_local, commit c777ff5).
    Called in the parent and in every worker task; returns the frame label written into each row."""
    ES.use_stable_ms(True)
    assert ES.stable_ms_enabled()
    return "stable-c777ff5"


def _git():
    try:
        h = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"]).decode().strip()
        d = subprocess.call(["git", "-C", ROOT, "diff", "--quiet"]) != 0
        return h, d
    except Exception:
        return "?", True


def read_rows(out):
    """Rows of the output, skipping unparseable (truncated) lines; duplicates of one node keep the last."""
    by = {}
    if not os.path.exists(out):
        return by
    for line in open(out):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            print("skip unparseable line in", out, flush=True)
            continue
        by.setdefault((r["target"], r["method"]), {})[r["P_budget"]] = r
    return {k: [v[P] for P in sorted(v)] for k, v in by.items()}


def history_of(rows):
    return [r.get("final", []) if r.get("status") == "ok" else [] for r in rows]


def plan(names, methods, out):
    """Jobs (name, method, out, start index, history) for every sweep that is neither complete nor
    stopped by the declared rule (r12, M-A)."""
    have = read_rows(out)
    jobs = []
    for n in names:
        dim = T.get(n).dim
        grid = ML.p_grid(dim)
        for m in methods:
            rows = have.get((n, m), [])
            computed = [r["P_budget"] for r in rows]
            assert computed == grid[:len(computed)], (n, m, computed)     # a grid prefix
            hist = history_of(rows)
            if ML.sweep_state(computed, hist, dim) in ("complete", "stopped"):
                continue
            jobs.append((n, m, out, len(computed), hist))
    return jobs


def task(args):
    name, method, out = args[:3]
    start, history = (args[3], list(args[4])) if len(args) > 3 else (0, [])
    region = bool(args[5]) if len(args) > 5 else False          # T-ML-12L-p1: --region-errors
    import torch
    torch.set_num_threads(1)
    frames = _enable_stable()
    tgt = T.get(name)
    grid = ML.p_grid(tgt.dim)
    rows = 0
    commit, dirty = _git()
    for P in grid[start:]:
        t0 = time.perf_counter()
        sel = ML.select(method, name, P)
        if sel is None:
            row = {"target": name, "cls": tgt.cls, "method": method, "P_budget": P,
                   "status": "no admissible configuration"}
            history.append([])
        else:
            fin = ML.final(name, P, sel, extra=RG.extra_for(tgt) if region else None)
            history.append(fin)
            log = [e for e in sel["log"] if e.get("admissible")]
            row = {"target": name, "cls": tgt.cls, "method": method, "P_budget": P,
                   "status": "ok", "K": sel["K"], "chosen": sel["chosen_desc"],
                   "val": sel["val"], "K_eff": sel["K_eff"], "n_admissible": sel["n_admissible"],
                   "n_solves": sel["n_solves"], "t_select": sel["t_select"],
                   "sel_log": log, "final": fin}
        row.update({"seconds": time.perf_counter() - t0, "commit": commit, "dirty": dirty,
                    "protocol": "T-ML-12 r13 (README-p13; r9-r12 files as amended)", "ms_frames": frames})
        if region:
            row["region_addendum"] = "T-ML-12L-p1"
        with open(out, "a") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        rows += 1
        if ML.holds_all(history, 1e-5):
            break
    return name, method, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot", "full"), default=None)
    ap.add_argument("--targets", nargs="*")
    ap.add_argument("--methods", nargs="*", default=list(C.METHODS) + list(C.OPTIONAL))
    ap.add_argument("--nproc", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--region-errors", action="store_true",
                    help="T-ML-12L-p1: also record RMSE/max on {|x-c|>delta} for kink/peak targets")
    a = ap.parse_args()
    if a.targets:
        names = a.targets
    elif a.mode == "pilot":
        names = list(PILOT)
    else:
        names = [n for c in L1_CLASSES for n in T.r9_names(c)]
    _enable_stable()
    default = {"pilot": "pilot-r13"}.get(a.mode, a.mode or "custom")            # r13: new pilot file (stable frames)
    out = a.out or os.path.join(HERE, "..", "raw", "L", f"{default}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    jobs = [j + (a.region_errors,) for j in plan(names, a.methods, out)]
    print(f"{len(jobs)} tasks -> {out} (resumed partial: {sum(1 for j in jobs if j[3] > 0)})",
          flush=True)
    with Pool(a.nproc) as pool:
        for n, m, k in pool.imap_unordered(task, jobs):
            print(time.strftime("%H:%M:%S"), n, m, k, "nodes", flush=True)


if __name__ == "__main__":
    main()
