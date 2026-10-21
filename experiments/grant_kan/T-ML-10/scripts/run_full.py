"""T-ML-10 full run driver (protocols T-ML-10.md, -p2, -p3, -p5, -p6, README-p5/p6/p7).

Stages (each resumable: raw JSONL is appended per finished job, finished keys are skipped):
  select : 72 cells x 8 methods x 16 configurations x selection seeds 101-103, cap 10000,
           report point = minimal training loss, slices best-up-to 2000 / 10000 recorded.
           Choice per (cell, method): min over configurations of the median RMSE_val at
           best-up-to-10000 (configurations with an unfinished/failed job are not chosen).
  refit  : chosen configuration, train on all 1000 points, final seeds 1-10 for all 8
           methods in all cells, cap 10000 (stop at RMSE_train <= 1e-12).
  double : rule 12 check: the 16 cells with P = 100 x 8 methods x seeds 1-2, cap 20000
           (compared with the refit at 10000 by `analyse`).
  lr     : lr slice (supp): lr in {3e-3, 3e-2}, P = 100, classes (a) and (b); selection is
           repeated at each lr with the same rule, then refit with seeds 1-10.
  plan   : print the number of jobs and the CPU estimate per stage (no training).
Own edges (phi-hat, B) are initialised by variant (b) of rule 13; RBF-KAN uses the FastKAN
LayerNorm only on inputs of dimension > 2. Every process uses torch.set_num_threads(1).

Usage (repository root):
  PYTHONPATH=src python experiments/grant_kan/T-ML-10/scripts/run_full.py plan
  PYTHONPATH=src nohup python experiments/grant_kan/T-ML-10/scripts/run_full.py select --procs 6 &
  ... then refit, double, lr in this order (each needs the previous stage finished).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from grant_bench import methods, targets10, train  # noqa: E402

RAW = os.path.join(HERE, "..", "raw", "full")
SEL_SEEDS = [101, 102, 103]
FIN_SEEDS = list(range(1, 11))
CAP = 10000
LR = 1e-2
LR_SLICE = [3e-3, 3e-2]
CLASS_AB = ("a", "b")


def _path(stage, lr=LR):
    tag = "" if lr == LR else f"_lr{lr:g}"
    return os.path.join(RAW, f"{stage}{tag}.jsonl")


def _key(j):
    return "|".join(str(j[k]) for k in ("target", "P", "method", "cfg_id", "seed", "lr", "phase",
                                        "cap"))


def _load(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def select_jobs(cells, lr=LR):
    out = []
    for name, P in cells:
        g = methods.grids(targets10.ARCH[name])     # r11 (NM3): RBF grid depends on the architecture
        for m in methods.METHODS:
            for ci, cfg in enumerate(g[m]):
                for s in SEL_SEEDS:
                    out.append({"method": m, "cfg": cfg, "cfg_id": ci, "target": name, "P": P,
                                "seed": s, "epochs": [2000, CAP], "lr": lr, "phase": "select",
                                "cap": CAP, "threads": 1})
    return out


def choose(recs):
    """{(target, P, method): cfg_id} by min median RMSE_val at best-up-to-CAP."""
    by = {}
    for r in recs:
        by.setdefault((r["target"], r["P"], r["method"], r["cfg_id"]), []).append(r)
    med = {}
    for (t, P, m, c), rs in by.items():
        if len(rs) < len(SEL_SEEDS) or any(x["status"] != "ok" for x in rs):
            continue
        v = [x.get(f"rmse_val_{CAP}") for x in rs]
        if any(x is None or not math.isfinite(x) for x in v):
            continue
        med[(t, P, m, c)] = st.median(v)
    best = {}
    for (t, P, m, c), v in med.items():
        k = (t, P, m)
        if k not in best or v < best[k][1]:
            best[k] = (c, v)
    return {k: c for k, (c, _) in best.items()}


def refit_jobs(choice, seeds, cap, lr=LR, phase="refit"):
    out = []
    for (name, P, m), ci in sorted(choice.items()):
        g = methods.grids(targets10.ARCH[name])
        for s in seeds:
            out.append({"method": m, "cfg": g[m][ci], "cfg_id": ci, "target": name, "P": P,
                        "seed": s, "epochs": [cap], "lr": lr, "phase": phase, "cap": cap,
                        "threads": 1})
    return out


def _work(j):
    jj = dict(j)
    jj["phase"] = "refit" if j["phase"] in ("refit", "double") else j["phase"]
    try:
        r = train.run_job(jj)
    except Exception as e:  # recorded, never dropped
        r = dict(jj, status="exception", error=repr(e))
    r["phase"] = j["phase"]
    r["key"] = _key(j)
    return r


def run_pool(todo_all, path, procs):
    os.makedirs(RAW, exist_ok=True)
    done = {r["key"] for r in _load(path)}
    todo = [j for j in todo_all if _key(j) not in done]
    print(f"{path}: {len(todo)} jobs to run ({len(done)} done)", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(procs) as pool, open(path, "a") as f:
        for i, r in enumerate(pool.imap_unordered(_work, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 100 == 0:
                print(f"{i}/{len(todo)} {time.time() - t0:.0f} s", flush=True)
    print("done", path, time.time() - t0, flush=True)


def _cells_lr():
    return [(n, 100) for n in targets10.RAW if targets10.CLASS[n] in CLASS_AB
            and 100 in targets10.P_GRID[str(targets10.ARCH[n])]]


def stage(name, procs):
    cells = targets10.cells()
    if name == "select":
        run_pool(select_jobs(cells), _path("select"), procs)
    elif name == "refit":
        ch = choose(_load(_path("select")))
        json.dump({"|".join(map(str, k)): v for k, v in ch.items()},
                  open(os.path.join(RAW, "choice.json"), "w"), indent=0)
        run_pool(refit_jobs(ch, FIN_SEEDS, CAP), _path("refit"), procs)
    elif name == "double":
        ch = {k: v for k, v in choose(_load(_path("select"))).items() if k[1] == 100}
        run_pool(refit_jobs(ch, [1, 2], 2 * CAP, phase="double"), _path("double"), procs)
    elif name == "lr":
        for lr in LR_SLICE:
            run_pool(select_jobs(_cells_lr(), lr), _path("select", lr), procs)
            ch = choose(_load(_path("select", lr)))
            run_pool(refit_jobs(ch, FIN_SEEDS, CAP, lr), _path("refit", lr), procs)
    else:
        raise ValueError(name)


# ---------------------------------------------------------------- plan / budget
def _epoch_ms():
    """Single-thread ms/epoch per (method, arch, P) from raw/epoch_timings.json."""
    p = os.path.join(HERE, "..", "raw", "epoch_timings.json")
    return {(r["method"], str(r["arch"]), r["P"]): r["ms_per_epoch"] for r in json.load(open(p))}


def plan():
    ms = _epoch_ms()
    cells = targets10.cells()

    def cost(jobs, epochs):
        n, h = 0, 0.0
        for j in jobs:
            w = targets10.ARCH[j["target"]]
            if methods.budget_size(j["method"], j["cfg"], w, j["P"]) is None:
                continue
            n += 1
            h += ms[(j["method"], str(w), j["P"])] * epochs / 3.6e6
        return n, h

    sel = select_jobs(cells)
    fake = {(n, P, m): 0 for n, P in cells for m in methods.METHODS}
    rows = [("select", *cost(sel, CAP)),
            ("refit (upper: cap reached)", *cost(refit_jobs(fake, FIN_SEEDS, CAP), CAP)),
            ("double", *cost(refit_jobs({k: v for k, v in fake.items() if k[1] == 100},
                                        [1, 2], 2 * CAP), 2 * CAP))]
    lrc = _cells_lr()
    fl = {(n, P, m): 0 for n, P in lrc for m in methods.METHODS}
    s1, h1 = cost(select_jobs(lrc), CAP)
    s2, h2 = cost(refit_jobs(fl, FIN_SEEDS, CAP), CAP)
    rows.append(("lr slice (2 lr)", 2 * (s1 + s2), 2 * (h1 + h2)))
    tot = sum(r[2] for r in rows)
    for r in rows:
        print(f"{r[0]:28s} jobs {r[1]:6d}  CPU-h {r[2]:7.1f}")
    print(f"{'total':28s} jobs {sum(r[1] for r in rows):6d}  CPU-h {tot:7.1f}")
    return rows, tot


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["plan", "select", "refit", "double", "lr"])
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    plan() if a.stage == "plan" else stage(a.stage, a.procs)
