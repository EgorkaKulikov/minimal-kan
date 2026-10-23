"""T-ML-10 check N5 (README-p7): RBF-KAN with the FastKAN LayerNorm on the second layer of
[2,5,1] (input_dim 5 > 2) against the same RBF-KAN without it.

Cell of the pilot with [2,5,1]: comp2d_harm x P = 100. Both arms: 16 configurations x seeds
1-10, cap 10000, report point = minimal training loss, slices "best up to" 2000 / 10000.
Selection rule as in the protocol: min over configurations of the median RMSE_val.
r11 (finding NM3 of plan-critique-protocols-10): ``--r11`` re-checks RBF-KAN on [2,5,1] with the
architecture-dependent grid of T-ML-10-p7 (width x centres x LN {on, off}, base on), seeds 1-10,
written to n5_rbf_r11.jsonl; the r7 arms (old grid with base {on, off}) are kept unchanged.
Usage: PYTHONPATH=src python experiments/grant_kan/T-ML-10/scripts/check_n5_rbf.py --procs 3
       PYTHONPATH=src python experiments/grant_kan/T-ML-10/scripts/check_n5_rbf.py --analyse
       PYTHONPATH=src python experiments/grant_kan/T-ML-10/scripts/check_n5_rbf.py --r11 --procs 3
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from grant_bench import methods, targets10, train  # noqa: E402

RAW = os.path.join(HERE, "..", "raw")
OUT = os.path.join(RAW, "n5_rbf.jsonl")
CELL = ("comp2d_harm", 100)
SEEDS = list(range(1, 11))


def jobs_r11():
    """[2,5,1] grid of T-ML-10-p7 (LN is a grid axis): one arm, LayerNorm per configuration."""
    out = []
    for ci, cfg in enumerate(methods.grids(targets10.ARCH[CELL[0]])["rbf"]):
        for s in SEEDS:
            out.append({"method": "rbf", "cfg": cfg, "cfg_id": ci, "target": CELL[0],
                        "P": CELL[1], "seed": s, "epochs": [2000, 10000], "lr": 1e-2,
                        "phase": "select", "threads": 1, "rbf_layernorm": True})
    return out


def jobs():
    out = []
    for ln in (True, False):
        # r7 arms: the grid of the T-ML-10 pilot (width x centres x base), as run
        for ci, cfg in enumerate(methods.grids([1, 1])["rbf"]):
            for s in SEEDS:
                out.append({"method": "rbf", "cfg": cfg, "cfg_id": ci, "target": CELL[0],
                            "P": CELL[1], "seed": s, "epochs": [2000, 10000], "lr": 1e-2,
                            "phase": "select", "threads": 1, "rbf_layernorm": ln})
    return out


def key(j):
    return f"{int(j['rbf_layernorm'])}|{j['cfg_id']}|{j['seed']}"


def _work(j):
    try:
        r = train.run_job(j)
    except Exception as e:
        r = dict(j, status="exception", error=repr(e))
    r["key"] = key(j)
    return r


def run(procs, r11=False):
    os.makedirs(RAW, exist_ok=True)
    out_path = OUT.replace(".jsonl", "_r11.jsonl") if r11 else OUT
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["key"] for l in open(out_path) if l.strip()}
    todo = [j for j in (jobs_r11() if r11 else jobs()) if key(j) not in done]
    print(f"{len(todo)} jobs ({len(done)} done)", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(procs) as pool, open(out_path, "a") as f:
        for i, r in enumerate(pool.imap_unordered(_work, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"{i}/{len(todo)} {time.time() - t0:.0f} s", flush=True)
    print("done", flush=True)


def analyse():
    recs = [json.loads(l) for l in open(OUT) if l.strip()]
    res = {}
    for ln in (True, False):
        rs = [r for r in recs if r["rbf_layernorm"] == ln and r["status"] == "ok"]
        by = {}
        for r in rs:
            by.setdefault(r["cfg_id"], []).append(r)
        med = {ep: {c: st.median(x[f"rmse_val_{ep}"] for x in v) for c, v in by.items()}
               for ep in (2000, 10000)}
        order = sorted(med[10000], key=med[10000].get)
        res[ln] = {"n_ok": len(rs), "n_div": sum(r["diverged"] for r in rs),
                   "P_act": sorted({r["P_act"] for r in rs}),
                   "best_10000": order[0], "best_2000": min(med[2000], key=med[2000].get),
                   "val_best": med[10000][order[0]], "order": order,
                   "med_test_like": med[10000]}
    print(json.dumps({str(k): {kk: vv for kk, vv in v.items() if kk != "med_test_like"}
                      for k, v in res.items()}, indent=1))
    json.dump({str(k): v for k, v in res.items()},
              open(os.path.join(RAW, "n5_rbf_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--r11", action="store_true")
    a = ap.parse_args()
    analyse() if a.analyse else run(a.procs, a.r11)
