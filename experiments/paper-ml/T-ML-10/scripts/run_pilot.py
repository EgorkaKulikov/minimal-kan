"""T-ML-10 pilot (T-ML-10-p3.md): ranking check 2000 vs 10000 epochs + epoch timings.

Cells: a1 x P = 100 ([1,1]) and comp2d_harm x P = 100 ([2,5,1]); 8 methods x 16
configurations x selection seeds 101-103; one training to 10000 epochs per job with
RMSE_val recorded at 2000 and 10000. Jobs run in a pool of --procs processes, each
torch.set_num_threads(1); raw JSONL is appended per finished job (resumable).
Timings (--timings): sequential, outside the pool, 300 epochs per method x cell.

Usage (from the repository root):
  PYTHONPATH=src python experiments/grant_kan/T-ML-10/scripts/run_pilot.py --timings
  PYTHONPATH=src nohup python experiments/grant_kan/T-ML-10/scripts/run_pilot.py --procs 4 &
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from grant_bench import methods, targets10, train  # noqa: E402

RAW = os.path.join(HERE, "..", "raw")
CELLS = [("a1", 100), ("comp2d_harm", 100)]
SEEDS = [101, 102, 103]
EPOCHS = [2000, 10000]


def jobs():
    out = []
    for name, P in CELLS:
        g = methods.grids(targets10.ARCH[name])   # r11 (NM3)
        for m in methods.METHODS:
            for ci, cfg in enumerate(g[m]):
                for s in SEEDS:
                    out.append({"method": m, "cfg": cfg, "cfg_id": ci, "target": name,
                                "P": P, "seed": s, "epochs": EPOCHS, "lr": 1e-2,
                                "phase": "select", "threads": 1})
    return out


def key(j):
    return f"{j['target']}|{j['P']}|{j['method']}|{j['cfg_id']}|{j['seed']}"


def _work(j):
    try:
        r = train.run_job(j)
    except Exception as e:  # recorded as a failed job, never dropped
        r = dict(j, status="exception", error=repr(e))
    r["key"] = key(j)
    return r


def run_pool(procs: int):
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, "pilot.jsonl")
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {json.loads(line)["key"] for line in f if line.strip()}
    todo = [j for j in jobs() if key(j) not in done]
    print(f"{len(todo)} jobs to run ({len(done)} done)", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(procs) as pool, open(path, "a") as f:
        for i, r in enumerate(pool.imap_unordered(_work, todo), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"{i}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)
    print("done", time.time() - t0, flush=True)


def run_timings():
    os.makedirs(RAW, exist_ok=True)
    out = []
    for name, P in CELLS:
        g = methods.grids(targets10.ARCH[name])   # r11 (NM3)
        for m in methods.METHODS:
            j = {"method": m, "cfg": g[m][0], "cfg_id": 0, "target": name, "P": P,
                 "seed": 101, "epochs": [300], "lr": 1e-2, "phase": "timing", "threads": 1}
            r = train.run_job(j)
            out.append({k: r.get(k) for k in ("method", "target", "P", "size", "P_act",
                                              "s_per_epoch", "status")})
            print(out[-1], flush=True)
    with open(os.path.join(RAW, "pilot_timings.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--timings", action="store_true")
    a = ap.parse_args()
    run_timings() if a.timings else run_pool(a.procs)
