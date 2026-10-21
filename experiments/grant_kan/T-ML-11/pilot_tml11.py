#!/usr/bin/env python3
"""T-ML-11 pilot (protocol T-ML-11-p2, P-4).

Cells: ETTh1 x H96 and ETTm1 x H720 (the most expensive cell), seeds 1-2.
Main block: arms A-D, DLinear, PatchTST, iTransformer (+ TimeKAN) with
lradj = type1 (TimeKAN: its own OneCycle schedule), 10 epochs, patience 3.
Length check: arms A-D with lradj = cosine, 10 and 20 epochs.
Runs are executed by a pool of --workers processes with --threads each.
Results: raw/pilot.jsonl (one line per run). Already present runs are skipped,
so the driver can be restarted.
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, "run_tml11.py")
CELLS = [("ETTh1", 96), ("ETTm1", 720)]
SEEDS = [1, 2]  # pilot only; the full run uses seeds 1-10 for every arm and baseline (T-ML-11-p6, M6)
MAIN = ["A", "B", "C", "D", "DLinear", "PatchTST", "iTransformer", "TimeKAN"]


def jobs():
    out = []
    for (d, H), s, m in itertools.product(CELLS, SEEDS, MAIN):
        out.append(dict(dataset=d, horizon=H, method=m, seed=s,
                        lradj="type1", epochs=10))
    for (d, H), s, m, ep in itertools.product(CELLS, SEEDS, "ABCD", (10, 20)):
        out.append(dict(dataset=d, horizon=H, method=m, seed=s,
                        lradj="cosine", epochs=ep))
    # cheapest first inside each cell keeps the pool busy evenly
    return out


def key(j):
    return (j["dataset"], j["horizon"], j["method"], j["seed"], j["lradj"],
            j["epochs"])


def done(tag):
    p = os.path.join(HERE, "raw", f"{tag}.jsonl")
    if not os.path.exists(p):
        return set()
    out = set()
    for ln in open(p):
        r = json.loads(ln)
        if r.get("returncode") == 0:
            out.add(key(r))
    return out


def run(j, tag, threads):
    cmd = [sys.executable, RUNNER, "--dataset", j["dataset"], "--horizon",
           str(j["horizon"]), "--method", j["method"], "--seed", str(j["seed"]),
           "--lradj", j["lradj"], "--epochs", str(j["epochs"]), "--tag", tag,
           "--threads", str(threads)]
    pr = subprocess.run(cmd, capture_output=True, text=True)
    return j, pr.returncode, pr.stdout.strip()[-300:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--methods", default="", help="comma list; empty = all")
    ap.add_argument("--datasets", default="", help="comma list; empty = all")
    ap.add_argument("--exclude", default="", help="comma list dataset:method")
    a = ap.parse_args()
    a.workers = min(a.workers, 4)  # 8 cores, shared with other experiments
    have = done(a.tag)
    meth = set(filter(None, a.methods.split(",")))
    dsets = set(filter(None, a.datasets.split(",")))
    excl = set(filter(None, a.exclude.split(",")))
    todo = [j for j in jobs() if key(j) not in have
            and (not meth or j["method"] in meth)
            and (not dsets or j["dataset"] in dsets)
            and f'{j["dataset"]}:{j["method"]}' not in excl]
    # longest (ETTm1 x 720) first so the tail is short
    todo.sort(key=lambda j: (j["dataset"] != "ETTm1", j["method"] in "ABCD"))
    print(f"{len(todo)} runs to do, {len(have)} done", flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for j, rc, tail in ex.map(lambda j: run(j, a.tag, a.threads), todo):
            print(rc, key(j), tail[-160:], flush=True)


if __name__ == "__main__":
    main()
