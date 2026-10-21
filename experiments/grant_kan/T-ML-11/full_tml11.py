#!/usr/bin/env python3
"""T-ML-11 full-run driver (T-ML-11-p6: seeds 1-10 for every arm and baseline;
T-ML-11-p7, reserve step (iii) decided by the author 2026-10-22: PatchTST on ETTm1
with seeds 1-3 only, compute cost on CPU; it enters no hypothesis).

Jobs: 8 cells (ETTh1, ETTm1 x H 96/192/336/720) x {A, B, C, D, DLinear,
PatchTST, iTransformer, TimeKAN} x seeds 1-10, lradj type1, 10 epochs.
Conditional supp block (only with --supp, if the pilot length check
triggered): ETTh1 x 4 H x A-D x seeds 1-10, lradj cosine, 20 epochs.

Ordering (declared in results/T-ML-11-launch.md): cheapest first so that
whole cells finish early -- ETTh1 before ETTm1, H ascending, DLinear and the
arms before the transformers, PatchTST ETTm1 last. Pilot rows are NOT reused
(different tag). Resumable: the runner skips runs that already succeeded
under the same tag and claims runs atomically.
"""
import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, "run_tml11.py")
DATASETS = ("ETTh1", "ETTm1")
HORIZONS = (96, 192, 336, 720)
SEEDS = tuple(range(1, 11))
# T-ML-11-p7: reduced seeds for (dataset, method) pairs, compute cost only.
REDUCED_SEEDS = {("ETTm1", "PatchTST"): (1, 2, 3)}


def seeds_for(dataset, method):
    return REDUCED_SEEDS.get((dataset, method), SEEDS)
METHODS = ("DLinear", "A", "B", "C", "D", "TimeKAN", "iTransformer", "PatchTST")
COST_RANK = {m: i for i, m in enumerate(METHODS)}


def jobs(supp=False, exclude=()):
    out = []
    for d, h, m in itertools.product(DATASETS, HORIZONS, METHODS):
        if f"{d}:{m}" in exclude:
            continue
        for s in seeds_for(d, m):
            out.append(dict(dataset=d, horizon=h, method=m, seed=s, lradj="type1", epochs=10))
    if supp:
        for h, m, s in itertools.product(HORIZONS, "ABCD", SEEDS):
            out.append(dict(dataset="ETTh1", horizon=h, method=m, seed=s, lradj="cosine", epochs=20))
    out.sort(key=order_key)
    return out


def order_key(j):
    # PatchTST on ETTm1 is the declared tail; everything else cheap-first.
    tail = j["dataset"] == "ETTm1" and j["method"] == "PatchTST"
    return (tail, j["dataset"] != "ETTh1", j["horizon"], COST_RANK[j["method"]], j["seed"])


def run(j, tag, threads, py):
    cmd = [py, RUNNER, "--dataset", j["dataset"], "--horizon", str(j["horizon"]),
           "--method", j["method"], "--seed", str(j["seed"]), "--lradj", j["lradj"],
           "--epochs", str(j["epochs"]), "--tag", tag, "--threads", str(threads)]
    pr = subprocess.run(cmd, capture_output=True, text=True)
    return j, pr.returncode, pr.stdout.strip()[-200:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--supp", action="store_true")
    ap.add_argument("--exclude", default="", help="comma list dataset:method (declared reserve steps only)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.workers = min(a.workers, 4)
    excl = tuple(filter(None, a.exclude.split(",")))
    todo = jobs(a.supp, excl)
    print(f"{len(todo)} runs planned (runner skips completed ones)", flush=True)
    if a.dry_run:
        for j in todo[:20]:
            print(j)
        return 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for j, rc, tail in ex.map(lambda j: run(j, a.tag, a.threads, sys.executable), todo):
            print(rc, j["dataset"], j["horizon"], j["method"], j["seed"], j["lradj"], tail[-120:], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
