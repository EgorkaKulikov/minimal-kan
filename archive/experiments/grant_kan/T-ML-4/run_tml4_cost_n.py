#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-ML-4 (protocol r3): joint slice "error -- n -- time to tolerance".

(i)  epochs to eps in {1e-3, 1e-5, 1e-7}: Adam lr 1e-2, full batch, float64, test
     RMSE checked every 50 epochs, cap 20000 + doubling to 40000 (seeds 1, 2);
     seeds 1-5; 7 targets x 7 variants x n in {5, 10, 20, 40, 80}.
(ii) time per epoch: replicate_kind timing, 40 replicates x 100 epochs, warm-up 20
     discarded, cyclic order, control B_ctrl, torch.set_num_threads(1), run
     SEPARATELY (never inside the 4-process batch): --mode timing.

Variants: B, T, H, EP, ET with s = s* on targets of their own family (on f_Tdelta
gamma = 3), otherwise reference T gamma=3, H kappa=3, EP (1, 3), ET (1, 1.4);
controls Chebyshev (n + 2) and cubic B (n + 3).

Usage: --mode pilot | plan | full | timing-pilot | timing
Raw:   raw/<mode>.jsonl (epochs), raw/<mode>-timing.json
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "common"))

import torch  # noqa: E402

import gk_harness as H  # noqa: E402
import gk_targets as T  # noqa: E402
from gk_runner import run_jobs  # noqa: E402

TARGETS = ("f_T", "f_Tdelta", "f_H", "f_EP", "f_ET", "runge", "mixed")
NS = (5, 10, 20, 40, 80)
EPS = (1e-3, 1e-5, 1e-7)
CAP, EXT = 20000, 40000
OWN = {"f_T": ("T", {"gamma": 3.0}), "f_Tdelta": ("T", {"gamma": 3.0}), "f_H": ("H", {"kappa": 3.0}),
       "f_EP": ("EP", {"p": 1.0, "q": 3.0}), "f_ET": ("ET", {"mu": 1.0, "gamma": 1.4})}


def shape_for(variant, target):
    """s* on targets of the variant's own family, reference values otherwise (= REFERENCE)."""
    if variant in OWN.get(target, (None,))[:1]:
        return OWN[target][1]
    return None


def worker(job):
    tgt = T.get_target(job["target"])
    data = H.make_data(tgt)
    m = H.build_model(job["variant"], [1, 1], job["n"], shape_for(job["variant"], job["target"]))
    ext = EXT if job["seed"] in (1, 2) else None
    r = H.train_tol(m, data, job["seed"], cap=CAP, extend_to=ext, tols=EPS, stop_tol=min(EPS))
    r["n_coef_edge"] = H.n_coef_per_edge(job["variant"], job["n"])
    return r


def plan(mode):
    tgs = ("f_EP",) if mode == "pilot" else TARGETS
    seeds = (1, 2) if mode == "pilot" else (1, 2, 3, 4, 5)
    return [{"id": f"{tg}|{v}|{n}|{s}", "target": tg, "variant": v, "n": n, "seed": s}
            for tg in tgs for v in H.VARIANTS for n in NS for s in seeds]


def timing(mode):
    """Part (ii): per-epoch time for every variant and n; B_ctrl = a second, independent B model."""
    torch.set_num_threads(1)
    reps = 5 if mode == "timing-pilot" else 40
    ns = (5, 80) if mode == "timing-pilot" else NS
    tgt = T.get_target("f_EP")
    data = H.make_data(tgt)
    out = {}
    for n in ns:
        fac = {v: (lambda v=v: H.build_model(v, [1, 1], n)) for v in H.VARIANTS}
        fac["B_ctrl"] = lambda: H.build_model("B", [1, 1], n)
        res = H.time_per_epoch(fac, data, reps=reps, warmup=20, block=100)
        out[str(n)] = {k: {"per_epoch_s": v, "median": statistics.median(v)} for k, v in res.items()}
        print(n, {k: f"{d['median'] * 1e3:.3f} ms" for k, d in out[str(n)].items()}, flush=True)
    return {"replicate_kind": "timing", "reps": reps, "warmup": 20, "block": 100, "timing": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot", "plan", "full", "timing-pilot", "timing"), required=True)
    ap.add_argument("--nproc", type=int, default=4)
    a = ap.parse_args()
    raw = os.path.join(_HERE, "raw")
    if a.mode == "plan":
        print(len(plan("full")), "epoch jobs")
        return
    prov = H.provenance()
    if a.mode.startswith("timing"):
        H.write_json(os.path.join(raw, f"{a.mode}.json"), {"provenance": prov, **timing(a.mode)})
        return
    jobs = plan(a.mode)
    H.write_json(os.path.join(raw, f"{a.mode}-meta.json"),
                 {"protocol": "T-ML-4 r3", "mode": a.mode, "provenance": prov, "n_jobs": len(jobs),
                  "cap": CAP, "extend_to_seeds_1_2": EXT, "eps": EPS})
    run_jobs(jobs, worker, os.path.join(raw, f"{a.mode}.jsonl"), a.nproc)


if __name__ == "__main__":
    main()
