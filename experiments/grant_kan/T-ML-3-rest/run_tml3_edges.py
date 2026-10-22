#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-ML-3 (protocol r3): structure of sep/comp targets in the trained first-layer edges.

Measure: D(g, f) = min_{a,b} ||g - a - b f||_2 / ||g - mean g||_2 on 2000 uniform points
of [-1, 1].  D_own = min(D(g, f_p), D(g, ln f_p)) (ln only where f_p > 0 on [-1, 1]:
cosh 3t); D_for = min over F' = F without the own component and its affine copies.
Significant edge: ||g - mean g||_inf > 1e-3.  Per run: pi = share of significant
first-layer edges with D_own <= 0.1 D_for; verdict per target = median of pi over
seeds (>= 0.8 "reflected", < 0.5 "not reflected", otherwise "partly") -- descriptive
thresholds declared in the protocol.  F is fixed before the run; argmin_F is never
reported as a recovered formula (boundary G2).

Architectures [2,2,1], [2,5,1]; n = 10 on all edges; w^r = 0; s not trained.
Adam lr 1e-2, full batch, float64; n_train 1000, n_test 2000, one data seed;
5000 epochs + doubling to 10000 on seeds 1-2 (rule 12); seeds 1-10.

Usage: --mode pilot | plan | full.   Raw: raw/<mode>.jsonl
"""
from __future__ import annotations

import argparse
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "common"))

import torch  # noqa: E402

import gk_harness as H  # noqa: E402
import gk_targets as T  # noqa: E402
from gk_runner import run_jobs  # noqa: E402

F64 = torch.float64
EPOCHS, EXT = 5000, 10000
TP = torch.linspace(-1.0, 1.0, 2000, dtype=F64)

_e, _s, _c = torch.exp, torch.sin, torch.cos
FOREIGN = {
    "t": lambda t: t, "t^2": lambda t: t * t,
    "sin(4t+4)": lambda t: _s(4 * t + 4), "cos(4t+4)": lambda t: _c(4 * t + 4),
    "sin 3t": lambda t: _s(3 * t), "cos 3t": lambda t: _c(3 * t),
    "sinh 3t": lambda t: torch.sinh(3 * t), "cosh 3t": lambda t: torch.cosh(3 * t),
    "e^-t sin(1.4t+0.4)": lambda t: _e(-t) * _s(1.4 * t + 0.4),
    "e^-t cos 1.4t": lambda t: _e(-t) * _c(1.4 * t),
}
# target -> (own components (coordinate 1, coordinate 2), own family, s*)
TARGETS = {
    "sep2d_harm": (("sin(4t+4)", "cos(4t+4)"), "T", {"gamma": 4.0}),
    "comp2d_harm": (("t", "t"), "T", {"gamma": 4.0}),
    "sep2d_harm3": (("sin 3t", "cos 3t"), "T", {"gamma": 3.0}),
    "sep2d_exp": (("sinh 3t", "cosh 3t"), "H", {"kappa": 3.0}),
    "comp2d_exp": (("t", "t"), "H", {"kappa": 3.0}),
    "sep2d_et": (("e^-t sin(1.4t+0.4)", "e^-t cos 1.4t"), "ET", {"mu": 1.0, "gamma": 1.4}),
}
WIDTHS = ((2, 2, 1), (2, 5, 1))


def D(g, f):
    """Relative affine distance min_{a,b} ||g - a - b f|| / ||g - mean g||."""
    A = torch.stack([torch.ones_like(f), f], dim=1)
    sol = torch.linalg.lstsq(A, g[:, None], driver="gelsd").solution
    r = g - (A @ sol)[:, 0]
    den = float(torch.linalg.norm(g - g.mean()))
    return float(torch.linalg.norm(r)) / den if den > 0 else float("nan")


def _affine_equal(f1, f2):
    return D(f1, f2) < 1e-10


def edge_scores(g, own_name):
    """(D_own, D_for, argmin name over F') for one edge g on TP."""
    fo = FOREIGN[own_name](TP)
    d_own = D(g, fo)
    if bool((fo > 0).all()):
        d_own = min(d_own, D(g, torch.log(fo)))
    best, best_name = float("inf"), None
    for k, fn in FOREIGN.items():
        f = fn(TP)
        if k == own_name or _affine_equal(f, fo):
            continue
        v = D(g, f)
        if v < best:
            best, best_name = v, k
    return d_own, best, best_name


def worker(job):
    own, fam, s_star = TARGETS[job["target"]]
    v = job["variant"]
    shape = s_star if v == fam else None
    tgt = T.get_target(job["target"])
    data = H.make_data(tgt)
    m = H.build_model(v, list(job["widths"]), 10, shape)
    ext = EXT if job["seed"] in (1, 2) else None
    r = H.train_tol(m, data, job["seed"], cap=EPOCHS, extend_to=ext, tols=(1e-2, 1e-4), stop_tol=None,
                    check_every=250)
    with torch.no_grad():
        G = H.edge_functions(m, 0, TP)                    # (2000, N1, 2)
    edges = []
    for q in range(G.shape[1]):
        for p in range(G.shape[2]):
            g = G[:, q, p]
            amp = float((g - g.mean()).abs().max())
            sig = amp > 1e-3
            d_own, d_for, nm = edge_scores(g, own[p]) if sig else (float("nan"),) * 2 + (None,)
            edges.append({"q": q, "p": p, "amp": amp, "significant": sig, "D_own": d_own,
                          "D_for": d_for, "nearest_foreign": nm,
                          "own_closer": bool(sig and d_own <= 0.1 * d_for)})
    sig = [e for e in edges if e["significant"]]
    pi = (sum(e["own_closer"] for e in sig) / len(sig)) if sig else float("nan")
    r.pop("curve", None)
    r.update({"edges": edges, "pi": pi, "n_significant": len(sig),
              "shape": shape, "learned_1e-2": r["rmse_test"] <= 1e-2})
    return r


def plan(mode):
    if mode == "pilot":
        tgs, ws, seeds = ("sep2d_harm3",), ((2, 2, 1),), (1, 2)
    else:
        tgs, ws, seeds = tuple(TARGETS), WIDTHS, tuple(range(1, 11))
    return [{"id": f"{tg}|{'-'.join(map(str, w))}|{v}|{s}", "target": tg, "widths": list(w),
             "variant": v, "seed": s} for tg in tgs for w in ws for v in H.VARIANTS for s in seeds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot", "plan", "full"), required=True)
    ap.add_argument("--nproc", type=int, default=4)
    a = ap.parse_args()
    raw = os.path.join(_HERE, "raw")
    if a.mode == "plan":
        print(len(plan("full")), "runs")
        return
    jobs = plan(a.mode)
    H.write_json(os.path.join(raw, f"{a.mode}-meta.json"),
                 {"protocol": "T-ML-3 r3", "mode": a.mode, "provenance": H.provenance(),
                  "n_jobs": len(jobs), "epochs": EPOCHS, "extend_to_seeds_1_2": EXT,
                  "foreign": list(FOREIGN), "targets": {k: list(v[0]) for k, v in TARGETS.items()}})
    run_jobs(jobs, worker, os.path.join(raw, f"{a.mode}.jsonl"), a.nproc)


if __name__ == "__main__":
    main()
