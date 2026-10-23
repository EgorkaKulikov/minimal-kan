#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-ML-6 supp (protocol T-ML-6 r3, line 21: "Supp: L = 2, comp2d_harm = sin(2(t1 + t2) + 4), dN/dt_i";
seeds 1-10 for L = 2, line 32).  Descriptive only (no hypothesis is declared for supp).

Declared reading, written BEFORE the run (results/T-ML-6.md, section "supp"):
  network       [2, 5, 1] (the L = 2 width of the kan1/T-ML-10 L = 2 cells), w^r = 0, all edges one variant,
                hidden values clamped to [-1, 1] by the layers (same for every variant);
  variants      the 7 of part D (B, T, H, EP, ET; controls Chebyshev, cubic B), reference shapes of gk_harness;
  n             {5, 10, 20, 40} on every edge;  seeds 1-10;
  data          gk_harness.make_data (1000 train / 2000 test, uniform on [-1,1]^2, data_seed fixed);
  training      exactly as part D: Adam lr 1e-2, full batch, float64, stop at TRAINING RMSE 1e-12 or 20000
                epochs, doubling to 40000 on seeds 1-2; reported point = minimal training RMSE;
  metric        e'_i = ||dN/dt_i - df/dt_i||_2 / ||df/dt_i||_inf on the 2000 test points (autograd through the
                network for every variant), i = 1, 2;  e' = max(e'_1, e'_2);  rmse_test for the values.
  no LSQ ceiling (the network is nonlinear in its parameters).
"""
from __future__ import annotations

import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "common"))
sys.path.insert(0, _HERE)

import torch  # noqa: E402

import gk_harness as H  # noqa: E402
import gk_targets as T  # noqa: E402
from gk_runner import run_jobs  # noqa: E402

CAP, EXT = 20000, 40000
NS = (5, 10, 20, 40)
SEEDS = tuple(range(1, 11))
TARGET = "comp2d_harm"
WIDTHS = [2, 5, 1]


def e_prime_net(model, target, x):
    xx = x.detach().clone().requires_grad_(True)
    y = model(xx).squeeze(-1).sum()
    (g,) = torch.autograd.grad(y, xx)
    f = target.grad(x)
    out = {}
    for i in range(2):
        out[f"e_prime_{i + 1}"] = float(torch.sqrt(((g[:, i] - f[:, i]) ** 2).mean()) / f[:, i].abs().max())
    out["e_prime"] = max(out["e_prime_1"], out["e_prime_2"])
    return out


def worker(job):
    tgt = T.get_target(TARGET)
    data = H.make_data(tgt)
    m = H.build_model(job["variant"], WIDTHS, job["n"])
    cap = job.get("cap", CAP)
    ext = (job.get("ext", EXT) if job["seed"] in (1, 2) else None)
    r = H.train_tol(m, data, job["seed"], cap=cap, extend_to=ext, tols=(1e-12,), stop_tol=1e-12,
                    metric="train")
    r.update(e_prime_net(m, tgt, data[2]))
    r["widths"] = WIDTHS
    return r


def plan(smoke=False):
    if smoke:
        return [{"id": f"smoke|{v}|5|1", "variant": v, "n": 5, "seed": 1, "cap": 200, "ext": 400}
                for v in ("B", "T")]
    return [{"id": f"{TARGET}|{v}|{n}|{s}", "variant": v, "n": n, "seed": s}
            for v in H.VARIANTS for n in NS for s in SEEDS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "supp", "plan"), required=True)
    ap.add_argument("--nproc", type=int, default=2)
    a = ap.parse_args()
    raw = os.path.join(_HERE, "raw")
    if a.mode == "plan":
        print(len(plan()), "jobs")
        return
    torch.set_num_threads(1)
    jobs = plan(a.mode == "smoke")
    H.write_json(os.path.join(raw, f"{a.mode}-L2-meta.json"),
                 {"protocol": "T-ML-6 r3 supp (declared reading in results/T-ML-6.md)", "mode": a.mode,
                  "provenance": H.provenance(), "n_jobs": len(jobs), "widths": WIDTHS, "target": TARGET,
                  "cap": CAP, "extend_to_seeds_1_2": EXT})
    run_jobs(jobs, worker, os.path.join(raw, f"{a.mode}-L2.jsonl"), a.nproc)


if __name__ == "__main__":
    main()
