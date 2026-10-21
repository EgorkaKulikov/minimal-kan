#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T-ML-6 part S, recheck of the gate on 25 interior points per interval (protocol r6, M8).

The pilot check (raw/pilot2-S.json) compared the eq:ds-omega formula and autograd with
the mpmath reference on 3 points per interval; T-ML-4-6-p6.md (M8) requires the 25
points per interval of the protocol.  This script reruns part_S of run_tml6_deriv.py
with the reference taken at ALL 25 points of every interval (n in {5, 20}), tolerances
of r5 unchanged: formula vs mpmath <= 1e-10 and autograd vs mpmath <= 1e-10 relative to
max|d_s omega|, central differences min_eta <= 1e-8.

Raw: raw/gate-S25.json
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import run_tml6_deriv as D6  # noqa: E402

D6._ref_points = lambda n: list(range(25 * n))  # all 25 interior points of every interval


def main():
    import torch
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    rows = D6.part_S()
    secs = time.perf_counter() - t0
    out = {"protocol": "T-ML-6 r6 (M8): gate S on 25 points per interval",
           "provenance": D6.H.provenance(), "tolerance_mp": D6.TOL_MP, "fd_tol": 1e-8,
           "points_per_interval": 25, "rows": rows, "seconds": secs,
           "S_pass": all(r["pass"] for r in rows),
           "max_formula_vs_mp": max(r["formula_vs_mp"] for r in rows),
           "max_autograd_vs_mp": max(r["autograd_vs_mp"] for r in rows),
           "max_min_fd_rel": max(r["min_fd_rel"] for r in rows)}
    D6.H.write_json(os.path.join(_HERE, "raw", "gate-S25.json"), out)
    print(f"S_pass={out['S_pass']} rows={len(rows)} pass={sum(r['pass'] for r in rows)} "
          f"max f_mp={out['max_formula_vs_mp']:.2e} max a_mp={out['max_autograd_vs_mp']:.2e} "
          f"max fd={out['max_min_fd_rel']:.2e} secs={secs:.0f}", flush=True)


if __name__ == "__main__":
    main()
