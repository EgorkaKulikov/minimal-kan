#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E4-tolerance, lower edge: generator of raw/e4-tolerance-lower.json.

The main scan (run_e4_tolerance.py) censors the lower edge of the tolerance
interval at multiplier 0.4.  This script continues the scan downwards for the
family T on harm1d at n = 20 and records, for each multiplier, the LSQ error
E0 of the detuned T basis and of the baseline B (same n, same code).
"better" = E0(T, detuned) < E0(B).

Before this script the file existed without a generating script.

Run:  python experiments/paper-ml/E4/scripts/run_e4_tolerance_lower.py
"""
from __future__ import annotations

import json
import os

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
from common_e347 import GAMMA_BASIS, edge_target, normalize_target
from minimal_kan.core.gate import run_gate
from minimal_kan.core.lsq_fit import lsq_fit_edge
from minimal_kan.core.minimal_spline_basis import BasisConfig
from minimal_kan.core.targets import get_target

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")
N = 20
MULTS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]


def e0(cfg: BasisConfig, f_edge) -> float:
    rep = run_gate(cfg)
    if not rep.ok:
        return float("nan")
    return lsq_fit_edge(cfg, f_edge).rmse


def main() -> None:
    t = normalize_target(get_target("harm1d"), 1.0)
    f_edge = edge_target(t)
    base = e0(BasisConfig("B", n=N), f_edge)
    rows = []
    for m in MULTS:
        v = e0(BasisConfig("T", n=N, gamma=GAMMA_BASIS * m), f_edge)
        better = (v == v) and v < base
        rows.append(dict(mult=m, n=N, e0=v, base=base, better=better))
        print(f"mult={m:5.2f}  E0(T)={v:.4e}  E0(B)={base:.4e}  better={better}")
    with open(os.path.join(RAW, "e4-tolerance-lower.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh)
    print("[saved] raw/e4-tolerance-lower.json")


if __name__ == "__main__":
    main()
