#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E12: generator of raw/E12-scan-all-n.json (table tab:e12-scan).

Before this script the file existed only as the output of a validation
script; here it is produced by the experiment code itself.  The scan is the
same as block M-2 of run_e12_revision.py (49 uniform generators: T and H with
shape parameter 0.25, 0.50, ..., 6.00, plus B), extended to
n = 10, 20, 40, 80, 160, 320 on the target mix2.

For every n the file stores:
  hetero      -- relative L2 error of the per-coordinate (heterogeneous) choice;
  best_name   -- best uniform generator of the scan;
  best_value  -- its relative L2 error;
  gap_orders  -- log10(best_value / hetero);
  below_1e12  -- uniform generators with error below 1e-12 (expected: none).

Run:  python experiments/paper-ml/E12/scripts/run_e12_scan_all_n.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from typing import Dict, List, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
for p in (_HERE,):
    if p not in sys.path:
        sys.path.insert(0, p)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
import run_e12_hetero as E                                     # noqa: E402

RAW = os.path.abspath(os.path.join(_HERE, "..", "raw"))
NS = (10, 20, 40, 80, 160, 320)
GRID = [0.25 * k for k in range(1, 25)]                        # 0.25 .. 6.0


def scan(n: int, tgt) -> Dict[str, object]:
    rows: List[Tuple[str, float]] = []
    for g in GRID:
        rows.append((f"T_{g:g}", E.e0_additive([("T", g)] * tgt.d, n, tgt)["rel_l2"]))
    for k in GRID:
        rows.append((f"H_{k:g}", E.e0_additive([("H", k)] * tgt.d, n, tgt)["rel_l2"]))
    rows.append(("B", E.e0_additive([("B", None)] * tgt.d, n, tgt)["rel_l2"]))
    rows = [r for r in rows if math.isfinite(r[1])]
    rows.sort(key=lambda r: r[1])
    het = E.e0_additive(E.edge_specs("hetero", tgt), n, tgt)["rel_l2"]
    return {
        "hetero": het,
        "best_name": rows[0][0],
        "best_value": rows[0][1],
        "gap_orders": math.log10(rows[0][1] / het) if het > 0 else float("inf"),
        "below_1e12": [name for name, v in rows if v < 1e-12],
        "variants_scanned": len(rows),
    }


def main() -> None:
    tgt = E.TARGETS["mix2"]
    out: Dict[str, object] = {}
    for n in NS:
        out[str(n)] = scan(n, tgt)
        r = out[str(n)]
        print(f"n={n:>4}: hetero={r['hetero']:.3e}  best={r['best_name']} "
              f"{r['best_value']:.3e}  gap={r['gap_orders']:.2f}  "
              f"scanned={r['variants_scanned']}", flush=True)
    with open(os.path.join(RAW, "E12-scan-all-n.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    print("[saved] raw/E12-scan-all-n.json")


if __name__ == "__main__":
    main()
