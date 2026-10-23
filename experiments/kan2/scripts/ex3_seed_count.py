# -*- coding: utf-8 -*-
"""A-47 N1: seeds with E_test<=1e-3 (main filter A-46) and <=1e-2 per EC3 cell (raw/EC3-*.json = EX3 rerun, bitwise assert).
-> raw/probe/EX3-seed-count.txt (outside hypothesis cells: counts only, no D^ext)."""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import json
from pathlib import Path
R = _P.RAW; L = ["# EX3 testability before the run (A-47 N1): seeds with E<=1e-3 / E<=1e-2 of n, from raw/EC3-*.json"]
for tg in ("sepE", "comp"):
    for ak in ("221", "241"):
        row = []
        for v in ("spec", "spec+0.05", "spec-0.05"):
            rs = [r for r in json.load(open(R / f"EC3-{tg}_{ak}_{v}.json"))["records"] if r.get("status") == "ok"]
            n3 = sum(r["E"] <= 1e-3 for r in rs); n2 = sum(r["E"] <= 1e-2 for r in rs)
            row.append(f"{v} {n3}/{n2}/{len(rs)}" + (" testable" if n3 >= 5 else " untestable"))
        L.append(f"{tg} [{ak[0]},{ak[1]},{ak[2]}]: " + "; ".join(row))
(R / "probe/EX3-seed-count.txt").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
