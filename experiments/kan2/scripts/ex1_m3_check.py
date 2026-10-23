# -*- coding: utf-8 -*-
"""A-45 checks outside hypothesis cells: (M3) RBF-w c* on noisy validation (data seeds 1, 2) vs exact, ET(0.7,4);
(M1) sign test with ties -> untestable. Appends to raw/probe/EX12-smoke-A45.txt."""
import _paths as _P  # noqa: E402  repository paths (experiments/kan2/scripts/_paths.py)
import sys
from pathlib import Path
S = Path(__file__).resolve().parent
sys.path.insert(0, str(S))
import ec1_common as G, ex1_rbfw as X, ex1_cells as XC   # noqa: E401,E402
T = G.target("ET:0.7,4")
tf, tt = G.grids_for(T)
tv = X.val_grid(T)
L = ["## EX1 M3: RBF-w c* exact vs noisy validation (sigma=0.01, same data seed), ET(0.7,4); E on exact data"]
for N in (12, 16, 27, 48):
    r = [X.record(T, N, tf, tv, tt, seed=q) for q in (None, 1, 2)]
    L.append("N=%d: " % N + "; ".join("%s c*=%g E=%.2e" % ("exact" if q.get("seed") is None else "seed%d" % q["seed"], q["c"], q["E"]) for q in r))
s1, s2 = XC.sign_pair([16, 16, 16, 16, 12], [16, 16, 16, 16, 16]), XC.sign_pair([9, 12, 12, 16, 16], [16, 16, 27, 27, 27])
L.append("## EX1 M1: sign ties (1 untied) -> p=%s testable=%s; 5/5 -> p=%s" % (s1["p"], s1["testable"], s2["p"]))
with open(_P.RAW / "probe/EX12-smoke-A45.txt", "a", encoding="utf-8") as fh:
    fh.write("\n".join(L) + "\n")
print("\n".join(L))
