"""Smoke run of the T-ML-12 infrastructure: one target, three budgets P, all default methods.

Usage (from the worktree root):
  OMP_NUM_THREADS=1 PYTHONPATH=src python experiments/grant_kan/T-ML-12/scripts/smoke12.py \
      [target] [P1,P2,P3] [suffix]
Writes raw/smoke12<suffix>.json; prints a table and P_eps for eps in {1e-3, 1e-5}.
"""
import json
import os
import platform
import subprocess
import sys
import time

from minimal_kan.bench.grant_bench import sweep12 as S

target = sys.argv[1] if len(sys.argv) > 1 else "mixed_damped_peak"
Ps = [int(p) for p in (sys.argv[2] if len(sys.argv) > 2 else "12,24,48").split(",")]
t0 = time.perf_counter()
rows = S.p_sweep(target, Ps, seed=0, n_train=2000, n_val=1000, n_test=5000)
wall = time.perf_counter() - t0
here = os.path.dirname(os.path.abspath(__file__))
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                        cwd=here).stdout.strip()
out = {"target": target, "Ps": Ps, "wall_s": wall, "commit": commit,
       "platform": platform.platform(), "rows": rows,
       "p_eps": {m: {str(e): S.p_eps(rows, m, e) for e in (1e-3, 1e-5)}
                 for m in S.default_methods()}}
suffix = sys.argv[3] if len(sys.argv) > 3 else ""
path = os.path.join(here, "..", "raw", f"smoke12{suffix}.json")
with open(path, "w") as fh:
    json.dump(out, fh, indent=1, default=str)
print(f"target={target}  wall={wall:.1f}s  commit={commit}")
print(f"{'method':10s} {'P':>4s} {'K':>3s} {'test_rmse':>10s} {'test_max':>10s} {'solves':>6s}"
      f" {'t_sel':>6s}  spec")
for r in rows:
    if r["status"] != "ok":
        print(f"{r['method']:10s} {r['P_budget']:>4d}  {r['status']}")
        continue
    print(f"{r['method']:10s} {r['P']:>4d} {r['K']:>3d} {r['test_rmse']:10.2e} {r['test_max']:10.2e}"
          f" {r['n_solves']:>6d} {r['t_select']:6.2f}  {r['specs'][0]}")
print("P_eps:", json.dumps(out["p_eps"]))
