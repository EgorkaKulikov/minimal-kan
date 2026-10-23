"""Scout run (not a protocol run): all registered targets, dense P grid, one data seed.
Purpose: locate where the edges differ before the protocol P-grid is frozen. Not used for claims.
Usage: OMP_NUM_THREADS=1 PYTHONPATH=src python experiments/grant_kan/T-ML-12/scripts/scout12.py <target>
"""
import json, os, sys, time
from minimal_kan.bench.grant_bench import sweep12 as S, targets12 as T
target = sys.argv[1]
is2d = T.get(target).dim == 2 if hasattr(T.get(target), "dim") else ("2d" in target)
Ps = [9, 13, 17, 25, 33, 49, 65, 97] if not is2d else [13, 17, 25, 33, 49, 65, 97, 129]
t0 = time.perf_counter()
rows = S.p_sweep(target, Ps, seed=0, n_train=2000, n_val=1000, n_test=5000)
here = os.path.dirname(os.path.abspath(__file__))
out = {"target": target, "Ps": Ps, "wall_s": time.perf_counter() - t0, "rows": rows,
       "p_eps": {m: {str(e): S.p_eps(rows, m, e) for e in (1e-3, 1e-5)} for m in S.default_methods()}}
json.dump(out, open(os.path.join(here, "..", "raw", "scout", f"{target}.json"), "w"), indent=1, default=str)
print(target, "done", round(out["wall_s"], 1), "s")
