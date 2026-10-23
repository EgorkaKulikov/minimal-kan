"""Recheck of scouts L / L2: phi_hat arm only, with the stable T/H frames (commit c777ff5).
python run_stable.py L|L2  -> appends to ../L/raw/L_stable.jsonl or ../L2/raw/L2_stable.jsonl
Other methods are not rerun (unaffected by the T/H frame defect)."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
which = sys.argv[1]
sys.path.insert(0, os.path.join(HERE, "..", which))
from grant_bench.edges12_stable import use_stable_ms, stable_ms_enabled
use_stable_ms(True)
assert stable_ms_enabled()
core = __import__("lcore" if which == "L" else "l2core")
out_path = os.path.join(HERE, "..", which, "raw", f"{which}_stable.jsonl")
done = set()
if os.path.exists(out_path):
    for line in open(out_path):
        r = json.loads(line); done.add((r["target"], r["omega"], r["P_budget"]))
out = open(out_path, "a")
jobs = [(T, w) for T in ("T1", "T2", "T3", "T4", "T5") for w in core.OMEGAS] + [("A2", 0.0)]
for name, w in jobs:
    tgt = core.Target(name, w)
    for P in core.p_grid(tgt.dim):
        if (name, w, P) in done:
            continue
        t0 = time.perf_counter()
        sel = core.select("phi_hat", tgt, P)
        if sel is None:
            out.write(json.dumps({"target": name, "omega": w, "method": "phi_hat", "P_budget": P,
                                  "status": "no-config", "stable": True}) + "\n"); out.flush(); continue
        for r in core.final(tgt, P, sel):
            r.update({"target": name, "omega": w, "method": "phi_hat", "P_budget": P, "K": sel["K"],
                      "chosen": sel["desc"], "t": time.perf_counter() - t0, "stable": True})
            out.write(json.dumps(r) + "\n")
        out.flush()
    print(which, name, w, "done", flush=True)
print("DONE", which, flush=True)
