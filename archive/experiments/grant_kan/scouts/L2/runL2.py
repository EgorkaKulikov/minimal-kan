"""Scout L2 driver: python runL.py <target> <omega|0> -> appends rows to raw/L2.jsonl."""
import json
import os
import sys
import time

import numpy as np

import l2core as L

name, w = sys.argv[1], float(sys.argv[2])
tgt = L.Target(name, w)
os.makedirs("raw", exist_ok=True)
out = open("raw/L2.jsonl", "a")
for P in L.p_grid(tgt.dim):
    for m in L.METHODS:
        t0 = time.perf_counter()
        sel = L.select(m, tgt, P)
        if sel is None:
            out.write(json.dumps({"target": name, "omega": w, "method": m, "P_budget": P,
                                  "status": "no-config"}) + "\n")
            out.flush()
            continue
        rows = L.final(tgt, P, sel)
        for r in rows:
            r.update({"target": name, "omega": w, "method": m, "P_budget": P, "K": sel["K"],
                      "chosen": sel["desc"], "t": time.perf_counter() - t0})
            out.write(json.dumps(r) + "\n")
        out.flush()
    print(name, w, P, "done", flush=True)
print("DONE", name, w, flush=True)
