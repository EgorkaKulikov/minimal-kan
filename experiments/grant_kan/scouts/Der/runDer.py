"""Run all cells of scout Der (resumable); appends to raw/der.jsonl."""
import json, os, time
import dercore as D
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw", "der.jsonl")
done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line); done.add((r["target"], r["n"], r["sigma"], r["seed"]))
print("lattice", D.check_lattice(), flush=True)
for nm in D.TARGETS:
    for n in D.NS:
        for sg in D.SIGMAS:
            for sd in D.SEEDS:
                if (nm, n, sg, sd) in done:
                    continue
                t0 = time.time()
                rows = D.cell(nm, n, sg, sd)
                with open(OUT, "a") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                print(nm, n, sg, sd, round(time.time() - t0, 1), flush=True)
print("DONE", flush=True)
