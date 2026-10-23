# -*- coding: utf-8 -*-
import json, collections, math
import numpy as np
R = [json.loads(l) for l in open("raw/scoutE.jsonl")]
out = {}
print("P arch method | div_rate | best-lr median test_best | gn_blowup median | cpu_s median")
for P in sorted({r["P"] for r in R}):
    for arch in ("L1", "L2"):
        for m in ("ms", "bspl", "cheb", "fourier", "rbf"):
            rr = [r for r in R if r["P"] == P and r["arch"] == arch and r["method"] == m]
            if not rr: continue
            div = np.mean([r["diverged"] for r in rr])
            best = {}
            for tg in ("add2d_harm_exp", "comp2d_harm"):
                cand = []
                for lr in (0.001, 0.01):
                    v = [r["test_best"] for r in rr if r["target"] == tg and r["lr"] == lr and not math.isnan(r["test_best"])]
                    if v: cand.append((float(np.median(v)), lr))
                if cand: best[tg] = min(cand)
            gb = float(np.median([r["gn_blowup"] for r in rr if r["gn_blowup"] is not None]))
            cpu = float(np.median([r["cpu_s"] for r in rr]))
            out[f"{P}|{arch}|{m}"] = {"div": float(div), "best": best, "gn_blowup": gb, "cpu": cpu, "n": len(rr)}
            print(P, arch, m, f"{div:.2f}", {k: f"{v[0]:.3g}@{v[1]}" for k, v in best.items()}, f"{gb:.2f}", f"{cpu:.1f}", len(rr))
json.dump(out, open("raw/scoutE_analysis.json", "w"), indent=1)
