"""Analysis of the T-ML-10 pilot: ranking criterion, divergences, budget estimate.

Ranking criterion (T-ML-10-p3): for each method and cell, the configuration chosen by
the median over selection seeds of RMSE_val at 2000 epochs must be, at 10000 epochs,
at most 10 % worse than the best configuration at 10000 (median RMSE_val).
Writes ../raw/pilot_summary.json and prints a Markdown summary.
"""
from __future__ import annotations

import json
import math
import os
import statistics as st
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")

recs = [json.loads(l) for l in open(os.path.join(RAW, "pilot.jsonl")) if l.strip()]
tim = json.load(open(os.path.join(RAW, "pilot_timings.json")))

by = defaultdict(list)
for r in recs:
    by[(r["target"], r["method"], r["cfg_id"])].append(r)

status = defaultdict(int)
for r in recs:
    status[r["status"]] += 1
ok = [r for r in recs if r["status"] == "ok"]
div = [r for r in ok if r["diverged"]]
nonfin = [r for r in ok if r.get("nonfinite_at")]


def med(rs, ep):
    v = [r.get(f"rmse_val_{ep}", float("nan")) for r in rs]
    v = [x if (x is not None and math.isfinite(x)) else float("inf") for x in v]
    return st.median(v) if v else float("inf")


rank = []
for target in sorted({r["target"] for r in recs}):
    for m in sorted({r["method"] for r in recs}):
        cfgs = {c: rs for (t, mm, c), rs in by.items() if t == target and mm == m
                and all(x["status"] == "ok" for x in rs)}
        if not cfgs:
            continue
        m2 = {c: med(rs, 2000) for c, rs in cfgs.items()}
        m10 = {c: med(rs, 10000) for c, rs in cfgs.items()}
        c2 = min(m2, key=m2.get)
        c10 = min(m10, key=m10.get)
        ratio = m10[c2] / m10[c10] if m10[c10] > 0 else float("inf")
        rank.append({"target": target, "method": m, "K_eff": len(cfgs), "cfg_2000": c2,
                     "cfg_10000": c10, "val10_of_c2000": m10[c2], "val10_best": m10[c10],
                     "ratio": ratio, "pass": ratio <= 1.10})

ep_t = defaultdict(list)
for r in ok:
    ep_t[r["method"]].append(r["s_per_epoch"])

summary = {"n_jobs": len(recs), "status": dict(status), "n_diverged": len(div),
           "n_nonfinite": len(nonfin), "share_diverged": len(div) / max(len(ok), 1),
           "ranking": rank, "all_pass": all(x["pass"] for x in rank),
           "timings_seq": tim,
           "pool_s_per_epoch_median": {m: st.median(v) for m, v in ep_t.items()}}
json.dump(summary, open(os.path.join(RAW, "pilot_summary.json"), "w"), indent=1)

print(f"jobs {len(recs)}; status {dict(status)}; diverged {len(div)} "
      f"({100 * summary['share_diverged']:.2f} %); non-finite {len(nonfin)}")
print("| cell | method | K | cfg@2000 | cfg@10000 | val10(c2000) | val10(best) | ratio | pass |")
print("|---|---|---|---|---|---|---|---|---|")
for x in rank:
    print(f"| {x['target']} | {x['method']} | {x['K_eff']} | {x['cfg_2000']} | {x['cfg_10000']} | "
          f"{x['val10_of_c2000']:.3e} | {x['val10_best']:.3e} | {x['ratio']:.3f} | {x['pass']} |")
print("pool s/epoch (median):", {m: round(v * 1e3, 3) for m, v in
                                 summary["pool_s_per_epoch_median"].items()}, "ms")
