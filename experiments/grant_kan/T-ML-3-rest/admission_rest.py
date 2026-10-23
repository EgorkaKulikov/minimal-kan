#!/usr/bin/env python3
"""Admission for the L2 pilot on the three targets outside the original pilot (rule-conflicts 2026-10-22, (ii)).
Same definitions as results/T-ML-3-validation-recompute.py (role-12 recompute):
  learned: RMSE_test <= 1e-3, clip_train <= 1 %, not diverged;
  L2 chosen start = argmin training RMSE over s, s+100, s+200;
  E_floor-excluded pairs: E_floor_221 > 3e-4 (raw/p6-floor.json of THIS dir);
  admission: >= 80 % learned over non-excluded pairs (both widths, and per width) AND no 'not training' cell;
  'not training' cell printed under two readings: 0/2 and proportional (< 0.6).
"""
import json, math, os, collections
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
def learned(r):
    return (r is not None and math.isfinite(r["rmse_test"]) and r["rmse_test"] <= 1e-3
            and r["clip_train"] <= 0.01 and not r["diverged"])
floor = json.load(open(os.path.join(RAW, "p6-floor.json")))
EXCL = {(r["target"], r["variant"]) for r in floor["rows"]
        if (not math.isfinite(r["E_floor_221"])) or r["E_floor_221"] > 3e-4}
recs = [json.loads(l) for l in open(os.path.join(RAW, "p6-pilot-L2-scaled.jsonl")) if l.strip()]
issues = []
for rec in recs:
    j, r = rec["job"], rec["result"]
    if r is None or rec.get("error"): issues.append((rec["id"], "error")); continue
    if j["starts"] != [j["seed"], j["seed"] + 100, j["seed"] + 200]: issues.append((rec["id"], "starts"))
    if j["args"].get("init") != "random-scaled": issues.append((rec["id"], "init"))
    if learned(r) != bool(r["learned"]): issues.append((rec["id"], "learned flag"))
    st = r["starts"]; trs = [s["rmse_train"] if math.isfinite(s["rmse_train"]) else float("inf") for s in st]
    i = min(range(len(trs)), key=lambda k: trs[k])
    if st[i]["seed"] != r["chosen_start"]: issues.append((rec["id"], "chosen start"))
cells = collections.defaultdict(list)
for rec in recs:
    j, r = rec["job"], rec["result"]
    cells[(j["target"], tuple(j["w"]) if isinstance(j["w"], list) else j["w"], j["variant"])].append(
        (j["seed"], learned(r), r["rmse_train"], r["rmse_test"]))
out = {"n_records": len(recs), "record_issues": issues,
       "diverged": sum(1 for rec in recs if rec["result"] and rec["result"]["diverged"]),
       "excluded_pairs": sorted(map(list, EXCL)), "targets": {}}
for tg in sorted({k[0] for k in cells}):
    tot = lrn = 0; nt0 = ntp = ncell = 0; per_w = {}
    for (t, w, v), lst in sorted(cells.items()):
        if t != tg or (t, v) in EXCL: continue
        k = sum(1 for x in lst if x[1]); n = len(lst)
        tot += n; lrn += k; ncell += 1
        nt0 += (k == 0); ntp += (k / n < 0.6)
        pw = per_w.setdefault(str(w), [0, 0]); pw[0] += k; pw[1] += n
    share = lrn / tot if tot else float("nan")
    out["targets"][tg] = {"learned": lrn, "total": tot, "share": share,
                          "per_width": {w: f"{a}/{b}" for w, (a, b) in per_w.items()},
                          "not_training_cells_0of2": f"{nt0}/{ncell}",
                          "not_training_cells_proportional": f"{ntp}/{ncell}",
                          "admitted": bool(share >= 0.8 and nt0 == 0),
                          "admitted_any_width": any(a / b >= 0.8 for a, b in per_w.values())}
json.dump(out, open(os.path.join(RAW, "admission-rest.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
