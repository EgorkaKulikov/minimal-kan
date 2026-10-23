"""E13 speedup: cheapest gradient run with rmse <= (1+thr)*direct rmse, time / direct time.
Prints per (target,label,n) for thr = 1%, 5%, 10% for a given E13-direct.json."""
import json, sys
d = json.load(open(sys.argv[1]))
D = {(r["target"], r["label"], r["n"], r["family"]): r for r in d["direct"]}
rat = {}
for thr in (0.01, 0.05, 0.10):
    for k, r in D.items():
        g = [x for x in d["grad"] if (x["target"], x["label"], x["n"], x["family"]) == k
             and x["rmse"] <= (1 + thr) * r["rmse"]]
        if g:
            rat.setdefault(k, {})[thr] = min(x["sec"] for x in g) / r["sec_median"]
vals5 = []
for k in sorted(rat):
    print(k, {t: round(v) for t, v in rat[k].items()})
    if 0.05 in rat[k]:
        vals5.append(rat[k][0.05])
print("5%% range %.0f..%.0f over %d configs" % (min(vals5), max(vals5), len(vals5)))
