"""E14 summary: M1 eta medians (T,H,cheb,B_ctrl over B), sign test, lower quartile; M2 cheb speedup."""
import json, sys, statistics as st
for p in sys.argv[1:]:
    d = json.load(open(p))
    print("==", p)
    for c in d["m1"]:
        raw = c["raw"]
        line = []
        for f in ("T", "H", "cheb", "B_ctrl"):
            e = [(r[f] - r["B"]) / r["B"] * 100 for r in raw]
            q = st.quantiles(e, n=4)
            pos = sum(x > 0 for x in e)
            line.append(f"{f}: med {st.median(e):+.1f}% q1 {q[0]:+.1f} pos {pos}/{len(e)}")
        print(" n=%d " % c["n"], " | ".join(line))
    hits = {}
    for r in d["m2"]:
        for e, h in r["hit"].items():
            if h:
                hits[(r["target"], r["n"], e, r["family"])] = h["seconds"]
    for (t, n, e, f), s in sorted(hits.items()):
        if f == "cheb":
            sp = [hits[(t, n, e, g)] / s for g in ("B", "T", "H") if (t, n, e, g) in hits]
            if sp:
                print(f"  M2 {t} n={n} eps={e}: spline/cheb time {min(sp):.2f}..{max(sp):.2f}")
