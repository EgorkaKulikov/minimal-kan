"""Recompute the text numbers (skeleton 4c: A3, A5, B3-B8) from rerun2 raw."""
import json, os, statistics as st
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "raw")
J = lambda f: json.load(open(os.path.join(R, f)))
out = {}
try:
    d = J("E8-shape.json")
    dev = [r["rel_dev"] * 100 for r in d["q1_two_stage"]]
    g = [r["gain_vs_baseline"] for r in d["practicality"] if r["gain_vs_baseline"]]
    q2 = d["q2_joint"]
    ok = [r for r in q2 if abs(r["physical"] - r["true"]) / r["true"] < 0.05]
    out["B3"] = "dev median %.2f%% max %.2f%%; gain %.2f..%.1f median %.1f" % (
        st.median(dev), max(dev), min(g), max(g), st.median(g))
    out["B4"] = "%d/%d (T %d/%d, H %d/%d), median dev %.2f%%" % (
        len(ok), len(q2), sum(r["family"] == "T" for r in ok), sum(r["family"] == "T" for r in q2),
        sum(r["family"] == "H" for r in ok), sum(r["family"] == "H" for r in q2),
        st.median([abs(r["physical"] - r["true"]) / r["true"] * 100 for r in q2]))
except Exception as e:
    out["B3/B4"] = repr(e)
try:
    d = J("E16-structure.json")["data"]
    sp = [d[t]["spread"]["ceiling"] for t in d if not t.startswith("_") and "spread" in d[t]
          and d[t]["structure"] in ("separable", "compositional")]
    out["A3"] = "ceiling max/min %.4f..%.4f (sep/comp, n=10)" % (min(sp), max(sp))
except Exception as e:
    out["A3"] = repr(e)
try:
    d = J("E16-l2-seeds.json")["data"]
    lab = ["B", "T(g=4)*", "H(k=3)*", "cubic"]
    rr = []
    for t, v in d.items():
        meds = [v[l]["median"] for l in lab]
        within = max(v[l]["spread_within"] for l in lab)
        rr.append((t, round(within / (max(meds) / min(meds)), 2),
                   round(v["_summary"]["max_spread_within"] / v["_summary"]["spread_between_medians"], 2)))
    out["B5"] = "within/between (4 table variants, all 6): %s; range4 %.1f..%.1f" % (
        rr, min(r[1] for r in rr), max(r[1] for r in rr))
except Exception as e:
    out["B5"] = repr(e)
try:
    d = J("E5b-depth.json")
    G = [d["add2d_harm|nobase"]["B"][i] / d["add2d_harm|nobase"]["T(g=4)*"][i] for i in range(4)]
    c = [d["comp2d_harm|nobase"][b][1] / d["comp2d_harm|base"][b][1] for b in ("B", "T(g=4)*", "H(k=3)*")]
    s = [d["sep2d_harm|base"][b][1] / d["sep2d_harm|nobase"][b][1] for b in ("B", "T(g=4)*", "H(k=3)*")]
    out["B6"] = "G(add2d,T, L=1..4) %s; comp nobase/base L=2 %.1f..%.1f; sep base/nobase L=2 %.2f..%.2f" % (
        ["%.3g" % x for x in G], min(c), max(c), min(s), max(s))
except Exception as e:
    out["B6"] = repr(e)
try:
    rows = J("E15-stability.json")["families"]["rows"]
    gc = [r["gram_cond"] for r in rows if r["family"] in ("B", "T", "H") and r["n"] in (10, 80)]
    c3 = {r["n"]: r["gram_cond"] for r in rows if r["family"] == "Bspl3"}
    c2 = {r["n"]: r["gram_cond"] for r in rows if r["family"] == "Bspl2"}
    out["B8"] = "cond Gamma B/T/H n=10,80: %.2f..%.2f; cubic/quadr gram n=10: %.1f, all n: %s" % (
        min(gc), max(gc), c3[10] / c2[10], {n: round(c3[n] / c2[n], 1) for n in c3})
except Exception as e:
    out["B8"] = repr(e)
for k, v in out.items():
    print(k, ":", v)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "text-numbers.json"), "w"), indent=1)
