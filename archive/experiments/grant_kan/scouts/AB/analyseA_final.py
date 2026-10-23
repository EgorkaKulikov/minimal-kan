import json, glob, collections, numpy as np, os
H = os.path.dirname(os.path.abspath(__file__))
METH = ["ms", "ms_fine", "ms_B", "bspl3", "cheb", "fourier_ext", "fourier_per", "fourier_fine", "rbf"]
ff = json.load(open(os.path.join(H, "raw", "A_fourier_fine.json")))
def sel(records, m):
    by = collections.defaultdict(list)
    for r in records:
        if r["method"] == m and "e_far" in r: by[r["seed"]].append(r)
    picks = [min(L, key=lambda r: r["fwd"]) for L in by.values()]
    if not picks: return None
    return {k: float(np.median([p[k] for p in picks])) for k in ("e_in", "e_near", "e_far")} | {"P": [p["P"] for p in picks]}
table = {}
for sigma, suf in ((0.0, ""), (0.01, "_s0.01")):
    for name in ("A1", "A2", "A3", "A4", "A5", "A6"):
        fn = os.path.join(H, "raw", f"A_{name}{suf}.json")
        if not os.path.exists(fn): continue
        recs = json.load(open(fn))["records"] + [r for r in ff if r["target"] == name and r["sigma"] == sigma]
        row = {m: sel(recs, m) for m in METH}
        row = {m: v for m, v in row.items() if v}
        bases = {m: v["e_far"] for m, v in row.items() if m not in ("ms", "ms_fine", "ms_B")}
        bb = min(bases, key=bases.get)
        table[f"{name}|{sigma}"] = dict(row=row, best=bb, r_ms=bases[bb] / row["ms"]["e_far"],
                                        r_fine=bases[bb] / row["ms_fine"]["e_far"] if "ms_fine" in row else None)
        print(f"{name} s={sigma}: " + " ".join(f"{m}={v['e_far']:.1e}" for m, v in row.items()) +
              f" | best base {bb}; ratio ms {table[f'{name}|{sigma}']['r_ms']:.2f}, ms_fine " +
              (f"{table[f'{name}|{sigma}']['r_fine']:.2f}" if table[f'{name}|{sigma}']['r_fine'] else "-"))
json.dump(table, open(os.path.join(H, "raw", "A_final.json"), "w"), indent=1)
