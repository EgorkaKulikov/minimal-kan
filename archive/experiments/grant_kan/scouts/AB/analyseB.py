import json, glob, collections, numpy as np, os
H = os.path.dirname(os.path.abspath(__file__))
METH = ["ms", "ms_B", "bspl3", "cheb", "fourier_ext", "fourier_per", "rbf"]
summary = {}
for fn in sorted(glob.glob(os.path.join(H, "raw", "B_*.json"))):
    d = json.load(open(fn)); name = d["target"]
    by = collections.defaultdict(list)
    for r in d["records"]:
        if "test" in r: by[(r["method"], r["N"], r["sigma"])].append(r["test"])
    summary[name] = {}
    for sg in (0.0, 0.01, 0.05):
        print(f"== {name} sigma={sg}")
        print("N    " + " ".join(f"{m:>11}" for m in METH) + "  ratio(best base/ms)")
        for N in (50, 100, 200, 400, 800):
            med = {m: float(np.median(by[(m, N, sg)])) for m in METH if by.get((m, N, sg))}
            bases = {m: v for m, v in med.items() if m not in ("ms", "ms_B")}
            bb = min(bases, key=bases.get)
            ratio = bases[bb] / med["ms"]
            summary[name][f"{sg}_{N}"] = dict(med=med, best_base=bb, ratio=ratio)
            print(f"{N:<4} " + " ".join(f"{med.get(m, float('nan')):11.2e}" for m in METH) + f"  {ratio:5.2f} ({bb})")
json.dump(summary, open(os.path.join(H, "raw", "B_summary.json"), "w"), indent=1)
