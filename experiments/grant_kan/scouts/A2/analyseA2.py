import json, os, glob, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
BASES = ("fourier_fine", "cheb", "bspl3", "bspl2", "rbf", "ar", "snaive")
rows = []
for fn in sorted(glob.glob(os.path.join(HERE, "raw", "A2_S*.json"))):
    d = json.load(open(fn))
    R = d["records"]
    cells = sorted({(r["series"], r["sigma"], r["H"]) for r in R})
    for c in cells:
        med = {}
        for m in ("ms_free", "ms_ECT") + BASES:
            v = [r["err"] for r in R if (r["series"], r["sigma"], r["H"]) == c and r["method"] == m and r["err"] is not None]
            med[m] = float(np.median(v)) if v else None
        bb = min((m for m in BASES if med[m] is not None), key=lambda m: med[m])
        rows.append(dict(series=c[0], sigma=c[1], H=c[2], ms_free=med["ms_free"], ms_ECT=med["ms_ECT"],
                         best=bb, best_val=med[bb], ar=med["ar"], fourier=med["fourier_fine"],
                         ratio=med[bb] / med["ms_free"] if med["ms_free"] else None,
                         ratio_ECT=med[bb] / med["ms_ECT"] if med["ms_ECT"] else None))
json.dump(rows, open(os.path.join(HERE, "raw", "A2_summary.json"), "w"), indent=1)
for r in rows:
    print(f"{r['series']} s={r['sigma']:<5} H={r['H']:<4} ms_free={r['ms_free']:.2e} ms_ECT={r['ms_ECT']:.2e} "
          f"best={r['best']}:{r['best_val']:.2e} AR={r['ar']:.2e} F={r['fourier']:.2e} ratio={r['ratio']:.2f} rECT={r['ratio_ECT']:.2f}")
