import json, glob, collections, numpy as np, os
H = os.path.dirname(os.path.abspath(__file__))
METH = ["ms", "ms_fine", "ms_B", "bspl3", "cheb", "fourier_ext", "fourier_per", "rbf"]
res = {}
for fn in sorted(glob.glob(os.path.join(H, "raw", "A_*.json"))):
    d = json.load(open(fn)); name = d["target"]
    by = collections.defaultdict(list)
    for r in d["records"]:
        if "e_far" in r: by[(r["method"], r["seed"])].append(r)
    row = {}
    for m in METH:
        sel = []
        for s in (1, 2, 3):
            L = by.get((m, s), [])
            if not L: continue
            b = min(L, key=lambda r: r["fwd"])          # P chosen by forward validation (train domain only)
            sel.append((b["e_far"], b["e_near"], b["e_in"], b["P"]))
        if sel:
            a = np.array([x[:3] for x in sel])
            row[m] = dict(far=float(np.median(a[:, 0])), near=float(np.median(a[:, 1])), inn=float(np.median(a[:, 2])),
                          P=[x[3] for x in sel])
    res[name] = row
json.dump(res, open(os.path.join(H, "raw", "A_selected.json"), "w"), indent=1)
for name, row in res.items():
    bases = {m: v["far"] for m, v in row.items() if m not in ("ms", "ms_fine", "ms_B")}
    bb = min(bases, key=bases.get)
    print(f"{name}: " + "  ".join(f"{m}={v['far']:.2e}(P{v['P'][0]})" for m, v in row.items()) + f" | best base {bb} -> ratio ms {bases[bb]/row['ms']['far']:.2f}, ms_fine {bases[bb]/row['ms_fine']['far'] if 'ms_fine' in row else float('nan'):.2f}")
