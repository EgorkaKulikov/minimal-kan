"""T-ML-13 pilot gates (protocol p3, P-4): divergences, lambda edge fraction, fraction B = 200,
chosen lr, time per cell -> budget. Does NOT compute hypothesis outcomes (no comparison of methods)."""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
tag = sys.argv[1] if len(sys.argv) > 1 else "pilot"
out = {"cells": {}}
n_main = n_div = 0
lam_edge = lam_tot = b200 = b_tot = 0
for st_path in sorted(glob.glob(os.path.join(RAW, f"{tag}_*_state.json"))):
    cell = os.path.basename(st_path)[len(tag) + 1:-len("_state.json")]
    st = json.load(open(st_path))
    rows = [json.loads(l) for l in open(os.path.join(RAW, f"{tag}_{cell}.jsonl"))]
    main = [r for r in rows if r["stage"] == "main"]
    sel = [r for r in rows if r["stage"] != "main"]
    d = sum(bool(r["diverged"]) for r in main)
    ds = sum(bool(r.get("diverged")) for r in sel if "diverged" in r)
    n_main += len(main); n_div += d
    for m, v in st.get("lambda", {}).items():
        lam_tot += 1; lam_edge += bool(v["edge"])
    for m, v in st.get("buffer", {}).items():
        b_tot += 1; b200 += int(v["B"]) == 200
    out["cells"][cell] = {"main_runs": len(main), "main_diverged": d, "selection_diverged": ds,
                          "t_A_s": st.get("t_A"), "t_sel_BL_s": st.get("t_sel_BL"),
                          "t_main_s": st.get("t_main"), "n_main_seeds": st.get("n_main_seeds"),
                          "K_eff": {m: v.get("K_eff") for m, v in st["spaces"].items()}}
lrf = os.path.join(RAW, f"{tag}_lr.json")
out["lr"] = json.load(open(lrf))["lr"] if os.path.exists(lrf) else None
out["divergence_fraction_main"] = n_div / n_main if n_main else None
out["lambda_edge_fraction"] = lam_edge / lam_tot if lam_tot else None
out["B200_fraction"] = b200 / b_tot if b_tot else None
# budget: full run = selection (seeds 1-3, done once) + main with 10 seeds instead of n_main_seeds
tot = 0.0
for c, v in out["cells"].items():
    if None in (v["t_A_s"], v["t_sel_BL_s"], v["t_main_s"]):
        continue
    full = v["t_A_s"] + v["t_sel_BL_s"] + v["t_main_s"] * 10.0 / max(1, v["n_main_seeds"])
    v["full_cell_estimate_cpu_h"] = full / 3600.0
    tot += full
out["gates"] = {"divergence_le_10pct": (out["divergence_fraction_main"] or 0) <= 0.10,
                "lambda_edge_le_25pct": (out["lambda_edge_fraction"] or 0) <= 0.25,
                "B200_le_75pct": (out["B200_fraction"] or 0) <= 0.75}
json.dump(out, open(os.path.join(RAW, f"{tag}_gates.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
