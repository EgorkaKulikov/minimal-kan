"""Medians over seeds, ratios best-baseline / ms, figure. Usage: python analyseDer.py OUT_PNG"""
import json, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dercore as D
HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(HERE, "raw", "der.jsonl"))]
M = ("f_rmse", "d_rmse", "d_rmse_bl", "d_inf")
med = defaultdict(dict)
for key in {(r["target"], r["n"], r["sigma"], r["method"]) for r in rows}:
    rs = [r for r in rows if (r["target"], r["n"], r["sigma"], r["method"]) == key and r["status"] == "ok"]
    if rs:
        med[key[:3]][key[3]] = {m: float(np.median([r[m] for r in rs])) for m in M} | {
            "P": float(np.median([r["P"] for r in rs])), "ns": len(rs)}
BASE = [m for m in D.METHODS if m != "phi_hat"]
summary = []
for cell in sorted(med):
    d = med[cell]
    if "phi_hat" not in d:
        continue
    row = {"target": cell[0], "n": cell[1], "sigma": cell[2], "P_ms": d["phi_hat"]["P"]}
    for m in M:
        bb = min(BASE, key=lambda b: d[b][m] if b in d else np.inf)
        row[m] = {"ms": d["phi_hat"][m], "best_base": bb, "best": d[bb][m],
                  "ratio": d[bb][m] / d["phi_hat"][m],
                  "vs_B": d["B"][m] / d["phi_hat"][m] if "B" in d else None,
                  "vs_cheb": d["cheb"][m] / d["phi_hat"][m] if "cheb" in d else None,
                  "vs_four": min(d.get("fourier_per", {}).get(m, np.inf),
                                 d.get("fourier", {}).get(m, np.inf)) / d["phi_hat"][m]}
    summary.append(row)
json.dump({"summary": summary, "medians": {"|".join(map(str, k)): v for k, v in med.items()}},
          open(os.path.join(HERE, "raw", "der_summary.json"), "w"), indent=1)
for r in summary:
    print(f'{r["target"]:7s} n={r["n"]:4d} s={r["sigma"]:.0e} | d_rmse ms={r["d_rmse"]["ms"]:.2e} '
          f'best={r["d_rmse"]["best_base"]}:{r["d_rmse"]["best"]:.2e} R={r["d_rmse"]["ratio"]:.2f} '
          f'vsB={r["d_rmse"]["vs_B"]:.2f} vsCh={r["d_rmse"]["vs_cheb"]:.2f} vsF={r["d_rmse"]["vs_four"]:.2f}'
          f' | bl R={r["d_rmse_bl"]["ratio"]:.2f} | f R={r["f_rmse"]["ratio"]:.2f}')
if len(sys.argv) > 1:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, n in zip(axes, D.NS):
        x = np.arange(len(D.TARGETS))
        for k, sg in enumerate(D.SIGMAS):
            for j, m in enumerate(("d_rmse", "d_rmse_bl")):
                v = [next((r[m]["ratio"] for r in summary if r["target"] == t and r["n"] == n
                           and r["sigma"] == sg), np.nan) for t in D.TARGETS]
                ax.scatter(x + 0.12 * (k - 1), v, marker="o" if j == 0 else "^",
                           color=f"C{k}", label=f"σ={sg:g}, {'f′ RMSE' if j == 0 else 'f′ RMSE |x|>0.9'}")
        ax.axhline(1.0, color="k", lw=0.8); ax.axhspan(0.8, 1.25, color="0.9")
        ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(D.TARGETS, rotation=30)
        ax.set_title(f"n = {n}: best baseline / ms (>1: ms better)")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(sys.argv[1], dpi=130)
