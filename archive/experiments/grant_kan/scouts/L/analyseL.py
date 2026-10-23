"""Scout L analysis: medians over seeds, ratios best-global/ms and best-all/ms, P_eps, figure."""
import json
import math
import sys
from collections import defaultdict

import numpy as np

rows = [json.loads(l) for l in open("raw/L.jsonl")]
GLOBAL = ("cheb", "fourier", "fourier_per")
ALL = ("B", "bspl3", "cheb", "fourier", "fourier_per", "rbf")
med = defaultdict(dict)   # (target, omega, noise) -> {(method, Pb): {metric: median}}
for r in rows:
    if r.get("status") != "ok":
        continue
    key = (r["target"], r["omega"], r["noise"])
    med[key].setdefault((r["method"], r["P_budget"]), []).append(r)
M = {}
for key, d in med.items():
    M[key] = {}
    for (m, P), rs in d.items():
        M[key][(m, P)] = {k: float(np.median([x[k] for x in rs])) for k in rs[0]
                          if isinstance(rs[0][k], float) and k not in ("t", "omega")}
        M[key][(m, P)]["chosen"] = rs[0]["chosen"]


def peps(tab, m, metric, eps, Ps):
    for P in Ps:
        v = tab.get((m, P))
        if v and v[metric] <= eps:
            return P
    return math.inf


out = {}
lines = []
for key in sorted(M):
    tgt, w, noise = key
    tab = M[key]
    Ps = sorted({P for (_, P) in tab})
    Pmax = Ps[-1]
    rec = {}
    for metric in ("rmse", "rmse_out0.1", "rmse_out0.05", "rmse_out0.2", "linf_out0.1"):
        ms = tab.get(("phi_hat", Pmax), {}).get(metric, math.nan)
        bg = min(tab.get((m, Pmax), {}).get(metric, math.inf) for m in GLOBAL)
        ba = min(tab.get((m, Pmax), {}).get(metric, math.inf) for m in ALL)
        bam = min(ALL, key=lambda m: tab.get((m, Pmax), {}).get(metric, math.inf))
        rec[metric] = {"ms": ms, "best_global": bg, "best_all": ba, "best_all_m": bam,
                       "ratio_global": bg / ms if ms > 0 else math.nan,
                       "ratio_all": ba / ms if ms > 0 else math.nan}
    # same at P = 64 (moderate)
    for metric in ("rmse_out0.1",):
        P0 = 64 if tgt != "A2" else 128
        ms = tab.get(("phi_hat", P0), {}).get(metric, math.nan)
        bg = min(tab.get((m, P0), {}).get(metric, math.inf) for m in GLOBAL)
        ba = min(tab.get((m, P0), {}).get(metric, math.inf) for m in ALL)
        rec["mid_" + metric] = {"P": P0, "ms": ms, "ratio_global": bg / ms, "ratio_all": ba / ms}
    pe = {}
    for eps in ((1e-3,) if noise else (1e-3, 1e-5)):
        pe[str(eps)] = {m: peps(tab, m, "rmse_out0.1", eps, Ps) for m in ("phi_hat",) + ALL}
    rec["P_eps_out0.1"] = pe
    rec["ms_chosen_Pmax"] = tab.get(("phi_hat", Pmax), {}).get("chosen")
    out[f"{tgt}|{w}|{'noisy' if noise else 'clean'}"] = rec
    o = rec["rmse_out0.1"]
    lines.append(f"{tgt} w={w:<6} {'noisy' if noise else 'clean'} Pmax={Pmax}: whole ms={rec['rmse']['ms']:.1e} "
                 f"rg={rec['rmse']['ratio_global']:.2f} ra={rec['rmse']['ratio_all']:.2f} | out0.1 ms={o['ms']:.1e} "
                 f"rg={o['ratio_global']:.2f} ra={o['ratio_all']:.2f}({o['best_all_m']}) | mid rg="
                 f"{rec['mid_rmse_out0.1']['ratio_global']:.2f} ra={rec['mid_rmse_out0.1']['ratio_all']:.2f} | "
                 f"Peps {pe}")
json.dump(out, open("raw/L_summary.json", "w"), indent=1, default=str)
print("\n".join(lines))

if len(sys.argv) > 1:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tg = ["T1", "T2", "T3", "T4", "T5"]
    ws = [3.827, 8.526, 15.4]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for j, metric in enumerate(("rmse", "rmse_out0.1")):
        ax = axs[j]
        for i, t in enumerate(tg):
            for k, w in enumerate(ws):
                rec = out.get(f"{t}|{w}|clean")
                if not rec:
                    continue
                x = i + (k - 1) * 0.22
                ax.scatter(x, rec[metric]["ratio_global"], c="C0", marker="o", s=18,
                           label="best Cheb/Fourier / ms" if (i, k) == (0, 0) else None)
                ax.scatter(x, rec[metric]["ratio_all"], c="C3", marker="x", s=18,
                           label="best of all baselines / ms" if (i, k) == (0, 0) else None)
        rec = out.get("A2|0.0|clean")
        if rec:
            ax.scatter(5, rec[metric]["ratio_global"], c="C0", marker="o", s=18)
            ax.scatter(5, rec[metric]["ratio_all"], c="C3", marker="x", s=18)
        ax.axhline(1, c="k", lw=0.6)
        ax.set_yscale("log")
        ax.set_xticks(range(6))
        ax.set_xticklabels(tg + ["2-D"])
        ax.set_title(("whole domain RMSE" if metric == "rmse" else "RMSE on |x-c|>0.1")
                     + ", P max, noise-free")
        ax.set_ylabel("error ratio (>1: ms better)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(sys.argv[1])
