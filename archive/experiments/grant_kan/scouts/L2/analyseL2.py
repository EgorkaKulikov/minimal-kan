"""Scout L2 analysis (scoutL2-rule.md): robust-criterion run vs scout L (whole-domain criterion).

Usage: python analyseL2.py [figure.png]
Reads raw/L2.jsonl (robust) and ../L/raw/L.jsonl (scout L, whole-domain criterion).
"""
import json
import math
import re
import sys
from collections import defaultdict

import numpy as np

GLOBAL = ("cheb", "fourier", "fourier_per")
ALL = ("B", "bspl3", "cheb", "fourier", "fourier_per", "rbf")
METRICS = ("rmse", "rmse_out0.05", "rmse_out0.1", "rmse_out0.2", "linf_out0.1")


def load(path):
    med = defaultdict(lambda: defaultdict(list))
    chosen = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        key = (r["target"], float(r["omega"]), r["noise"])
        med[key][(r["method"], r["P_budget"])].append(r)
        chosen[(r["target"], float(r["omega"]), r["method"], r["P_budget"])] = r["chosen"]
    tab = {}
    for key, d in med.items():
        tab[key] = {mp: {k: float(np.median([x[k] for x in rs])) for k in METRICS} for mp, rs in d.items()}
    return tab, chosen


def tparam(s):
    m = re.search(r"family=T,gamma=([0-9.eE+-]+)", s)
    return float(m.group(1)) if m else None


def is_true(target, omega, desc):
    """True family per scoutL2-rule.md (T with |gamma/omega - 1| <= 0.15; A2: T for x1, B for x2)."""
    if target == "A2":
        g = tparam(desc[0])
        return g is not None and abs(g / 8.526 - 1) <= 0.15 and "family=B" in desc[1]
    if target in ("T1", "T2", "T3", "T5"):
        g = tparam(desc[0])
        return g is not None and abs(g / omega - 1) <= 0.15
    return None


def family(desc):
    m = re.search(r"family=([A-Z]+)", desc)
    return m.group(1) if m else desc.split("[")[0]


def peps(t, m, metric, eps, Ps):
    for P in Ps:
        v = t.get((m, P))
        if v and v[metric] <= eps:
            return P
    return math.inf


def main():
    rob, ch_rob = load("raw/L2.jsonl")
    who, ch_who = load("../L/raw/L.jsonl")
    out, lines = {}, []
    sel = defaultdict(lambda: {"robust": [0, 0], "whole": [0, 0], "fam_robust": defaultdict(int),
                               "fam_whole": defaultdict(int)})
    for (tg, w, m, P), d in ch_rob.items():
        if m != "phi_hat":
            continue
        k = f"{tg}|{w}"
        sel[k]["fam_robust"]["/".join(family(x) for x in d)] += 1
        t = is_true(tg, w, d)
        if t is not None:
            sel[k]["robust"][0] += int(t)
            sel[k]["robust"][1] += 1
        dw = ch_who.get((tg, w, m, P))
        if dw is not None:
            sel[k]["fam_whole"]["/".join(family(x) for x in dw)] += 1
            tw = is_true(tg, w, dw)
            if tw is not None:
                sel[k]["whole"][0] += int(tw)
                sel[k]["whole"][1] += 1
    for key in sorted(rob):
        tg, w, noise = key
        t = rob[key]
        Ps = sorted({P for (_, P) in t})
        Pmax = Ps[-1]

        def g(m, met, P=Pmax):
            return t.get((m, P), {}).get(met, math.inf)

        rec = {"Pmax": Pmax}
        for met in METRICS:
            ms = g("phi_hat", met)
            bg = min(g(m, met) for m in GLOBAL)
            rec[met] = {"ms": ms, "B2": g("B", met), "B3": g("bspl3", met), "best_global": bg,
                        "best_global_m": min(GLOBAL, key=lambda m: g(m, met)),
                        "r_B2": g("B", met) / ms, "r_B3": g("bspl3", met) / ms,
                        "r_global": bg / ms, "r_all": min(g(m, met) for m in ALL) / ms}
        wt = who.get(key, {})
        rec["whole_crit_ms_out0.1"] = wt.get(("phi_hat", Pmax), {}).get("rmse_out0.1", math.nan)
        rec["whole_crit_B3_out0.1"] = wt.get(("bspl3", Pmax), {}).get("rmse_out0.1", math.nan)
        pe = {}
        for eps in ((1e-3,) if noise else (1e-3, 1e-5)):
            pe[str(eps)] = {m: peps(t, m, "rmse_out0.1", eps, Ps) for m in ("phi_hat",) + ALL}
        rec["P_eps_out0.1"] = pe
        rec["ms_chosen_Pmax"] = ch_rob.get((tg, w, "phi_hat", Pmax))
        o = rec["rmse_out0.1"]
        rec["success_cell"] = bool((not noise) and o["r_B3"] >= 10 and o["r_global"] >= 10)
        out[f"{tg}|{w}|{'noisy' if noise else 'clean'}"] = rec
        lines.append(
            f"{tg} w={w:<6} {'noisy' if noise else 'clean'} P={Pmax}: out0.1 ms={o['ms']:.1e} "
            f"(L ms {rec['whole_crit_ms_out0.1']:.1e}, L B3 {rec['whole_crit_B3_out0.1']:.1e}) "
            f"B2/ms={o['r_B2']:.2g} B3/ms={o['r_B3']:.2g} glob/ms={o['r_global']:.2g}({o['best_global_m']}) "
            f"| whole glob/ms={rec['rmse']['r_global']:.2g} | {rec['ms_chosen_Pmax']} | Peps {pe} "
            f"| success={rec['success_cell']}")
    tv = {}
    for tg in ("T1", "T2", "T3"):
        cells = [out.get(f"{tg}|{w}|clean") for w in (3.827, 8.526, 15.4)]
        if all(cells):
            tv[tg] = sum(c["success_cell"] for c in cells) >= 2
    if "A2|0.0|clean" in out:
        tv["A2"] = out["A2|0.0|clean"]["success_cell"]
    verdict = sum(tv.values()) >= 3 if len(tv) == 4 else None
    selfreq = {k: {"robust_true": f"{v['robust'][0]}/{v['robust'][1]}",
                   "whole_true": f"{v['whole'][0]}/{v['whole'][1]}",
                   "fam_robust": dict(v["fam_robust"]), "fam_whole": dict(v["fam_whole"])}
               for k, v in sel.items()}
    json.dump({"cells": out, "targets": tv, "success": verdict, "selection": selfreq},
              open("raw/L2_summary.json", "w"), indent=1, default=str)
    print("\n".join(lines))
    print("targets:", tv, "verdict:", verdict)
    for k, v in sorted(selfreq.items()):
        print(k, v)
    if len(sys.argv) > 1:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        tg = ["T1", "T2", "T3", "T4", "T5"]
        ws = [3.827, 8.526, 15.4]
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
        for j, (lab, key) in enumerate((("cubic B / ms", "r_B3"), ("best Chebyshev/Fourier / ms", "r_global"))):
            ax = axs[j]
            for i, t in enumerate(tg):
                for k, w in enumerate(ws):
                    x = i + (k - 1) * 0.22
                    r2 = out.get(f"{t}|{w}|clean")
                    if not r2:
                        continue
                    ax.scatter(x, r2["rmse_out0.1"][key], c="C3", marker="o", s=22,
                               label="robust criterion (L2)" if (i, k) == (0, 0) else None)
                    rl = who.get((t, w, False), {})
                    P = r2["Pmax"]
                    msw = rl.get(("phi_hat", P), {}).get("rmse_out0.1", math.nan)
                    if key == "r_B3":
                        base = rl.get(("bspl3", P), {}).get("rmse_out0.1", math.nan)
                    else:
                        base = min(rl.get((m, P), {}).get("rmse_out0.1", math.inf) for m in GLOBAL)
                    ax.scatter(x, base / msw, c="C0", marker="x", s=22,
                               label="whole-domain criterion (L)" if (i, k) == (0, 0) else None)
            r2 = out.get("A2|0.0|clean")
            if r2:
                ax.scatter(5, r2["rmse_out0.1"][key], c="C3", marker="o", s=22)
            ax.axhline(1, c="k", lw=0.6)
            ax.axhline(10, c="k", lw=0.6, ls=":")
            ax.set_yscale("log")
            ax.set_xticks(range(6))
            ax.set_xticklabels(tg + ["2-D"])
            ax.set_title(f"{lab}: RMSE on |x-c|>0.1, P max, noise-free", fontsize=9)
            ax.set_ylabel("error ratio (>1: ms better)")
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(sys.argv[1], dpi=130)


if __name__ == "__main__":
    main()
