"""T-ML-8 (protocol r3 + README-p5..p7): analysis of the full run, strictly by the protocol.

Reads only finished raw data (no new runs):
  raw/full.jsonl      490 training jobs (K1, K2, K3, RQ2, RQ3, RQ4); report point = min-train checkpoint
  raw/full-lsq.json   deterministic least-squares part (K1, K2, K3, window G, references T/H)
Writes:
  raw/analysis.json                                   all numbers of the report (field paths in the report)
  <paper-ml>/manuscript/figures/fig_tml8.pdf          (a) detuning law, (b) error vs n
  <paper-ml>/manuscript/tables/tab_tml8.tex           summary table (LaTeX)

Criteria (declared before the run, T-ML-8.md):
  K1  f in V_phi: LSQ and training <= 1e-12 (verification, rule 20)
  K2  slope of log E in log|delta| in [0.9, 1.1]; order in h within [min-0.2, max+0.2] of T, H in the same run
  K3  n_eps(phi*) <= n_eps(B), eps in {1e-4, 1e-6} -- descriptive; window G(delta) -- measured
  RQ2 deviation <= one grid step and G > 1 in >= 80 % of (target x seed)
  RQ3 L = 1: spread of variants <= 1.001 at n = 10
  RQ4 own (T, ET) vs best common; cell = n, value = median over seeds; outcome rule README (4 cells: descriptive)
  RQ5 timing / cond -- outside the parallel batch; not in these raw files
Aggregation per RQ: "transfers" (all criteria) / "partially" (>= 1) / "does not transfer".
"""
import json
import math
import os
import statistics as st
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import gk_harness as H  # noqa: E402  (outcome, write_json)

FIG_WIDTH_IN = 12 / 2.54


def fig_style():
    """Times-like STIX fonts, 8 pt, embedded TrueType (vector PDF); same as the M figures."""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                                "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                                "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                                "pdf.fonttype": 42, "axes.linewidth": 0.6, "lines.linewidth": 0.9})

# Output root for manuscript tables/figures: env PAPER_ML, default <repo>/paper (no absolute paths).
PAPER_ML = os.environ.get("PAPER_ML", os.path.join(HERE, "..", "..", "..", "paper"))
RAW = os.path.join(HERE, "raw")
EPS = (1e-4, 1e-6)
N_K3 = (5, 10, 20, 40, 80)


def load():
    rows = [json.loads(l) for l in open(os.path.join(RAW, "full.jsonl"))]
    lsq = json.load(open(os.path.join(RAW, "full-lsq.json")))["lsq"]
    return rows, lsq


def slope(xs, ys):
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def n_eps(err_by_n, eps):
    for n in N_K3:
        e = err_by_n.get(n)
        if e is not None and e <= eps:
            return n
    return None  # "> 80"


def med(v):
    return st.median(v) if v else float("nan")


def dkey(d, x):
    """Key of a delta in the LSQ json (stored as str of the float)."""
    for k in d:
        if abs(float(k) - x) < 1e-12:
            return k
    raise KeyError(x)


def controls(by_ctrl=None):
    """Declared controls (validation V10): runge, mixed; Chebyshev on detuned RQ1 targets."""
    p_l = os.path.join(RAW, "controls-lsq.json")
    p_j = os.path.join(RAW, "controls.jsonl")
    if not (os.path.exists(p_l) and os.path.exists(p_j)):
        return {"status": "not run"}
    Lc = json.load(open(p_l))["lsq"]
    rows = [json.loads(l) for l in open(p_j) if l.strip()]
    out = {"source": {"jobs": "raw/controls.jsonl", "lsq": "raw/controls-lsq.json"},
           "n_jobs": len(rows), "errors": sum(1 for r in rows if r.get("error")),
           "diverged": sum(1 for r in rows if (r.get("result") or {}).get("diverged"))}
    full_lsq = json.load(open(os.path.join(RAW, "full-lsq.json")))["lsq"]
    k2c = {}
    for fam in ("EP", "ET"):
        own = full_lsq["K2"][fam]["E_delta_n20"]
        ch = Lc["K2_cheb"][fam]
        tr = defaultdict(list)
        for r in rows:
            j = r["job"]
            if j["kind"] == "K2" and j["fam"] == fam and r.get("result"):
                tr[j["delta"]].append(r["result"]["rmse_test"])
        k2c[fam] = {"lsq_cheb_over_own_n20": {k: ch[k] / own[dkey(own, float(k))] for k in ch},
                    "lsq_cheb_n20": ch,
                    "train_cheb_median_n20": {str(k): med(v) for k, v in sorted(tr.items())},
                    "G_cheb_over_own": Lc["G_cheb"][fam]}
        gv = [x for dl in Lc["G_cheb"][fam].values() for x in dl.values()]
        k2c[fam]["G_cheb_min"], k2c[fam]["G_cheb_max"] = min(gv), max(gv)
        g20 = [Lc["G_cheb"][fam][dl]["20"] for dl in Lc["G_cheb"][fam]]
        k2c[fam]["G_cheb_min_n20"], k2c[fam]["G_cheb_max_n20"] = min(g20), max(g20)
    out["cheb_on_detuned"] = k2c
    ctrl = {}
    for tg in ("runge", "mixed"):
        tr = defaultdict(lambda: defaultdict(list))
        for r in rows:
            j = r["job"]
            if j["kind"] == "CTRL" and j["target"] == tg and r.get("result"):
                tr[j["variant"]][j["n"]].append(r["result"]["rmse_test"])
        ctrl[tg] = {"lsq": Lc["ctrl"][tg],
                    "train_median": {v: {str(n): med(x) for n, x in sorted(d.items())} for v, d in tr.items()},
                    "n_eps_lsq": {v: {f"{e:g}": n_eps({int(n): x for n, x in Lc["ctrl"][tg][v].items()}, e)
                                      for e in EPS} for v in Lc["ctrl"][tg]}}
    out["targets"] = ctrl
    return out


def analyse():
    rows, L = load()
    out = {"source": {"jobs": "raw/full.jsonl", "lsq": "raw/full-lsq.json"},
           "deviations": {
               "check_every_epochs": 50,
               "note_check": "README-p6 asks for the training loss at every Adam epoch; the harness checks "
                             "every 50 epochs (check_every = 50)",
               "stop_metric": "test",
               "note_stop": "stop at tolerance 1e-12 used the TEST rmse (118 runs ended by it; best_epoch = "
                            "stopped_at); with a uniform cut 'best up to 20000' no cell median changes "
                            "(max rel. 4.4e-10); verdicts unaffected",
               "code_commit": "a7039812b70b891e21c8b6bd0f419ce80d3ad18f",
               "code_dirty": True}}
    by = defaultdict(list)
    for r in rows:
        by[r["job"]["kind"]].append(r)

    def res(r):
        return r["result"]

    out["integrity"] = {
        "n_jobs": len(rows),
        "errors": sum(1 for r in rows if r.get("error")),
        "diverged": sum(1 for r in rows if (r.get("result") or {}).get("diverged")),
        "late_spikes_final_gt_10x_report": sum(
            1 for r in rows if r["job"]["kind"] != "RQ2"
            and res(r)["rmse_test_final"] > 10 * res(r)["rmse_test"]),
    }

    # ---- RQ1 / K1 ----
    # cell = n, value = median over seeds (README, outcome rule); per-run exceedances are reported too
    k1 = {}
    for fam in ("EP", "ET"):
        cells = defaultdict(list)
        for r in by["K1"]:
            if r["job"]["fam"] == fam:
                cells[r["job"]["n"]].append(res(r)["rmse_test"])
        cell_med = {str(n): med(v) for n, v in sorted(cells.items())}
        runs_above = [{"n": r["job"]["n"], "seed": r["job"]["seed"], "rmse_test": res(r)["rmse_test"]}
                      for r in by["K1"] if r["job"]["fam"] == fam and res(r)["rmse_test"] > 1e-12]
        k1[fam] = {"lsq_max": max(L["K1"][fam].values()), "train_cell_median": cell_med,
                   "train_cell_median_max": max(cell_med.values()),
                   "train_runs": sum(len(v) for v in cells.values()), "train_runs_above_1e-12": runs_above,
                   "pass": max(L["K1"][fam].values()) <= 1e-12 and max(cell_med.values()) <= 1e-12}
    out["K1"] = k1

    # ---- RQ1 / K2 ----
    ref = L["ref_TH"]
    oh = [ref["T"]["order_h"], ref["H"]["order_h"]]
    window = [min(oh) - 0.2, max(oh) + 0.2]
    k2 = {"window_order_h": window, "ref_order_h": {"T": oh[0], "H": oh[1]}}
    for fam in ("EP", "ET"):
        d = L["K2"][fam]
        tr = defaultdict(list)
        for r in by["K2"]:
            if r["job"]["fam"] == fam:
                tr[r["job"]["delta"]].append(res(r)["rmse_test"])
        trm = {dl: med(v) for dl, v in tr.items()}
        pos = sorted(dl for dl in trm if dl > 0)
        neg = sorted((dl for dl in trm if dl < 0), key=abs)
        s_tr_pos = slope(pos, [trm[x] for x in pos])
        s_tr_neg = slope([-x for x in neg], [trm[x] for x in neg])
        k2[fam] = {"lsq_slope_delta_pos": d["slope_delta_pos"], "lsq_slope_delta_neg": d["slope_delta_neg"],
                   "train_slope_delta_pos": s_tr_pos, "train_slope_delta_neg": s_tr_neg,
                   "order_h": d["order_h"],
                   "train_median_by_delta": {str(k): v for k, v in sorted(trm.items())},
                   "pass_slope_lsq": all(0.9 <= d[k] <= 1.1 for k in ("slope_delta_pos", "slope_delta_neg")),
                   "pass_slope_train": all(0.9 <= s <= 1.1 for s in (s_tr_pos, s_tr_neg)),
                   "pass_order_h": window[0] <= d["order_h"] <= window[1]}
    out["K2"] = k2

    # ---- RQ1 / K3 and window G ----
    k3 = {}
    for fam in ("EP", "ET"):
        lsq_ne, tr_ne, tr_err = {}, {}, {}
        for v in (fam, "B", "cheb"):
            e_l = {int(n): e for n, e in L["K3"][fam][v].items()}
            tr = defaultdict(list)
            for r in by["K3"]:
                if r["job"]["fam"] == fam and r["job"]["variant"] == v:
                    tr[r["job"]["n"]].append(res(r)["rmse_test"])
            e_t = {n: med(x) for n, x in tr.items()}
            lsq_ne[v] = {f"{e:g}": n_eps(e_l, e) for e in EPS}
            tr_ne[v] = {f"{e:g}": n_eps(e_t, e) for e in EPS}
            tr_err[v] = {str(n): e_t[n] for n in sorted(e_t)}
        cmp_ = {}
        for mode, ne in (("lsq", lsq_ne), ("train", tr_ne)):
            for e in EPS:
                a, b = ne[fam][f"{e:g}"], ne["B"][f"{e:g}"]
                cmp_[f"{mode}_{e:g}"] = (a is not None) and (b is None or a <= b)
        G = L["G"][fam]
        gv = [x for dl in G.values() for x in dl.values()]
        g20 = [G[dl]["20"] for dl in G]
        k3[fam] = {"n_eps_lsq": lsq_ne, "n_eps_train": tr_ne, "train_median_err_by_n": tr_err,
                   "phi_le_B": cmp_, "G_min_all_n": min(gv), "G_max_all_n": max(gv),
                   "G_min_n20": min(g20), "G_max_n20": max(g20),
                   "G_by_delta_n20": {dl: G[dl]["20"] for dl in G},
                   "n_eps_own_note": "n_eps(own) = 5 is the first grid point: censored '<= 5'"}
    out["K3"] = k3

    # ---- RQ2 ----
    step_ep = math.log(16.0 ** (1 / 15))
    step_mu, step_g = 2.9 / 15, 1.45 / 15
    rq2 = defaultdict(list)
    for r in by["RQ2"]:
        j, R = r["job"], res(r)
        s, t = R["selected"], R["true"]
        if j["fam"] == "EP":
            dev = max(abs(math.log(s["p"] / t["p"])), abs(math.log(s["q"] / t["q"]))) / step_ep
        else:
            dev = max(abs(s["mu"] - t["mu"]) / step_mu, abs(s["gamma"] - t["gamma"]) / step_g)
        rq2[j["fam"]].append({"seed": j["seed"], "delta": j["delta"], "selected": s, "true": t,
                              "dev_steps": dev, "G": R["G"], "rmse_test": R["rmse_test"],
                              "rmse_test_B": R["rmse_test_B"], "val_rmse": R["val_rmse"]})
    rq2s = {}
    for fam, lst in rq2.items():
        both = sum(1 for x in lst if x["dev_steps"] <= 1.0 and x["G"] > 1.0)
        per_delta = {}
        for dl in sorted({x["delta"] for x in lst}):
            xs = [x for x in lst if x["delta"] == dl]
            per_delta[str(dl)] = {"selected": xs[0]["selected"], "true": xs[0]["true"],
                                  "dev_steps": xs[0]["dev_steps"], "G_median": med([x["G"] for x in xs]),
                                  "same_selection_all_seeds": len({json.dumps(x["selected"]) for x in xs}) == 1}
        rq2s[fam] = {"n": len(lst),
                     "share_dev_le_1": sum(1 for x in lst if x["dev_steps"] <= 1.0) / len(lst),
                     "share_G_gt_1": sum(1 for x in lst if x["G"] > 1.0) / len(lst),
                     "share_both": both / len(lst), "pass": both / len(lst) >= 0.8,
                     "G_min": min(x["G"] for x in lst), "G_max": max(x["G"] for x in lst),
                     "per_delta": per_delta}
    out["RQ2"] = rq2s

    # ---- RQ3 ----
    rq3 = {}
    for tg in ("sep2d_et", "comp2d_et"):
        e = defaultdict(list)
        for r in by["RQ3"]:
            if r["job"]["target"] == tg:
                e[r["job"]["variant"]].append(res(r)["rmse_test"])
        m = {v: med(x) for v, x in e.items()}
        spl = {v: m[v] for v in m if v not in ("cheb", "cubicB")}
        rq3[tg] = {"median_by_variant": m,
                   "spread_all": max(m.values()) / min(m.values()),
                   "spread_minimal_splines": max(spl.values()) / min(spl.values())}
        # Protocol text: "spread of variants <= 1.001" -- two readings (validation V6). Resolved
        # 2026-10-21 (reports/rule-conflicts.md, human: "decide yourself"): reading B -- "variants" =
        # spline families; Chebyshev and cubic B are CONTROLS (split fixed in code before the run, as
        # in K5 of kan1). Controls are printed on a separate line, not hidden.
        rq3[tg]["reading_with_controls_pass"] = rq3[tg]["spread_all"] <= 1.001
        rq3[tg]["pass"] = rq3[tg]["spread_minimal_splines"] <= 1.001
        best_spl = min(spl.values())
        rq3[tg]["controls_over_best_spline"] = {v: m[v] / best_spl for v in ("cheb", "cubicB") if v in m}
    out["RQ3"] = rq3

    # ---- RQ4 ----
    e = defaultdict(lambda: defaultdict(list))
    for r in by["RQ4"]:
        e[r["job"]["variant"]][r["job"]["n"]].append(res(r)["rmse_test"])
    ns = sorted(e["TET"])
    own = {n: med(e["TET"][n]) for n in ns}
    common = {}
    for n in ns:
        cand = {v: med(e[v][n]) for v in ("T", "ET", "B", "EP", "H")}
        best = min(cand, key=cand.get)
        common[n] = {"best": best, "err": cand[best], "all": cand}
    ratios = [common[n]["err"] / own[n] for n in ns if own[n] >= 1e-13]
    out["RQ4"] = {"own_median_by_n": {str(n): own[n] for n in ns},
                  "best_common_by_n": {str(n): common[n] for n in ns},
                  "ratio_common_over_own": {str(n): common[n]["err"] / own[n] for n in ns},
                  "own_below_1e-13_cells": [n for n in ns if own[n] < 1e-13],
                  "outcome_rule": H.outcome(ratios) if ratios else None,
                  "cells_in_rule": len(ratios), "descriptive": True,
                  "reading": "exact representation (own medians at rounding level 4.6e-13..5.8e-13) "
                             "against O(h^3) of the best common space; ratios are set by the rounding "
                             "floor and are not an effect size"}
    out["controls"] = controls(by_ctrl=None)
    out["RQ5"] = {"status": "not in these raw files: timing and cond are outside the parallel batch (protocol)"}

    def agg(c):
        return "transfers" if all(c) else ("partially" if any(c) else "does not transfer")
    c1 = [k1["EP"]["pass"], k1["ET"]["pass"],
          all(k2[f]["pass_slope_lsq"] and k2[f]["pass_order_h"] for f in ("EP", "ET")),
          all(all(k3[f]["phi_le_B"].values()) for f in ("EP", "ET"))]
    out["aggregate"] = {"RQ1": agg(c1), "RQ1_criteria": c1,
                        "RQ2": agg([rq2s[f]["pass"] for f in sorted(rq2s)]),
                        "RQ3": agg([rq3[t]["pass"] for t in rq3]),
                        "RQ3_reading": "B (spline families; controls separate) -- rule-conflicts 2026-10-21",
                        "RQ4": "descriptive"}
    return out, L


def figures(L):
    fig_style()
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(PAPER_ML, "manuscript", "figures"), exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(2 * FIG_WIDTH_IN * 0.62, 2.1))
    mk = {"EP": "o", "ET": "s"}
    for fam in ("EP", "ET"):
        d = L["K2"][fam]["E_delta_n20"]
        xs = [0.01, 0.02, 0.05, 0.1]
        ax[0].loglog(xs, [d[dkey(d, x)] for x in xs], mk[fam] + "-", ms=3,
                     label=r"$\varphi^{%s}$, $\delta>0$" % fam)
        ax[0].loglog(xs, [d[dkey(d, -x)] for x in xs], mk[fam] + "--", ms=3, mfc="none",
                     label=r"$\varphi^{%s}$, $\delta<0$" % fam)
    xs = [0.01, 0.1]
    ax[0].loglog(xs, [1.5e-7 * x / 0.01 for x in xs], "k:", lw=0.6, label="slope 1")
    ax[0].set_xlabel(r"$|\delta|$")
    ax[0].set_ylabel(r"RMSE (least squares, $n=20$)")
    ax[0].legend(frameon=False, fontsize=6)
    ax[0].set_title("(a)")
    for fam, ls in (("EP", "-"), ("ET", "--")):
        for v, lab in ((fam, r"$\varphi^{%s}$" % fam), ("B", r"$\varphi^{B}$"), ("cheb", "Chebyshev")):
            e = L["K3"][fam][v]
            ns = sorted(int(n) for n in e)
            ax[1].semilogy(ns, [max(e[str(n)], 1e-17) for n in ns], ls, marker=mk[fam], ms=3,
                           label="%s, target $f_{%s}$" % (lab, fam))
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel(r"$n$")
    ax[1].set_ylabel("RMSE (least squares)")
    ax[1].legend(frameon=False, fontsize=5.5)
    ax[1].set_title("(b)")
    fig.tight_layout()
    p = os.path.join(PAPER_ML, "manuscript", "figures", "fig_tml8.pdf")
    fig.savefig(p)
    return p


def table(out):
    os.makedirs(os.path.join(PAPER_ML, "manuscript", "tables"), exist_ok=True)
    k2, k3, rq2 = out["K2"], out["K3"], out["RQ2"]

    def ne(x, own=False):
        if x is None:
            return r"$>80$"
        return r"$\le %d$" % x if own and x == min(N_K3) else str(x)

    def sci(x):
        m, e = ("%.1e" % x).split("e")
        return r"$%s\cdot 10^{%d}$" % (m, int(e))
    lines = [r"\begin{tabular}{lcc}", r"\hline", r" & $\varphi^{EP}$ & $\varphi^{ET}$\\ \hline"]
    lines.append(r"slope in $|\delta|$ ($\delta>0$ / $\delta<0$) & %.3f / %.3f & %.3f / %.3f\\" % (
        k2["EP"]["lsq_slope_delta_pos"], k2["EP"]["lsq_slope_delta_neg"],
        k2["ET"]["lsq_slope_delta_pos"], k2["ET"]["lsq_slope_delta_neg"]))
    lines.append(r"order in $h$ ($\delta=0.05$) & %.2f & %.2f\\" % (k2["EP"]["order_h"], k2["ET"]["order_h"]))
    for e, tex in (("0.0001", "10^{-4}"), ("1e-06", "10^{-6}")):
        lines.append(r"$n_\varepsilon$, $\varepsilon=%s$: own / $B$ / Chebyshev & %s / %s / %s & %s / %s / %s\\" % (
            tex, *(ne(k3["EP"]["n_eps_lsq"][v][e], v == "EP") for v in ("EP", "B", "cheb")),
            *(ne(k3["ET"]["n_eps_lsq"][v][e], v == "ET") for v in ("ET", "B", "cheb"))))
    lines.append(r"ratio $E_B/E_{\rm own}$ on detuned targets, $n=20$, $|\delta|\le 0.1$ & %.1f--%.0f & %.1f--%.1f\\" % (
        k3["EP"]["G_min_n20"], k3["EP"]["G_max_n20"], k3["ET"]["G_min_n20"], k3["ET"]["G_max_n20"]))
    c = out.get("controls", {}).get("cheb_on_detuned")
    if c:
        lines.append(r"ratio $E_{\rm Cheb}/E_{\rm own}$ on detuned targets, $n=20$, $|\delta|\le 0.1$ & %s--%s & %s--%s\\" % (
            sci(c["EP"]["G_cheb_min_n20"]), sci(c["EP"]["G_cheb_max_n20"]),
            sci(c["ET"]["G_cheb_min_n20"]), sci(c["ET"]["G_cheb_max_n20"])))
    lines.append(r"two-stage estimate: within one step / $G>1$ & %d\%% / %d\%% & %d\%% / %d\%%\\" % (
        round(100 * rq2["EP"]["share_dev_le_1"]), round(100 * rq2["EP"]["share_G_gt_1"]),
        round(100 * rq2["ET"]["share_dev_le_1"]), round(100 * rq2["ET"]["share_G_gt_1"])))
    lines += [r"\hline", r"\end{tabular}"]
    p = os.path.join(PAPER_ML, "manuscript", "tables", "tab_tml8.tex")
    with open(p, "w") as fh:
        fh.write("% generated by minimal-kan-wt/synth/experiments/grant_kan/T-ML-8/analyse_tml8.py\n")
        fh.write("\n".join(lines) + "\n")
    return p


if __name__ == "__main__":
    out, L = analyse()
    H.write_json(os.path.join(RAW, "analysis.json"), out)
    print("figure:", figures(L))
    print("table:", table(out))
    print(json.dumps(out["aggregate"], indent=1))
