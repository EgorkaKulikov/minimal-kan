#!/usr/bin/env python3
"""Generator for the T-ML-12c (accuracy per compute) results of the ML paper.

Reads T-ML-12c/raw/analyse12c.json (schema of analyse12c.py, protocol T-ML-12c-p2 §5: eps_H,
hypotheses {HC-train, HC-inf} with rows and verdict, descriptive_other_eps, crossover, P_over_Kstar) and,
for the curves, T-ML-12c/raw/time12c.jsonl (records: method, family, K, d_in, threads, prec, valid,
fwd_med, fb_med, *_iqr). Writes into the manuscript's generated/ directory:
    tml12c_cost.tex     -- HC-train and HC-inf verdicts + per-target cost ratios and the rival used
    tml12c_curves.pdf + tml12c_curves.tex -- t(K) for every method (1 thread, float64, d_in = 1), with K*
Outcomes are copied from the JSON. Every caption states the measurement conditions (p2, M5).
Usage: gen_tml12c.py ANALYSIS_JSON [--times TIMES_JSONL] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_common as G  # noqa: E402

COND_TEX = (r"per-edge evaluation cost at the parameter count required for $\varepsilon$ "
            r"(single layer, batch 4096, single-thread CPU, float64, PyTorch eager)")
CURVE_METHODS = ("phi_hat", "bspl3_s", "cheb_loop", "cheb_vec", "fourier", "rbf")
CURVE_TEX = {"phi_hat": "ours", "bspl3_s": "cubic B (sparse)", "cheb_loop": "Chebyshev (recurrence)",
             "cheb_vec": "Chebyshev (vectorised)", "fourier": "Fourier", "rbf": "RBF"}


def cost_table(an):
    hyp = an.get("hypotheses", {})
    if not hyp:
        return None
    eps = an.get("eps_H")
    eps_tex = r"$10^{-5}$" if eps == 1e-5 else r"$10^{-3}$"
    rows = []
    for name, lab in (("HC-train", "training step"), ("HC-inf", "inference")):
        v = hyp.get(name, {}).get("verdict")
        if not v:
            continue
        rows.append(["C", lab, eps_tex, f"{v['plus']}/{v['minus']}", G.fmt_p(v.get("p")),
                     G.fmt_num(v.get("median_r")), G.fmt_ci(v.get("ci95")), G.outcome(v["outcome"])])
    other = an.get("descriptive_other_eps") or {}
    o_tex = r"$10^{-3}$" if eps == 1e-5 else r"$10^{-5}$"
    for name, lab in (("train", "training step"), ("inf", "inference")):
        v = other.get(name)
        if v:
            rows.append(["C", lab, o_tex + "$^{d}$", f"{v['plus']}/{v['minus']}", G.fmt_p(v.get("p")),
                         G.fmt_num(v.get("median_r")), G.fmt_ci(v.get("ci95")), "--"])
    per = []
    tr = {r["target"]: r for r in hyp.get("HC-train", {}).get("rows", [])}
    inf = {r["target"]: r for r in hyp.get("HC-inf", {}).get("rows", [])}
    for t in sorted(set(tr) | set(inf)):
        a, b = tr.get(t, {}), inf.get(t, {})
        rival = a.get("rival") or b.get("rival")
        per.append([G.tex_escape(t), G.fmt_num(a.get("phi_node"), 4), G.SHORT.get(rival, "--") if rival else "--",
                    G.fmt_num(a.get("r")), G.fmt_num(b.get("r")),
                    G.fmt_num(a.get("HC_B", {}).get("r")) if a.get("HC_B") else "--",
                    "excluded$^{b}$" if a.get("note") else ""])
    any_excl = any(row[-1] for row in per)
    used = {row[2] for row in per if row[2] != "--"} | {"B3"}
    note = (r"$r$ = cost of the cheapest global edge that reaches $\varepsilon$ divided by the cost of the "
            r"minimal-spline edge at its own $P_\varepsilon$ (minimum of 30 interleaved repetitions, each at least 0.1\,s, on a non-dedicated machine); $r>1$ favours the "
            r"minimal-spline edge. Holm correction over the two hypotheses. The last numeric column compares "
            r"with a sparse cubic B-spline edge (secondary, outside the correction). "
            + (r"$^{b}$Excluded by the declared rule (the minimal-spline edge or no global edge reached "
               r"$\varepsilon$). " if any_excl else "") + G.legend(used) + ". " + G.TARGET_CODES + ".")
    if not any_excl:                                  # no excluded target: drop the empty marker column
        per = [row[:-1] for row in per]
    note1 = (r"Class C: mixed targets. $r$: cost of the cheapest global edge that reaches $\varepsilon$ "
             r"over the cost of the minimal-spline edge, both at their own $P_\varepsilon$; $r>1$ favours the "
             r"minimal-spline edge. W/L: targets with $r>1$ / $r<1$; two-sided sign test, unadjusted $p$, Holm "
             r"correction over "
             r"the two hypotheses; a test needs at least seven targets with a sign. "
             r"$^{d}$Tolerance outside the test: signs and ratios without a test.")
    t1 = G.table("Evaluation cost at equal accuracy: " + COND_TEX + ".", "tab:cost", "lllrrrll",
                 ["Class", "Cost", r"$\varepsilon$", "W/L", "$p$", r"median $r$", r"95\,\% CI", "Outcome"],
                 rows, note=note1, src_note="analyse12c.json hypotheses.*.verdict, descriptive_other_eps")
    t2 = G.table(r"Cost ratios by class-C target at $\varepsilon=$ " + eps_tex + ".", "tab:cost-cells",
                 "lrlrrrl" if any_excl else "lrlrrr",
                 ["Target", r"$P_\varepsilon$ (ours)", "Rival", r"$r$ (train)", r"$r$ (infer.)",
                  r"$r$ vs B3"] + ([""] if any_excl else []), per, note=note,
                 src_note="analyse12c.json hypotheses.*.rows")
    return t1 + "\n" + t2


def load_curves(path, threads=1, prec="f64", d_in=1):
    out = defaultdict(list)
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (r.get("threads") != threads or r.get("prec") != prec or r.get("d_in") != d_in
                or not r.get("valid")):
            continue
        m = r["method"]
        if m == "phi_hat" and r.get("family") not in (None, "T"):
            continue
        out[m].append((r["K"], r["fwd_med"], r["fb_med"]))
    for m in out:
        out[m].sort()
    return out


def kstar_map(crossover):
    """K* per global base and the bases whose K* is only an upper bound.

    Accepts the analyse12c.py schema (p4 m6: {d_in, dropped_K, bases: {b: {K_star, dropped_K_below,
    K_star_is_upper_bound}}}) and the earlier flat schema {b: K}. Values are copied, never recomputed."""
    if not crossover:
        return {}, set()
    if isinstance(crossover.get("bases"), dict):
        bases = crossover["bases"]
        return ({b: v.get("K_star") for b, v in bases.items()},
                {b for b, v in bases.items() if v.get("K_star_is_upper_bound")})
    return dict(crossover), set()


def curves_figure(cv, kstar, path_pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=False)
    for ax, idx, title in ((axes[0], 1, "inference (forward)"), (axes[1], 2, "training step (forward + backward)")):
        for m in CURVE_METHODS:
            if m not in cv:
                continue
            K = [x[0] for x in cv[m]]
            t = [x[idx] * 1e3 for x in cv[m]]
            ax.loglog(K, t, marker="o", ms=3, lw=1, label=CURVE_TEX[m], color="k" if m == "phi_hat" else None)
        ax.set_xlabel("basis functions per edge $K$")
        ax.set_title(title, fontsize=9)
    for b, k in (kstar or {}).items():
        if k:
            axes[1].axvline(k, color="0.6", lw=0.6, ls=":")
            axes[1].text(k, 0.98, " " + CURVE_TEX.get(b, G.METHOD_TEX.get(b, b)).split(" (")[0], fontsize=5,
                         rotation=90, va="top", ha="left", color="0.4", transform=axes[1].get_xaxis_transform())
    axes[0].set_ylabel("time per batch, ms")
    axes[1].legend(fontsize=6, loc="upper left")
    fig.tight_layout()
    fig.savefig(path_pdf, metadata={"CreationDate": None})  # byte-stable on rerun
    plt.close(fig)


def curves_tex(kstar, upper=(), dropped=None):
    ks = ", ".join(f"{G.METHOD_TEX.get(b, b)}: $K^*" + (r"\le " if b in upper else "=") + f"{k}$"
                   for b, k in (kstar or {}).items() if k)
    if any(k and b in upper for b, k in (kstar or {}).items()):
        per = "; ".join(G.METHOD_TEX.get(b, b) + r": $K=" + ", ".join(str(K) for K in (dropped or {}).get(b, [])) + "$"
                        for b, k in (kstar or {}).items() if k and b in upper and (dropped or {}).get(b))
        ks += (r"; $\le$: upper bound, because curve nodes below it were discarded as noisy"
               + (" (" + per + ")" if per else "") + ", so the crossover may lie at one of them")
    none = [G.METHOD_TEX.get(b, b) for b, k in (kstar or {}).items() if not k]
    if ks and none:
        ks += "; no crossover on the measured grid for " + ", ".join(none)
    ks = ks or "no crossover on the measured grid"
    return (r"\begin{figure}[t]\centering" "\n"
            r"\includegraphics[width=\linewidth]{generated/tml12c_curves.pdf}" "\n"
            r"\caption{Time per batch against the number of basis functions per edge "
            r"(layer with one input, batch 4096, single-thread CPU, float64, PyTorch eager); the curves "
            r"show medians of 30 repetitions. Dotted lines: the crossover $K^*$, the smallest $K$ at which "
            r"the minimal-spline edge is cheaper than a global edge, determined from the minima of the "
            r"repetitions as in Table~\ref{tab:cost} (" + ks + r").}\label{fig:cost}" "\n" r"\end{figure}" "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis")
    ap.add_argument("--times", default=None)
    ap.add_argument("--out", default=G.DEFAULT_OUT)
    a = ap.parse_args(argv)
    an = json.load(open(a.analysis))
    written = []
    t = cost_table(an)
    if t:
        written.append(G.write(a.out, "tml12c_cost.tex", t, __file__))
    if a.times:
        cv = load_curves(a.times)
        if cv:
            os.makedirs(a.out, exist_ok=True)
            kstar, upper = kstar_map(an.get("crossover"))
            curves_figure(cv, kstar, os.path.join(a.out, "tml12c_curves.pdf"))
            xb = (an.get("crossover") or {}).get("bases") or {}
            dropped = {b: v.get("dropped_K_below", []) for b, v in xb.items() if isinstance(v, dict)}
            written.append(G.write(a.out, "tml12c_curves.tex", curves_tex(kstar, upper, dropped),
                                   __file__))
    for w in written:
        print("wrote", w)
    return written


if __name__ == "__main__":
    main()
