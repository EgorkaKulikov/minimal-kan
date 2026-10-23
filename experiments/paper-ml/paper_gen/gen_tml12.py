#!/usr/bin/env python3
"""Generator for the T-ML-12 (mode L) results of the ML paper.

Reads the analysis JSON written by
    T-ML-12/scripts/analyse_tml12_L.py --mode full --hypotheses
(schema at commit dc69ac2: keys cells, ratios, cheb_testable, hypotheses (r9 H12, superseded) and
hypotheses_p14 {H12-B, H12-G}) and the raw rows (raw/L/full.jsonl) for the error-vs-P curves. Writes into
the manuscript's generated/ directory:
    tml12_hb.tex         -- table 1: H12-B (headline; rival = best of B / bspl3 per class-C target)
    tml12_hg.tex         -- table 2: H12-G per global base (cheb, fourier, fourier_per, rbf), with the
                            mandatory Chebyshev reached / won / lost / not-reached line in the note
    tml12_superseded.tex -- table S: superseded r9 H12 with its formal outcome (supplementary)
    tml12_cheb_line.tex  -- the mandatory Chebyshev line as a sentence for the text
    tml12_cells.tex      -- per class-C target: median P_eps of phi_hat and of each base at eps = 1e-5
    tml12_curves.pdf + tml12_curves.tex -- median test RMSE against P for three representative targets
Outcomes are copied from the JSON, never recomputed here. Descriptive arithmetic only: Holm-adjusted p
within each declared family (two tolerances), tie counts, median k_cons of the won H12-G targets.
Usage: gen_tml12.py ANALYSIS_JSON [--raw RAW_JSONL] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_common as G  # noqa: E402

EPS = ("0.001", "1e-05")
EPS_TEX = {"0.001": r"$10^{-3}$", "1e-05": r"$10^{-5}$"}
LOCAL = ("B", "bspl3")
GLOBAL = ("cheb", "fourier", "fourier_per", "rbf")
METHODS = ("phi_hat",) + LOCAL + GLOBAL
# three representative class-C targets (declared here, before any full-run data exist): one per
# combination of oscillation type and singularity at the middle frequency level, plus the high-level kink
REPRESENTATIVE = ("c_hk_mid", "c_dp_mid", "c_hk_high")
COND = "cond2_nz"
BASES_R9 = LOCAL + GLOBAL     # bases of the superseded r9 H12


def _holm_adj(ps):
    """Holm-adjusted p within one declared family (descriptive; the outcome is copied, not recomputed)."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [None] * len(ps), 0.0
    for j, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - j) * ps[i]))
        adj[i] = run
    return adj


def _median(v):
    v = sorted(x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x)))
    n = len(v)
    return None if n == 0 else (v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2]))


def _excluded(r):
    return "excluded" in r.get("note", "")


def _wlt(r, n_cells):
    return f"{r['pos']}/{r['neg']}/{max(n_cells - r['n'], 0)}"


def _oc(r):
    s = G.outcome(r["outcome"])
    return s + (r"$^{u}$" if r.get("untestable") and r["outcome"] != "not testable" else "")


HDR = ["Class", r"$\varepsilon$", "$n$", "W/L/T", r"$p_{\mathrm{Holm}}$", r"med.\ $\rho$", r"95\,\% CI",
       r"$k_{\mathrm{cons}}$", "Outcome"]


def hb_table(an):
    h = (an.get("hypotheses_p14") or {}).get("H12-B")
    if not h:
        return None
    es = [e for e in EPS if e in h]
    adj = dict(zip(es, _holm_adj([h[e]["p"] for e in es])))
    rows = []
    for e in es:
        r = h[e]
        rows.append(["C", EPS_TEX[e], str(r["n"]), _wlt(r, len(r.get("cells", {}))), G.fmt_p(adj[e]),
                     G.fmt_num(r.get("median_rho")), G.fmt_ci(r.get("ci")), G.fmt_num(r.get("k_cons_median")),
                     _oc(r)])
    bc = "; ".join(f"{EPS_TEX[e]}: " + ", ".join(f"{G.SHORT[b]} {h[e].get('best_counts', {}).get(b, 0)}"
                                                  for b in LOCAL) for e in es)
    note = (r"Class C: mixed targets. In each target the rival is the B-spline edge (quadratic B2 or cubic "
            r"B3) that needs fewer parameters to reach $\varepsilon$ (rival used, by tolerance: " + bc + r"). "
            r"$\rho$: ratio of the parameter counts $P_\varepsilon$, rival over ours, medians over ten seeds; "
            r"$\rho>1$ favours the minimal-spline edge. $n$: targets with a sign; W/L/T: targets won, lost "
            r"and tied. Sign test, Holm correction over the two tolerances. $k_{\mathrm{cons}}$: median "
            r"conservative ratio over the won targets (smallest over the local rivals). Rules in this order: ties "
            r"in more than half of the targets decide the outcome (difference not established); otherwise a test "
            r"needs at least six targets with a sign. $^{u}$Fewer than six targets with a sign, so no test is "
            r"possible ($p=1$); the outcome follows from the tie rule.")
    return G.table(
        r"Parameters to a given accuracy against the B-spline edge (quadratic or cubic) that needs "
        r"fewer parameters on each target.",
        "tab:params-b", "llrlrrlrl", HDR, rows, note=note,
        src_note="analysis JSON hypotheses_p14.H12-B (analyse_tml12_L.py --hypotheses)")


def _kcons_won(an, b, e):
    ks = [r.get("k_cons") for k, r in an.get("ratios", {}).items()
          if k.split("|")[0] == COND and k.split("|")[1].startswith("c_") and k.split("|")[2] == b
          and k.split("|")[3] == e and r.get("sign") == 1 and not _excluded(r)]
    return _median(ks)


def cheb_lines(an):
    """Mandatory statement (p14 m3) from H12-G cheb rows: reached / won / lost / not reached."""
    hc = ((an.get("hypotheses_p14") or {}).get("H12-G") or {}).get("cheb") or {}
    out = []
    for e in EPS:
        c = (hc.get(e) or {}).get("cheb_counts")
        if not c:
            continue
        s = (rf"at $\varepsilon={EPS_TEX[e][1:-1]}$ Chebyshev reached $\varepsilon$ in {c['reached']} cells; "
             rf"the minimal-spline edge won {c['won']} / lost {c['lost']}; "
             rf"not reached {c['not_reached']}")
        extra = [f"{c[k]} {w}" for k, w in (("both_censored", "with both edges censored"),
                                            ("n1c", "with a failed node of a censored base")) if c.get(k)]
        if extra:
            s += " (further excluded: " + ", ".join(extra) + ")"
        out.append(s)
    return out


def hg_table(an):
    h = (an.get("hypotheses_p14") or {}).get("H12-G")
    if not h:
        return None
    rows = []
    for b in GLOBAL:
        d = h.get(b) or {}
        es = [e for e in EPS if e in d]
        if not es:
            continue
        adj = dict(zip(es, _holm_adj([d[e]["p"] for e in es])))
        for e in es:
            r = d[e]
            oc = G.outcome(r["outcome"]) + (r"$^{s}$" if r.get("label") else "")
            rows.append([G.SHORT[b], EPS_TEX[e], str(r["n"]), _wlt(r, len(r.get("rhos", []))),
                         G.fmt_p(adj[e]), G.fmt_num(r.get("median_rho")), G.fmt_ci(r.get("ci")),
                         G.fmt_num(_kcons_won(an, b, e)), oc])
    cl = cheb_lines(an)
    any_s = any(r[-1].endswith(r"$^{s}$") for r in rows)
    note = (r"Class C: mixed targets. Each global base is a separate comparison with its own Holm "
            r"correction over the two tolerances; $\rho$, $n$, W/L/T, $k_{\mathrm{cons}}$ as in "
            r"Table~\ref{tab:params-b}. Targets where a base did not reach $\varepsilon$ are excluded. "
            + (r"$^{s}$Secondary result, no correction across bases. " if any_s else "")
            + r"Ties in more than half of the targets decide the outcome (difference not established); otherwise "
              r"the sign test is applied with at least seven targets with a sign for Chebyshev edges and with "
              r"at least one for the other bases. "
            + (("Chebyshev: " + "; ".join(cl) + ". ") if cl else "") + G.SHORT_LEGEND + ".")
    hdr = ["Base"] + HDR[1:]
    return G.table(
        r"Parameters to a given accuracy against global bases, each base a separate comparison.",
        "tab:params-g", "llrlrrlrl", hdr, rows, note=note,
        src_note="analysis JSON hypotheses_p14.H12-G (analyse_tml12_L.py --hypotheses)")


def superseded_table(an):
    h = an.get("hypotheses")
    if not h:
        return None
    rows = []
    for e in EPS:
        x = h.get(e)
        if not x:
            continue
        for b in BASES_R9:
            r = x.get("bases", {}).get(b)
            if r is None:
                continue
            rows.append([EPS_TEX[e], G.SHORT[b], f"{r['pos']}/{r['neg']}", G.fmt_p(r["p"]), G.outcome(r["outcome"])])
        H = x.get("H12", {})
        against = ", ".join(G.SHORT[b] for b in H.get("against", []))
        lv = ", ".join(G.SHORT[b] for b in H.get("loss_vs", [])) or "none"
        rows.append([EPS_TEX[e], r"\textit{all}$^{a}$", "", "", G.outcome(H.get("outcome", "not testable"))
                     + f" (loss vs: {lv})"])
        rows[-1][1] += f" ({against})" if against else ""
    note = (r"Superseded formulation of the parameter hypothesis (minimal-spline edge against every base "
            r"jointly), reported with its formal outcome. Per base: W/L = targets won/lost, unadjusted sign-test "
            r"$p$, Holm over the two tolerances within each base. $^{a}$Joint outcome over the listed bases "
            r"(intersection--union). " + G.SHORT_LEGEND + ".")
    return G.table(r"Earlier joint formulation of the parameter comparison (against all bases at once), "
                   r"with its formal outcome.", "tab:params-superseded",
                   "lllrl", [r"$\varepsilon$", "Base", "W/L", "$p$", "Outcome"], rows, note=note,
                   src_note="analysis JSON hypotheses (r9 H12, superseded by p14)")


def cells_table(an, eps="1e-05"):
    cells = an.get("cells", {})
    targets = sorted({k.split("|")[1] for k in cells if k.split("|")[1].startswith("c_")})
    if not targets:
        return None
    rows = []
    for t in targets:
        row = [G.tex_escape(t)]
        for m in METHODS:
            c = cells.get(f"{COND}|{t}|{m}|{eps}")
            if c is None:
                row.append("--")
                continue
            v = c.get("median")
            cen = c.get("censored", 0)
            s = G.fmt_num(v, 3) if v is not None and not (isinstance(v, float) and math.isinf(v)) else "--"
            if cen:
                s += rf"$^{{{cen}}}$"
            row.append(s)
        rows.append(row)
    return G.table(
        r"Median parameter count $P_\varepsilon$ at $\varepsilon=" + ("10^{-5}" if eps == "1e-05" else "10^{-3}")
        + r"$ by class-C target and method (ten seeds). A superscript gives the number of seeds that did "
        r"not reach $\varepsilon$ within the grid.",
        "tab:params-cells", "l" + "r" * len(METHODS),
        ["Target"] + [G.SHORT[m] for m in METHODS], rows, note=G.SHORT_LEGEND + ".",
        src_note="analysis JSON cells (cond2_nz|target|method|eps)")


def load_rows(path):
    rows = []
    for line in open(path):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def curves(rows, targets=REPRESENTATIVE):
    """{target: {method: [(P, median test rmse over ok seeds)]}}."""
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("status") != "ok" or r.get("target") not in targets or r.get("method") not in METHODS:
            continue
        v = sorted(f["rmse"] for f in r.get("final", []) if f.get("status") == "ok"
                   and f.get("rmse") is not None and math.isfinite(f["rmse"]))
        if not v:
            continue
        n = len(v)
        out[r["target"]][r["method"]].append((r["P_budget"], (v[(n - 1) // 2] + v[n // 2]) / 2))
    for t in out:
        for m in out[t]:
            out[t][m].sort()
    return out


def curves_figure(cv, path_pdf):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"phi_hat": ("k", "-", "o"), "B": ("tab:blue", "--", "s"), "bspl3": ("tab:blue", "-.", "^"),
             "cheb": ("tab:red", ":", "v"), "fourier": ("tab:orange", ":", "D"),
             "fourier_per": ("tab:orange", "--", "d"), "rbf": ("tab:green", ":", "x")}
    targets = [t for t in REPRESENTATIVE if t in cv]
    fig, axes = plt.subplots(1, max(len(targets), 1), figsize=(3.2 * max(len(targets), 1), 2.8), sharey=True)
    if len(targets) <= 1:
        axes = [axes]
    for ax, t in zip(axes, targets):
        for m in METHODS:
            if m not in cv[t]:
                continue
            P, e = zip(*cv[t][m])
            c, ls, mk = style[m]
            ax.loglog(P, e, color=c, ls=ls, marker=mk, ms=3, lw=1, label=G.METHOD_TEX[m].replace("$", "")
                      if m != "phi_hat" else "ours")
        for eps in (1e-3, 1e-5):
            ax.axhline(eps, color="0.7", lw=0.6)
        ax.set_title(t.replace("_", r"\_"), fontsize=9)
        ax.set_xlabel("parameters $P$")
    axes[0].set_ylabel("test RMSE (median of seeds)")
    axes[-1].legend(fontsize=6, loc="lower left")
    fig.tight_layout()
    fig.savefig(path_pdf)
    plt.close(fig)


def curves_tex():
    return (r"\begin{figure}[t]\centering" "\n"
            r"\includegraphics[width=\linewidth]{generated/tml12_curves.pdf}" "\n"
            r"\caption{Test error against the number of parameters for three class-C targets "
            r"(mixed oscillating or damped component with a kink or a narrow peak); medians over ten seeds. "
            r"Horizontal lines: the tolerances $10^{-3}$ and $10^{-5}$.}\label{fig:err-params}" "\n"
            r"\end{figure}" "\n")


def cheb_line_tex(an):
    cl = cheb_lines(an)
    return ("Chebyshev edges, class C: " + "; ".join(cl) + ".\n") if cl else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis")
    ap.add_argument("--raw", default=None)
    ap.add_argument("--out", default=G.DEFAULT_OUT)
    a = ap.parse_args(argv)
    an = json.load(open(a.analysis))
    written = []
    for name, fn in (("tml12_hb.tex", hb_table), ("tml12_hg.tex", hg_table),
                     ("tml12_superseded.tex", superseded_table), ("tml12_cheb_line.tex", cheb_line_tex),
                     ("tml12_cells.tex", cells_table)):
        t = fn(an)
        if t:
            written.append(G.write(a.out, name, t, __file__))
    if a.raw:
        cv = curves(load_rows(a.raw))
        if cv:
            os.makedirs(a.out, exist_ok=True)
            curves_figure(cv, os.path.join(a.out, "tml12_curves.pdf"))
            written.append(G.write(a.out, "tml12_curves.tex", curves_tex(), __file__))
    for w in written:
        print("wrote", w)
    return written


if __name__ == "__main__":
    main()
