"""LaTeX tables (PAA style, booktabs) and one figure for T-ML-13 from analysis_t13.json.

Usage: python make_tables_t13.py [--json raw/analysis_t13.json] [--outdir tables]
Writes tab_t13_hyp.tex, tab_t13_cells.tex, tab_t13_bwt.tex and fig_t13.pdf. No recomputation.
"""
from __future__ import annotations

import argparse
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
GLOBAL = ("cheb", "fourier_per", "rbf", "mlp")
LOCAL = ("B", "bspl3")
NAMES = {"phi_hat": "ms", "cheb": "Cheb.", "fourier_per": "Fourier", "rbf": "RBF", "mlp": "MLP",
         "B": "B$_2$", "bspl3": "B$_3$"}
CELL_TEX = {"s_low-edge": r"$s(\omega_\mathrm{low})$", "s_mid-edge": r"$s(\omega_\mathrm{mid})$",
            "s_high-edge": r"$s(\omega_\mathrm{high})$", "d_low-edge": r"$d(\omega_\mathrm{low})$",
            "d_mid-edge": r"$d(\omega_\mathrm{mid})$", "d_high-edge": r"$d(\omega_\mathrm{high})$",
            "a1-21": r"$a_1$ [2,1]", "a2-21": r"$a_2$ [2,1]", "a3-21": r"$a_3$ [2,1]",
            "a1-251": r"$a_1$ [2,5,1]", "a2-251": r"$a_2$ [2,5,1]", "a3-251": r"$a_3$ [2,5,1]"}


def f(x, fmt="{:.2f}"):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "--"
    return fmt.format(v) if math.isfinite(v) else "--"


def tab_hyp(res):
    L = [r"\begin{table}[t]", r"\centering",
         r"""\caption{Tasks with drifting inputs: sign tests over the 12 hypothesis cells. Cell value: median over
seeds of the final average log-error $\mathrm{ACC}_{\log}$; the ratio of a cell is
$10^{\mathrm{ACC}_{\log}(\text{competitor})-\mathrm{ACC}_{\log}(\text{minimal splines})}$, and a ratio above
1 favours minimal splines; $k^+$ and $k^-$ count the cells in favour of and against minimal splines. All variants without a buffer or a penalty (naive) except the competitor of
H2. The tests use the doubled training budget (3000 Adam steps per task, seeds 1--3), to which the
protocol moves when doubling changes the sign of a hypothesis cell; the descriptive tables of all cells
at the main budget (1500 steps, seeds 1--10) are in the Supplementary.}""",
         r"\label{tab:t13-hyp}", r"\begin{tabular}{lrrrrll}", r"\toprule",
         r"Comparison & $k^+$ & $k^-$ & cells & $p$ & median ratio [95\% CI] & outcome \\", r"\midrule"]

    def row(name, r):
        p = r.get("p_holm", r["p"])
        ci = r.get("ci")
        mr = r.get("median_r")
        rr = "--" if mr in (None, "nan") else (f"{float(mr):.2f}" + (f" [{float(ci[0]):.2f}, {float(ci[1]):.2f}]"
                                                                    if ci else ""))
        L.append(f"{name} & {r['k_pos']} & {r['k_neg']} & {r['n']} & {f(p, '{:.2g}')} & {rr} & "
                 f"{r['outcome'].replace('_', ' ')} \\\\")
    for m in GLOBAL:
        row(f"H1: vs {NAMES[m]} (naive)", res["H1"][m])
    L.append(r"\midrule")
    for m in LOCAL:
        row(f"H1-loc: vs {NAMES[m]} (naive)", res["H1_lok"][m])
    L.append(r"\midrule")
    row("H2: vs per-cell best of eight", res["H2"])
    L += [r"\bottomrule", r"\end{tabular}",
          r"""\par\smallskip{\footnotesize $p$ for H1 and H1-loc is Holm-adjusted (families of 4 and 2); H2 is one
intersection--union hypothesis without adjustment.}""", r"\end{table}"]
    return "\n".join(L)


def tab_cells(res):
    D = res["descriptive"]["cells"]
    per = res["per_cell"]
    cols = ["phi_hat"] + list(LOCAL) + list(GLOBAL)
    L = [r"\begin{table}[t]", r"\centering",
         r"""\caption{Tasks with drifting inputs, all cells at the main budget (1500 Adam steps per task, median over seeds 1--10; descriptive, the sign tests of the main text use the doubled budget): $\mathrm{ACC}_{\log}$, the mean $\log_{10}$ test RMSE after the last task (lower is better), naive training. ms: minimal-spline edges; B$_2$, B$_3$: quadratic and cubic B-spline edges; Cheb.: Chebyshev edges; MLP: multilayer perceptron. Last column: the per-cell best of the eight replay and EWC variants. Cells: $s(\omega)=\sin(\omega x+0.3)$ and $d(\omega)=e^{-x}\sin(\omega x+0.3)$ on one edge, $\omega_\mathrm{low},\omega_\mathrm{mid},\omega_\mathrm{high}=5.994,\ 11.904,\ 18$; additive targets on networks $[2,1]$ and $[2,5,1]$: $a_1=s(\omega_\mathrm{mid})(x_1)+d(\omega_\mathrm{low})(x_2)$, $a_2=s(\omega_\mathrm{low})(x_1)+s(\omega_\mathrm{mid})(x_2)$, $a_3=d(\omega_\mathrm{mid})(x_1)+d(\omega_\mathrm{low})(x_2)$.}""", r"\label{tab:t13-cells}",
         r"\begin{tabular}{l" + "r" * (len(cols) + 1) + "}", r"\toprule",
         "Cell & " + " & ".join(NAMES[c] for c in cols) + r" & best remedy \\", r"\midrule"]
    for c in res["hyp_cells_used"]:
        d = D.get(c, {})
        vals = [f(d.get(f"{m}|naive", {}).get("ACC_log")) for m in cols]
        b = per.get(c, {}).get("H2_best")
        bv = f(d.get(f"{b[0]}|{b[1]}", {}).get("ACC_log")) + f" ({NAMES[b[0]]}, {b[1]})" if b else "--"
        L.append(CELL_TEX.get(c, c) + " & " + " & ".join(vals) + f" & {bv} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def tab_bwt(res):
    D = res["descriptive"]["cells"]
    cols = ["phi_hat"] + list(LOCAL) + list(GLOBAL)
    L = [r"\begin{table}[t]", r"\centering",
         r"""\caption{Tasks with drifting inputs, main budget (1500 Adam steps per task, median over seeds 1--10; descriptive), naive training: backward transfer $\mathrm{BWT}_{\log}$ ($>0$ means forgetting; by analogy with Lopez-Paz and Ranzato, sign reversed) / forgetting ratio $F$, the median over the first three tasks of the test error after the last task divided by the test error right after training on that task. Column and cell names as in Table~\ref{tab:t13-cells}.}""", r"\label{tab:t13-bwt}",
         r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
         "Cell & " + " & ".join(NAMES[c] for c in cols) + r" \\", r"\midrule"]
    for c in res["hyp_cells_used"]:
        d = D.get(c, {})
        vals = [f(d.get(f"{m}|naive", {}).get("BWT_log")) + " / " + f(d.get(f"{m}|naive", {}).get("F"), "{:.2g}")
                for m in cols]
        L.append(CELL_TEX.get(c, c) + " & " + " & ".join(vals) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L)


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = res["hyp_cells_used"]
    per = res["per_cell"]
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    keys = list(GLOBAL) + ["H2"]
    lab = {"cheb": "Chebyshev", "fourier_per": "Fourier", "rbf": "RBF", "mlp": "MLP",
           "H2": "best replay/EWC"}
    mk = {"cheb": "o", "fourier_per": "s", "rbf": "^", "mlp": "D", "H2": "*"}
    for i, k in enumerate(keys):
        xs, ys = [], []
        for j, c in enumerate(cells):
            v = per.get(c, {}).get(k)
            try:
                v = float(v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                xs.append(j + (i - 2) * 0.12)
                ys.append(v)
        ax.plot(xs, ys, mk[k], ms=5 if k != "H2" else 8, label=lab[k], ls="none")
    ax.axhline(0.0, color="k", lw=0.8)
    for y in (math.log10(0.8), math.log10(1.25)):
        ax.axhline(y, color="0.6", lw=0.6, ls="--")
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([CELL_TEX.get(c, c) for c in cells], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel(r"$\Delta=\log_{10} r$")
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(HERE, "raw", "analysis_t13.json"))
    ap.add_argument("--outdir", default=os.path.join(HERE, "tables"))
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    res = json.load(open(a.json))
    for name, fn in (("tab_t13_hyp.tex", tab_hyp), ("tab_t13_cells.tex", tab_cells),
                     ("tab_t13_bwt.tex", tab_bwt)):
        with open(os.path.join(a.outdir, name), "w") as fh:
            fh.write(fn(res) + "\n")
    figure(res, os.path.join(a.outdir, "fig_t13.pdf"))
    print("tables and figure written to", a.outdir)
