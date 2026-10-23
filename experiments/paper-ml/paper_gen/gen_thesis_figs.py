#!/usr/bin/env python3
"""Thesis figures of the ML paper (parameters vs B-splines, cost vs accuracy, error away from a singularity).

Inputs (protocol analysis outputs only; nothing is recomputed beyond medians over seeds):
  --l-raw      T-ML-12/raw/L/full.jsonl        rows: target, method, P_budget, status, chosen, final[rmse, away]
  --l-analysis T-ML-12/raw/L/full-analysis.json  hypotheses_p14.H12-B.<eps>.cells.<t>.rho, median_rho
  --times      T-ML-12c/raw/time12c.jsonl      method, family, K, d_in, threads, prec, valid, fwd_med, fb_med
  --region     analyse_region12 --json output  cells.<t>.{status, rho, rival, node}
Writes PDF + figure snippet into the manuscript's generated/ directory:
  thesis_params.{pdf,tex}  fig:thesis-params  error vs P, ours vs B2/B3 (globals grey) + rho per target
  thesis_cost.{pdf,tex}    fig:thesis-cost    time per batch vs achieved error (inference, training step)
  thesis_local.{pdf,tex}   fig:thesis-local   error away from the singularity vs P, ours vs best global
--synthetic stamps every figure "SYNTHETIC DATA - TEST ONLY" and refuses the manuscript directory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_common as G  # noqa: E402

LOCAL = ("B", "bspl3")
GLOBAL = ("cheb", "fourier", "fourier_per", "rbf")
METHODS = ("phi_hat",) + LOCAL + GLOBAL
# representative class-C targets, declared before any full-run data exist (one kink, one peak)
REPR = ("c_hk_mid", "c_dp_mid")
EPS = ("0.001", "1e-05")
DELTA = "0.1"
TIMING_OF = {"phi_hat": ("phi_hat",), "bspl3": ("bspl3_s",), "cheb": ("cheb_loop", "cheb_vec"),
             "fourier": ("fourier",), "fourier_per": ("fourier",), "rbf": ("rbf",)}
STYLE = {"phi_hat": dict(color="k", ls="-", marker="o", lw=1.2, zorder=5),
         "B": dict(color="tab:blue", ls="--", marker="s", lw=1.0),
         "bspl3": dict(color="tab:blue", ls="-.", marker="^", lw=1.0)}
GREY = dict(color="0.65", ls=":", lw=0.8, marker=None)
LAB = {"phi_hat": "ours", "B": "B2", "bspl3": "B3", "cheb": "Ch", "fourier": "F", "fourier_per": "Fp",
       "rbf": "RBF"}


def load_rows(path, tag=None):
    rows = []
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if tag is None or r.get("region_addendum") == tag:
            rows.append(r)
    return rows


def _med(v):
    v = sorted(x for x in v if x is not None and math.isfinite(x))
    n = len(v)
    return None if n == 0 else (v[(n - 1) // 2] + v[n // 2]) / 2


def rmse_curves(rows, targets=REPR):
    """{target: {method: [(P, median test rmse over ok seeds)]}}."""
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("status") != "ok" or r.get("target") not in targets or r.get("method") not in METHODS:
            continue
        m = _med([f.get("rmse") for f in r.get("final", []) if f.get("status") == "ok"])
        if m is not None:
            out[r["target"]][r["method"]].append((r["P_budget"], m))
    return {t: {m: sorted(v) for m, v in d.items()} for t, d in out.items()}


def away_curves(rows, targets=REPR, delta=DELTA):
    """{target: {method: [(P, median E_away(delta))]}} via analyse_region12.cell_value (>= 6 ok seeds)."""
    import importlib.util
    p = os.path.join(HERE, "..", "T-ML-12", "scripts", "analyse_region12.py")
    spec = importlib.util.spec_from_file_location("rg_thesis", p)
    rg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rg)
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("status") != "ok" or r.get("target") not in targets or r.get("method") not in METHODS:
            continue
        v = rg.cell_value(r, delta)
        if v is not None:
            out[r["target"]][r["method"]].append((r["P_budget"], v))
    return {t: {m: sorted(v) for m, v in d.items()} for t, d in out.items()}


def best_global(curves_t):
    """Pointwise min over the global bases at each P present for at least one of them."""
    by = defaultdict(list)
    for b in GLOBAL:
        for P, e in curves_t.get(b, []):
            by[P].append(e)
    return sorted((P, min(v)) for P, v in by.items())


def _rcparams():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
                                "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
                                "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
                                "axes.linewidth": 0.6, "lines.markersize": 2.8})
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path, synthetic):
    if synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC DATA - TEST ONLY", ha="center", va="center", fontsize=16,
                 color="red", alpha=0.35, rotation=20)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None, "Producer": None,
                                "Creator": "gen_thesis_figs.py"})


def _xticks(ax):
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())


def _plot_methods(ax, cv, main=("phi_hat",) + LOCAL, grey=GLOBAL):
    for m in grey:
        if m in cv:
            P, e = zip(*cv[m])
            ax.loglog(P, e, **GREY)
    for m in main:
        if m in cv:
            P, e = zip(*cv[m])
            ax.loglog(P, e, label=LAB[m], **STYLE[m])


def params_figure(cv, an, path, synthetic=False):
    """(a),(b) error vs P for REPR targets; (c) rho (best local over ours) per class-C target at both eps."""
    plt = _rcparams()
    tg = [t for t in REPR if t in cv]
    fig, axes = plt.subplots(1, len(tg) + 1, figsize=(6.6, 2.3))
    for ax, t, tl in zip(axes, tg, "ab"):
        _plot_methods(ax, cv[t])
        for e in (1e-3, 1e-5):
            ax.axhline(e, color="0.85", lw=0.5, zorder=0)
        ax.set_xlabel("parameters $P$")
        ax.set_title(f"({tl}) " + t)
        _xticks(ax)
    axes[0].set_ylabel("test RMSE")
    axes[0].plot([], [], label="global bases", **GREY)
    axes[0].legend(frameon=False, loc="lower left")
    bx = axes[-1]
    hb = (an.get("hypotheses_p14") or {}).get("H12-B") or {}
    for e, mk in zip(EPS, ("o", "s")):
        cells = (hb.get(e) or {}).get("cells") or {}
        ts = sorted(cells)
        rho = [cells[t]["rho"] for t in ts]
        ok = [(i, r) for i, r in enumerate(rho) if r is not None and math.isfinite(r) and r > 0]
        if ok:
            bx.semilogy([i for i, _ in ok], [r for _, r in ok], ls="none", marker=mk, color="k",
                        mfc="none" if e == "1e-05" else "k",
                        label={"0.001": r"$\varepsilon=10^{-3}$", "1e-05": r"$\varepsilon=10^{-5}$"}[e])
    bx.axhline(1, color="0.5", lw=0.6)
    bx.set_xlabel("class-C target")
    bx.set_ylabel(r"$\rho$")
    bx.set_xticks([])
    bx.set_title(f"({'abc'[len(tg)]})")
    bx.legend(frameon=False, loc="best")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    _save(fig, path, synthetic)
    plt.close(fig)


def params_tex():
    return (r"\begin{figure}[t]\centering" "\n"
            r"\includegraphics[width=\linewidth]{generated/thesis_params.pdf}" "\n"
            r"\caption{Parameters to a given accuracy against B-spline edges. (a), (b) Test error against the "
            r"number of parameters for two class-C targets (kink, narrow peak); medians over ten seeds; grey: "
            r"global bases (Chebyshev, Fourier, periodic Fourier, RBF). (c) Ratio $\rho$ of the parameter counts "
            r"$P_\varepsilon$ of the better B-spline edge over ours for every class-C target; $\rho>1$ favours "
            r"the minimal-spline edge.}\label{fig:thesis-params}" "\n" r"\end{figure}" "\n")


def load_times(path, threads=1, prec="f64"):
    """{timing_method: {(family, d_in): [(K, fwd_med, fb_med)]}} over valid main-mode records."""
    out = defaultdict(lambda: defaultdict(list))
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("threads") != threads or r.get("prec") != prec or not r.get("valid"):
            continue
        fam = r.get("family") if r["method"] == "phi_hat" else None
        out[r["method"]][(fam, r["d_in"])].append((r["K"], r["fwd_med"], r["fb_med"]))
    return {m: {k: sorted(v) for k, v in d.items()} for m, d in out.items()}


def _interp(pts, K, idx):
    """log-log interpolation of time at K on a measured t(K) curve; None outside the measured range."""
    if not pts:
        return None
    for k, *t in pts:
        if k == K:
            return t[idx - 1]
    lo = [p for p in pts if p[0] < K]
    hi = [p for p in pts if p[0] > K]
    if not lo or not hi:
        return None
    (k0, *t0), (k1, *t1) = lo[-1], hi[0]
    w = (math.log(K) - math.log(k0)) / (math.log(k1) - math.log(k0))
    return math.exp((1 - w) * math.log(t0[idx - 1]) + w * math.log(t1[idx - 1]))


def time_at(times, method, K, d_in, family="T", idx=1):
    """Cost of `method` at K columns per edge (idx 1: forward, 2: forward+backward); Chebyshev = min of
    the recurrence and vectorised implementations, periodic Fourier uses the Fourier timing (as analyse12c)."""
    vals = []
    for tm in TIMING_OF.get(method, ()):
        curves = times.get(tm, {})
        key = (family if method == "phi_hat" else None, d_in)
        if method == "phi_hat" and key not in curves:
            key = next((k for k in sorted(curves, key=str) if k[1] == d_in), key)
        v = _interp(curves.get(key, []), K, idx)
        if v is not None:
            vals.append(v)
    return min(vals) if vals else None


def cost_points(rows, times, k_per_edge, target, dim=1, idx=1):
    """{method: [(median rmse, time per batch)]} along the P sweep of one target (descriptive)."""
    out = defaultdict(list)
    for r in rows:
        m = r.get("method")
        if r.get("status") != "ok" or r.get("target") != target or m not in TIMING_OF:
            continue
        e = _med([f.get("rmse") for f in r.get("final", []) if f.get("status") == "ok"])
        K = k_per_edge(m, r["P_budget"], dim)
        t = time_at(times, m, K, dim, idx=idx) if K else None
        if e is not None and t is not None:
            out[m].append((e, t))
    return {m: sorted(v) for m, v in out.items()}


def cost_figure(pts_fwd, pts_fb, path, target, synthetic=False):
    plt = _rcparams()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharex=True)
    for ax, pts, title in ((axes[0], pts_fwd, "(a) inference"), (axes[1], pts_fb, "(b) training step")):
        for m in ("cheb", "fourier", "fourier_per", "rbf", "bspl3", "phi_hat"):
            if m not in pts:
                continue
            e, t = zip(*pts[m])
            st = STYLE.get(m) or dict(ls=":", marker="x", lw=0.9)
            ax.loglog(e, [x * 1e3 for x in t], label=LAB[m], **st)
        ax.invert_xaxis()
        ax.set_xlabel("achieved test RMSE")
        ax.set_title(title)
    axes[0].set_ylabel("time per batch, ms")
    axes[1].legend(frameon=False, loc="upper left", ncol=2)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    _save(fig, path, synthetic)
    plt.close(fig)


def cost_tex(target):
    return (r"\begin{figure}[t]\centering" "\n"
            r"\includegraphics[width=\linewidth]{generated/thesis_cost.pdf}" "\n"
            r"\caption{Evaluation cost against the achieved accuracy for the class-C target "
            + G.tex_escape(target) + r" as the parameter count grows (layer with one input, batch 4096, "
            r"single-thread CPU, float64; medians of 30 repetitions; accuracy: medians over ten seeds). "
            r"Lower right is better.}\label{fig:thesis-cost}" "\n" r"\end{figure}" "\n")


def local_figure(cv, region, path, synthetic=False):
    """(a),(b) E_away(0.1) vs P: ours, the pointwise best global base, B3 thin; (c) rho per target."""
    plt = _rcparams()
    tg = [t for t in REPR if t in cv]
    fig, axes = plt.subplots(1, len(tg) + 1, figsize=(6.6, 2.3))
    for ax, t, tl in zip(axes, tg, "ab"):
        c = cv[t]
        if "phi_hat" in c:
            P, e = zip(*c["phi_hat"])
            ax.loglog(P, e, label="ours", **STYLE["phi_hat"])
        bg = best_global(c)
        if bg:
            P, e = zip(*bg)
            ax.loglog(P, e, color="tab:red", ls="--", marker="v", lw=1.0, label="best global")
        if "bspl3" in c:
            P, e = zip(*c["bspl3"])
            ax.loglog(P, e, color="tab:blue", ls="-", lw=0.5, label="B3")
        ax.set_xlabel("parameters $P$")
        ax.set_title(f"({tl}) " + t)
        _xticks(ax)
    axes[0].set_ylabel(r"RMSE away from the local feature")
    axes[0].legend(frameon=False, loc="lower left")
    bx = axes[-1]
    cells = (region or {}).get("cells") or {}
    ts = sorted(t for t in cells if cells[t].get("status") == "ok")
    rho = [(i, cells[t]["rho"]) for i, t in enumerate(ts)
           if cells[t].get("rho") is not None and math.isfinite(cells[t]["rho"]) and cells[t]["rho"] > 0]
    if rho:
        bx.semilogy([i for i, _ in rho], [r for _, r in rho], ls="none", marker="o", color="k")
    bx.axhline(1, color="0.5", lw=0.6)
    bx.set_xlabel("class-C target")
    bx.set_ylabel("ratio, best global / ours")
    bx.set_xticks([])
    bx.set_title(f"({'abc'[len(tg)]})")
    fig.tight_layout(pad=0.3, w_pad=0.8)
    _save(fig, path, synthetic)
    plt.close(fig)


def local_tex():
    return (r"\begin{figure}[t]\centering" "\n"
            r"\includegraphics[width=\linewidth]{generated/thesis_local.pdf}" "\n"
            r"\caption{Error away from a kink or a narrow peak ($|t-c|>\Delta$, $\Delta=0.1$). (a), (b) Against the number of "
            r"parameters for two class-C targets: ours, the best global basis at each parameter count, and the "
            r"cubic B-spline edge (thin line); medians over ten seeds. (c) Ratio of the best global "
            r"error over ours at a common parameter count of every class-C target; a ratio above one favours "
            r"the minimal-spline edge. Panels (a), (b): targets c\_hk\_mid (kink) and c\_dp\_mid (narrow peak), target codes as in Table~\ref{tab:local}.}\label{fig:thesis-local}" "\n" r"\end{figure}" "\n")


def _guard(out):
    if os.path.abspath(out) == os.path.abspath(G.DEFAULT_OUT):
        raise SystemExit("--synthetic output must not go to the manuscript generated/ directory")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--l-raw")
    ap.add_argument("--l-analysis")
    ap.add_argument("--times")
    ap.add_argument("--region")
    ap.add_argument("--cost-target", default=REPR[0])
    ap.add_argument("--out", default=G.DEFAULT_OUT)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    if a.synthetic:
        _guard(a.out)
    os.makedirs(a.out, exist_ok=True)
    written = []
    rows = load_rows(a.l_raw) if a.l_raw else []
    if rows and a.l_analysis:
        cv = rmse_curves(rows)
        if cv:
            params_figure(cv, json.load(open(a.l_analysis)), os.path.join(a.out, "thesis_params.pdf"), a.synthetic)
            written.append(G.write(a.out, "thesis_params.tex", params_tex(), __file__))
    if rows and a.times:
        from minimal_kan.bench.grant_bench import modeL12_cfg as C
        times = load_times(a.times)
        fwd = cost_points(rows, times, C.K_for_budget, a.cost_target, idx=1)
        fb = cost_points(rows, times, C.K_for_budget, a.cost_target, idx=2)
        if fwd or fb:
            cost_figure(fwd, fb, os.path.join(a.out, "thesis_cost.pdf"), a.cost_target, a.synthetic)
            written.append(G.write(a.out, "thesis_cost.tex", cost_tex(a.cost_target), __file__))
    if a.l_raw and a.region:
        rrows = load_rows(a.l_raw, tag="T-ML-12L-p1")
        cv = away_curves(rrows)
        if cv:
            local_figure(cv, json.load(open(a.region)), os.path.join(a.out, "thesis_local.pdf"), a.synthetic)
            written.append(G.write(a.out, "thesis_local.tex", local_tex(), __file__))
    for w in written:
        print("wrote", w)
    return written


if __name__ == "__main__":
    main()
