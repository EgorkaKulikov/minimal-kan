"""T-ML-6 analysis (protocol r3 + p5 + p6; common outcome rule README-p4 'Правило исходов').

Part D only computes what the protocol declares:
  cell = (target, n), value = median over seeds 1-5 of e' (report point: min-train-loss checkpoint, П-A);
  r = e'_B / e'_T  (> 1 favours T).
  H6(a) f in V_phi (f_T, f_H, f_EP, f_ET): e' of the own family = verification (rule 20), not in any test.
  H6(b) 6 detuned targets x 4 n = 24 cells, phi = T (gamma = 3) vs B: two-sided sign test p < 0.05.
  H6(c) runge, mixed (8 cells), T vs B: equivalence = median r and its >= 95 % sign CI inside [0.8, 1.25];
        'confirmed' is not used.
Outcomes: win / loss (sign test, p < 0.05), equivalence (as above), otherwise 'difference not established'.
Descriptive only: LSQ ceiling (full-lsq.json), noise floor, controls (Chebyshev, cubic B).
No new hypotheses, no re-selection.

Usage: python analyse_tml6.py [--raw raw] [--out raw/analysis.json] [--tex-dir tables]
"""
import argparse
import json
import math
import os
import statistics
from collections import defaultdict

DETUNED = ["f_T-0.35", "f_T-0.20", "f_T-0.05", "f_T+0.05", "f_T+0.20", "f_T+0.35"]
INSPACE = {"f_T": "T", "f_H": "H", "f_EP": "EP", "f_ET": "ET"}
EQUIV = ["runge", "mixed"]
NS = [5, 10, 20, 40]
VARIANTS = ["B", "T", "H", "EP", "ET", "cheb", "cubicB"]
BAND = (0.8, 1.25)


def binom_two_sided(k, n):
    """Exact two-sided sign test p-value for k successes of n (p = 1/2)."""
    if n == 0:
        return 1.0
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def sign_ci_median(xs, level=0.95):
    """Distribution-free CI for the median by order statistics (sign method); coverage >= level."""
    xs = sorted(xs)
    n = len(xs)
    for k in range(n // 2, -1, -1):
        cov = 1 - 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
        if cov >= level:
            return (xs[k], xs[n - 1 - k], cov)
    return (xs[0], xs[-1], 1 - 2 / 2 ** n)


def load(raw):
    rows = [json.loads(l) for l in open(os.path.join(raw, "full.jsonl"))]
    cells = defaultdict(list)
    bad = 0
    for r in rows:
        if r.get("error") or not r.get("result") or r["result"].get("diverged"):
            bad += 1
            continue
        j = r["job"]
        cells[(j["target"], j["variant"], j["n"])].append(r["result"]["e_prime"])
    return rows, cells, bad


def med(cells, tg, v, n):
    vals = cells.get((tg, v, n), [])
    return statistics.median(vals) if vals else None


def outcome(rs):
    """Common outcome rule on per-cell ratios r (> 1 favours ours)."""
    k_win = sum(1 for r in rs if r > 1)
    k_loss = sum(1 for r in rs if r < 1)
    n = k_win + k_loss
    p = binom_two_sided(k_win, n)
    lo, hi, cov = sign_ci_median(rs)
    m = statistics.median(rs)
    if p < 0.05 and k_win > k_loss:
        res = "win"
    elif p < 0.05 and k_loss > k_win:
        res = "loss"
    elif BAND[0] <= lo and hi <= BAND[1]:
        res = "equivalence"
    else:
        res = "difference not established"
    return {"n_cells": len(rs), "k_win": k_win, "k_loss": k_loss, "ties": len(rs) - n, "p_sign": p,
            "median_r": m, "ci": [lo, hi], "ci_coverage": cov, "outcome": res}


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--raw", default=os.path.join(here, "raw"))
    ap.add_argument("--out", default=os.path.join(here, "raw", "analysis.json"))
    ap.add_argument("--tex-dir", default=os.path.join(here, "tables"))
    a = ap.parse_args()
    rows, cells, bad = load(a.raw)
    lsq = json.load(open(os.path.join(a.raw, "full-lsq.json")))
    S = json.load(open(os.path.join(a.raw, "full-S.json")))
    meta = json.load(open(os.path.join(a.raw, "full-meta.json")))

    hb_cells = []
    for tg in DETUNED:
        for n in NS:
            eb, et = med(cells, tg, "B", n), med(cells, tg, "T", n)
            hb_cells.append({"target": tg, "n": n, "eB": eb, "eT": et, "r": eb / et,
                             "lsq_eB": lsq["lsq"][f"{tg}|B|{n}"]["e_prime"],
                             "lsq_eT": lsq["lsq"][f"{tg}|T|{n}"]["e_prime"],
                             "cheb": med(cells, tg, "cheb", n), "cubicB": med(cells, tg, "cubicB", n)})
    hb = outcome([c["r"] for c in hb_cells])
    hc_cells = []
    for tg in EQUIV:
        for n in NS:
            eb, et = med(cells, tg, "B", n), med(cells, tg, "T", n)
            hc_cells.append({"target": tg, "n": n, "eB": eb, "eT": et, "r": eb / et,
                             "cheb": med(cells, tg, "cheb", n), "cubicB": med(cells, tg, "cubicB", n)})
    hc = outcome([c["r"] for c in hc_cells])
    ha = []
    for tg, fam in INSPACE.items():
        for n in NS:
            ha.append({"target": tg, "family": fam, "n": n, "e_own_trained": med(cells, tg, fam, n),
                       "e_own_lsq": lsq["lsq"][f"{tg}|{fam}|{n}"]["e_prime"],
                       "e_B_trained": med(cells, tg, "B", n)})
    table_all = {f"{tg}|{v}|{n}": med(cells, tg, v, n)
                 for tg in DETUNED + list(INSPACE) + EQUIV for v in VARIANTS for n in NS}
    gap = [{"target": c["target"], "n": c["n"], "B": c["eB"] / c["lsq_eB"], "T": c["eT"] / c["lsq_eT"]}
           for c in hb_cells]
    out = {"protocol": meta.get("protocol"), "provenance": meta.get("provenance"),
           "n_rows": len(rows), "n_bad": bad, "part_S_pass": S["S_pass"], "gate_dt_pass": S["gate_pass"],
           "max_formula_vs_mpmath": max(r["formula_vs_mp"] for r in S["part_S"]),
           "noise_floor": lsq["noise_floor"], "noise_floor_by_target": lsq["noise_floor_by_target"],
           "H6b": hb, "H6b_cells": hb_cells, "H6c": hc, "H6c_cells": hc_cells, "H6a": ha,
           "train_over_lsq_H6b": gap, "medians_all": table_all}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    write_tex(out, a.tex_dir)
    print(json.dumps({"H6b": hb, "H6c": hc, "n_bad": bad, "S": S["S_pass"], "gate": S["gate_pass"]}, indent=1))


def fmt(x):
    if x is None:
        return "--"
    if x == 0:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    return f"${x / 10 ** e:.1f}\\cdot10^{{{e}}}$"


def lab(tg):
    if tg.startswith("f_T") and len(tg) > 3:
        d = float(tg[3:])
        return f"$\\delta={'+' if d > 0 else '-'}{abs(d) * 100:.0f}\\,\\%$"
    return tg


def write_tex(out, d):
    os.makedirs(d, exist_ok=True)
    hdr = "% generated by analyse_tml6.py from raw/full.jsonl (medians over seeds 1-5, min-train-loss checkpoint)"
    lines = [hdr, "\\begin{tabular}{lrrrrrr}", "\\hline",
             "Target & $n$ & $e'_{B}$ & $e'_{T}$ & $r=e'_B/e'_T$ & Cheb. & cubic B \\\\", "\\hline"]
    for c in out["H6b_cells"]:
        lines.append(f"{lab(c['target'])} & {c['n']} & {fmt(c['eB'])} & {fmt(c['eT'])} & {c['r']:.2f} & "
                     f"{fmt(c['cheb'])} & {fmt(c['cubicB'])} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    open(os.path.join(d, "tab_tml6_H6b.tex"), "w").write("\n".join(lines) + "\n")
    lines = [hdr, "\\begin{tabular}{lrrrrrr}", "\\hline",
             "Target & $n$ & $e'_{B}$ & $e'_{T}$ & $r$ & Cheb. & cubic B \\\\", "\\hline"]
    for c in out["H6c_cells"]:
        lines.append(f"{c['target']} & {c['n']} & {fmt(c['eB'])} & {fmt(c['eT'])} & {c['r']:.2f} & "
                     f"{fmt(c['cheb'])} & {fmt(c['cubicB'])} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    open(os.path.join(d, "tab_tml6_H6c.tex"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
