#!/usr/bin/env python3
"""T-ML-11 analysis (frozen protocol T-ML-11.md r4, -p2, -p3, -p5, -p6).

Modes
  --mode gates  : pilot gates only (P-4): NaN/divergence share, seed patch
                  (spread over seeds > 0), equal test windows per cell,
                  lag-domain clip shares (printed), time -> full-run budget
                  vs threshold 95 CPU-h / stop 143 (T-ML-11-p6), TimeKAN
                  admission (T-ML-11-p5), length check with lradj=cosine
                  (10 vs 20 epochs, > 1 % lower median MSE_val -> supp block).
                  No MSE comparison between methods is printed.
  --mode full   : declared outcomes: primary A vs B, A vs C (two-sided sign
                  test over the 8 cells, Holm over 2 -> a win needs 8/8);
                  secondary A vs D and A vs each baseline (uncorrected,
                  'secondary observation'); pre-written wordings of -p2;
                  MSE/MAE tables (TSLib convention: median over seeds, 3 dp)
                  and a 'reported' column kept separate.
Only rows with returncode 0, tag == --tag and lradj == type1 enter the main
analysis; cosine rows enter only the length check.
"""
import argparse
import json
import os
import statistics as st
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stats11 as S  # noqa: E402

DATASETS = ("ETTh1", "ETTm1")
HORIZONS = (96, 192, 336, 720)
CELLS = [(d, h) for d in DATASETS for h in HORIZONS]
ARMS = ("A", "B", "C", "D")
BASES = ("DLinear", "PatchTST", "iTransformer", "TimeKAN")
TEST_WINDOWS = {("ETTh1", 96): 2785, ("ETTm1", 720): 10801}  # T-ML-11-p5
BUDGET, STOP = 95.0, 143.0  # CPU-h, T-ML-11-p6
FULL_SEEDS = tuple(range(1, 11))  # T-ML-11-p6, M6
# T-ML-11-p7: PatchTST on ETTm1 with seeds 1-3 (compute); descriptive only, no test.
REDUCED_SEEDS = {("ETTm1", "PatchTST"): (1, 2, 3)}


def expected_seeds(dataset, method):
    return REDUCED_SEEDS.get((dataset, method), FULL_SEEDS)

# Published numbers, context only (skeleton §6.3; 'as reported in [TimeKAN]';
# MoK/WavKAN from Han et al. 2024, Tab. 2). Averages over H on ETTh1.
# Published PatchTST on ETTm1, window 96, MSE/MAE per H (T-ML-11-p7; context only, never compared):
# Nie et al. 2023 (arXiv:2211.14730v2) Table 9, supervised PatchTST/42, ETTm1 block, column L = 96
#   (header "96(48)"); NOT the L = 336 column, which equals Table 3 (corrected 2026-10-22);
# Liu et al. 2024 (iTransformer, arXiv:2310.06625v4) Table 10, input length 96, PatchTST column.
REPORTED_PATCHTST_ETTM1 = {
    "Nie2023-Tab9-L96": {96: (0.321, 0.360), 192: (0.362, 0.384), 336: (0.392, 0.402), 720: (0.450, 0.435)},
    "Liu2024-Tab10": {96: (0.329, 0.367), 192: (0.367, 0.385), 336: (0.399, 0.410), 720: (0.454, 0.439)},
}
REPORTED_ETTH1_AVG = {
    "TimeKAN": (0.417, 0.427), "DLinear": (0.461, 0.457),
    "PatchTST": (0.516, 0.484), "iTransformer": (0.454, 0.447),
    "MoK": (0.433, 0.431), "WavKAN": (0.444, 0.435),
}

WORDING = {  # T-ML-11-p2, verbatim (Russian, section 6 of the paper)
    ("win", "win"): "календарные рёбра, согласованные с суточным/недельным циклом, снижают MSE на X при равном бюджете",
    ("win", "other"): "при календарном входе T-ребро лучше B-ребра на X; снижение MSE от календаря в этом протоколе не установлено",
    ("eqne", "win"): "календарный вход снижает MSE на X; преимущество согласованного ребра над B-ребром не установлено",
    ("eqne", "eqne"): "согласованные календарные рёбра дают X при равном бюджете; механизм, при котором согласование окупается, показан на синтетических целях (§7)",
    ("loss", "any"): "T-ребро уступает B-ребру на X; C4 сужается до отрицательного результата в одинаковых условиях",
}
WORDING_AD = ("T-ребро с периодом цикла содержит фурье-признаки календаря как частный случай; выигрыш от "
              "календаря — свойство согласования пространства ребра с периодичностью данных, что и "
              "предсказывает закон C2; преимущество T-ребра — единая параметризация с обучаемой формой без "
              "ручного выбора признаков")


def load(path, tag):
    rows = []
    if not os.path.exists(path):
        return rows
    for ln in open(path):
        ln = ln.strip()
        if not ln:
            continue
        r = json.loads(ln)
        if r.get("tag", tag) == tag:
            rows.append(r)
    return rows


def ok(r):
    return r.get("returncode") == 0 and r.get("mse") is not None and not r.get("nan")


def cell_medians(rows, metric="mse", lradj="type1", epochs=10):
    """{(dataset, H, method): median over seeds}, plus seed counts."""
    acc = defaultdict(list)
    for r in rows:
        if ok(r) and r.get("lradj") == lradj and r.get("epochs") == epochs:
            acc[(r["dataset"], r["horizon"], r["method"])].append(r[metric])
    return ({k: st.median(v) for k, v in acc.items()},
            {k: len(v) for k, v in acc.items()})


def word_key(o):
    return {"win": "win", "loss": "loss"}.get(o, "eqne")


def wording(oAB, oAC):
    if oAB == "loss":
        return WORDING[("loss", "any")]
    kb, kc = word_key(oAB), word_key(oAC)
    if kb == "win":
        return WORDING[("win", "win" if kc == "win" else "other")]
    return WORDING[("eqne", "win" if kc == "win" else "eqne")]


def gates(rows, cpu_h_measured=None, n_full_runs=None):
    out = {}
    main = [r for r in rows if r.get("lradj") == "type1"]
    n = len(main)
    bad = [r for r in main if r.get("returncode") != 0 or r.get("nan")]
    out["nan_or_failed_share"] = (len(bad) / n) if n else None
    out["gate_nan"] = (len(bad) / n <= 0.10) if n else None
    # seed patch: spread over seeds > 0 for every (cell, method) with >= 2 seeds
    by = defaultdict(list)
    for r in main:
        if ok(r):
            by[(r["dataset"], r["horizon"], r["method"])].append(r["mse"])
    spread = {f"{k[0]}|{k[1]}|{k[2]}": (max(v) - min(v)) for k, v in by.items() if len(v) >= 2}
    out["seed_spread_zero"] = sorted(k for k, s in spread.items() if s == 0)
    out["gate_seed"] = not out["seed_spread_zero"] if spread else None
    # equal test windows per cell
    win = defaultdict(set)
    for r in main:
        if ok(r) and r.get("n_test") is not None:
            win[(r["dataset"], r["horizon"])].add((r["method"], r["n_test"]))
    mism = {}
    for c, s in win.items():
        vals = {nt for _, nt in s}
        exp = TEST_WINDOWS.get(c)
        if len(vals) > 1 or (exp is not None and vals != {exp}):
            mism[f"{c[0]}|{c[1]}"] = sorted(s)
    out["test_window_mismatch"] = mism
    out["gate_windows"] = not mism
    # TimeKAN admission (T-ML-11-p5): smoke passes and windows match
    tk = [r for r in main if r.get("method") == "TimeKAN"]
    out["timekan_admitted"] = bool(tk) and all(ok(r) for r in tk) and all(
        r.get("n_test") == TEST_WINDOWS.get((r["dataset"], r["horizon"]), r.get("n_test")) for r in tk)
    # time -> budget
    if cpu_h_measured is not None:
        out["budget_cpu_h"] = cpu_h_measured
        out["gate_budget"] = cpu_h_measured <= 1.5 * BUDGET
        out["over_stop"] = cpu_h_measured > STOP
    # length check (cosine, 10 vs 20 epochs): > 1 % lower median MSE_val at 20 in any cell -> supp
    v10, v20 = defaultdict(list), defaultdict(list)
    for r in rows:
        if r.get("lradj") == "cosine" and ok(r) and r.get("vali_min") is not None:
            (v10 if r["epochs"] == 10 else v20)[(r["dataset"], r["horizon"], r["method"])].append(r["vali_min"])
    trig = []
    for k in v10:
        if k in v20:
            a, b = st.median(v10[k]), st.median(v20[k])
            if b < a * 0.99:
                trig.append(f"{k[0]}|{k[1]}|{k[2]}")
    out["length_check_triggers_supp"] = sorted(trig)
    out["supp_block"] = bool(trig)
    return out


def full(rows):
    med, cnt = cell_medians(rows, "mse")
    mae, _ = cell_medians(rows, "mae")
    missing = [(d, h, m) for (d, h) in CELLS for m in ARMS if (d, h, m) not in med]
    res = {"missing_arm_cells": missing, "seeds_per_cell": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in cnt.items()}}
    seeds_short = [k for k, v in cnt.items() if v < len(expected_seeds(k[0], k[2])) and k[2] in ARMS + BASES]
    res["cells_with_fewer_seeds_than_expected"] = sorted(f"{k[0]}|{k[1]}|{k[2]}" for k in seeds_short)
    have = [c for c in CELLS if all((c[0], c[1], m) in med for m in ("A", "B", "C"))]
    res["n_cells_primary"] = len(have)

    def r_of(rival):
        cs = [c for c in have if (c[0], c[1], rival) in med]
        return cs, [med[(c[0], c[1], rival)] / med[(c[0], c[1], "A")] for c in cs]
    _, rAB = r_of("B")
    _, rAC = r_of("C")
    if have:
        oAB, oAC = S.compare_primary(rAB, rAC)
        res["A_vs_B"], res["A_vs_C"] = oAB, oAC
        res["wording_primary"] = wording(oAB["outcome"], oAC["outcome"])
        res["X_vs_B"] = S.rel_change([med[(c[0], c[1], "B")] for c in have], [med[(c[0], c[1], "A")] for c in have])
        res["X_vs_C"] = S.rel_change([med[(c[0], c[1], "C")] for c in have], [med[(c[0], c[1], "A")] for c in have])
        res["holm_note"] = ("8 cells, Holm over 2: the first threshold 0.025 needs 8/8 signs (p = 0.0078); "
                            "at 7/8 the outcome is 'not established' (T-ML-11-p3, risk 7)")
    sec = {}
    for rival in ("D",) + BASES:
        cs, r = r_of(rival)
        if rival in {m for (_, m) in REDUCED_SEEDS}:
            # T-ML-11-p7 (closure M2): a method with reduced seeds on any dataset enters no test at
            # all, not even on its full-seed cells; descriptive summary over all its cells instead.
            if cs:
                res.setdefault("descriptive_reduced_seeds", {})[rival] = descriptive(rows, rival, cs, r)
            continue
        if cs:
            o = S.compare_secondary(r)
            o["cells"] = [f"{c[0]}|{c[1]}" for c in cs]
            sec[rival] = o
    res["secondary"] = sec
    if "D" in sec and sec["D"]["outcome"] in ("equivalence", "not established"):
        res["wording_AD"] = WORDING_AD
    elif "D" in sec and sec["D"]["outcome"] == "loss":
        res["wording_AD"] = "A хуже D — печатается как есть"
    res["no_sota_claim"] = True
    return res, med, mae


def descriptive(rows, rival, cs, ratios):
    """Per cell: median MSE of rival with spread (min, max over seeds, rule 4), seeds used, ratio rival/A."""
    out = {}
    for c, q in zip(cs, ratios):
        v = sorted(r["mse"] for r in rows if ok(r) and r.get("lradj") == "type1" and r.get("epochs") == 10
                   and (r["dataset"], r["horizon"], r["method"]) == (c[0], c[1], rival))
        out[f"{c[0]}|{c[1]}"] = {"median_mse": st.median(v) if v else None,
                                 "spread_mse": [v[0], v[-1]] if v else None,
                                 "n_seeds": len(v), "ratio_to_A": q}
    return out


def latex_table(med, mae, methods, label, caption, reported=None):
    """PAA-style table: rows = dataset x H, columns = methods, MSE / MAE (TSLib convention).
    reported: optional {(dataset, H): (mse, mae)} printed in a separate last column 'reported'."""
    cols = "l r " + " ".join("cc" for _ in methods) + (" cc" if reported is not None else "")
    head = " & ".join(r"\multicolumn{2}{c}{%s}" % m for m in methods)
    sub = " & ".join("MSE & MAE" for _ in methods)
    if reported is not None:
        head += r" & \multicolumn{2}{c}{reported}"
        sub += " & MSE & MAE"
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{%s}" % caption, r"\label{%s}" % label,
             r"\small", r"\begin{tabular}{%s}" % cols, r"\toprule", r"Data & $H$ & " + head + r" \\",
             r" & & " + sub + r" \\", r"\midrule"]
    for d in DATASETS:
        for h in HORIZONS:
            cells = []
            for m in methods:
                a, b = med.get((d, h, m)), mae.get((d, h, m))
                cells += ["--" if a is None else f"{a:.3f}", "--" if b is None else f"{b:.3f}"]
            if reported is not None:
                rp = reported.get((d, h))
                cells += ["--", "--"] if rp is None else [f"{rp[0]:.3f}", f"{rp[1]:.3f}"]
            lines.append(f"{d} & {h} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if d != DATASETS[-1] else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def reported_column():
    """Reported column of tab:signals-bases: PatchTST on ETTm1, Nie et al. 2023, Table 9, L = 96."""
    return {("ETTm1", h): v for h, v in REPORTED_PATCHTST_ETTM1["Nie2023-Tab9-L96"].items()}


def latex_reported():
    lines = [r"\begin{tabular}{lcc}", r"\toprule", r"Method & MSE & MAE \\", r"\midrule"]
    for m, (a, b) in REPORTED_ETTH1_AVG.items():
        lines.append(f"{m} & {a:.3f} & {b:.3f} " + r"\\")
    lines += [r"\midrule", r"\multicolumn{3}{l}{PatchTST, ETTm1, window 96, reported} \\"]
    for src, per_h in REPORTED_PATCHTST_ETTM1.items():
        for h in HORIZONS:
            a, b = per_h[h]
            lines.append(f"{src}, $H={h}$ & {a:.3f} & {b:.3f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("gates", "full"), required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--cpu-h", type=float, default=None, help="full-run CPU-h estimate from pilot timings")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    tag = a.tag or ("pilot" if a.mode == "gates" else "full")
    rows = load(os.path.join(HERE, "raw", f"{tag}.jsonl"), tag)
    outdir = a.out or os.path.join(HERE, "raw")
    if a.mode == "gates":
        g = gates(rows, a.cpu_h)
        json.dump(g, open(os.path.join(outdir, f"{tag}-gates.json"), "w"), indent=1, ensure_ascii=False)
        print(json.dumps(g, indent=1, ensure_ascii=False))
        return 0
    res, med, mae = full(rows)
    json.dump(res, open(os.path.join(outdir, f"{tag}-analysis.json"), "w"), indent=1, ensure_ascii=False, default=str)
    tdir = os.path.join(HERE, "tables")
    os.makedirs(tdir, exist_ok=True)
    open(os.path.join(tdir, "tab_tml11_arms.tex"), "w").write(latex_table(
        med, mae, ARMS, "tab:signals-arms",
        "ETTh1 and ETTm1, window 96: median over seeds 1--10 of MSE and MAE of the calendar arms."))
    open(os.path.join(tdir, "tab_tml11_bases.tex"), "w").write(latex_table(
        med, mae, ("A",) + BASES, "tab:signals-bases",
        ("ETTh1 and ETTm1: arm A and the baselines rerun under the same conditions (no SOTA claim). "
         "PatchTST on ETTm1: 3 seeds (1--3) due to compute cost on CPU, descriptive only; published "
         "numbers are in the reported column (Nie et al. 2023, Table 9, $L=96$; Liu et al. 2024, Table 10 "
         "in tab_tml11_reported)."), reported=reported_column()))
    open(os.path.join(tdir, "tab_tml11_reported.tex"), "w").write(latex_reported())
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
