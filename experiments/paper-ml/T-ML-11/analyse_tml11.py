#!/usr/bin/env python3
"""T-ML-11 analysis (frozen protocol T-ML-11.md r4, -p2, -p3, -p5, -p6; -p8 with section p8d).

Modes
  --mode gates  : pilot gates only (P-4): NaN/divergence share, seed patch
                  (spread over seeds > 0), equal test windows per cell,
                  lag-domain clip shares (printed), time -> full-run budget
                  vs threshold 95 CPU-h / stop 143 (T-ML-11-p6), TimeKAN
                  admission (T-ML-11-p5), length check with lradj=cosine
                  (10 vs 20 epochs, > 1 % lower median MSE_val -> supp block).
                  No MSE comparison between methods is printed.
  --mode full   : (T-ML-11-p8, p8d) completeness check first (exactly seeds 1-10 per
                  cell x method with rc 0, equal test windows); if incomplete -> exit 2,
                  no outcome. Then: primary A vs B, A vs C (two-sided sign test over the
                  8 cells, Holm over 2 -> a win needs 8/8); secondary A vs D and A vs DLinear
                  (uncorrected, 'secondary observation'); pre-written wordings of -p2;
                  PatchTST, iTransformer, TimeKAN only as reported (p8d), A vs reported
                  descriptive (no test); median (IQR) over seeds; supplementary:
                  ETTh1 x H96 rerun of iTransformer/TimeKAN next to reported (no test),
                  supp block (cosine, 20 epochs): medians (IQR) and the sign A vs B (p2).
Only rows with returncode 0, tag == --tag enter; main analysis uses lradj type1 / 10 epochs.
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
OUR_BASES = ("DLinear",)  # T-ML-11-p8d: the only baseline rerun under the same conditions
BASES = ("DLinear", "PatchTST", "iTransformer", "TimeKAN")  # kept for gates() (pilot)
RERUN_H96 = ("iTransformer", "TimeKAN")  # p8d: ETTh1 x H96 rerun, supplementary only
TEST_WINDOWS = {("ETTh1", 96): 2785, ("ETTm1", 720): 10801}  # T-ML-11-p5
BUDGET, STOP = 95.0, 143.0  # CPU-h, T-ML-11-p6
FULL_SEEDS = tuple(range(1, 11))  # T-ML-11-p6, M6
SUPP = dict(lradj="cosine", epochs=20, datasets=("ETTh1",))  # p2 / p6 conditional supp block

# Published numbers, window 96, MSE/MAE per cell: T-ML-11-p8, section "Опубликованные числа",
# copied verbatim (rows ETTh1/ETTm1 x H). Context only, never tested (p8d).
SOURCES = {
    "N": "Nie et al. 2023, PatchTST, arXiv:2211.14730v2, Table 9 (supervised PatchTST/42, column L = 96)",
    "L": "Liu et al. 2024, iTransformer, arXiv:2310.06625v4, Table 10 (input length 96)",
    "H": "Huang et al. 2025, TimeKAN, arXiv:2502.06910v2, Table 1 (input length 96)",
}
_REP_ROWS = {  # (dataset, H): PatchTST[N], PatchTST[L], PatchTST[H], iTransformer[L], TimeKAN[H], DLinear[L], DLinear[H]
    ("ETTh1", 96): ((0.393, 0.408), (0.414, 0.419), (0.460, 0.447), (0.386, 0.405), (0.367, 0.395), (0.386, 0.400), (0.397, 0.412)),
    ("ETTh1", 192): ((0.445, 0.434), (0.460, 0.445), (0.512, 0.477), (0.441, 0.436), (0.414, 0.420), (0.437, 0.432), (0.446, 0.441)),
    ("ETTh1", 336): ((0.484, 0.451), (0.501, 0.466), (0.546, 0.496), (0.487, 0.458), (0.445, 0.434), (0.481, 0.459), (0.489, 0.467)),
    ("ETTh1", 720): ((0.480, 0.471), (0.500, 0.488), (0.544, 0.517), (0.503, 0.491), (0.444, 0.459), (0.519, 0.516), (0.513, 0.510)),
    ("ETTm1", 96): ((0.321, 0.360), (0.329, 0.367), (0.352, 0.374), (0.334, 0.368), (0.322, 0.361), (0.345, 0.372), (0.346, 0.374)),
    ("ETTm1", 192): ((0.362, 0.384), (0.367, 0.385), (0.390, 0.393), (0.377, 0.391), (0.357, 0.383), (0.380, 0.389), (0.382, 0.391)),
    ("ETTm1", 336): ((0.392, 0.402), (0.399, 0.410), (0.421, 0.414), (0.426, 0.420), (0.382, 0.401), (0.413, 0.413), (0.415, 0.415)),
    ("ETTm1", 720): ((0.450, 0.435), (0.454, 0.439), (0.462, 0.449), (0.491, 0.459), (0.445, 0.435), (0.474, 0.453), (0.473, 0.451)),
}
REP_COLS = (("PatchTST", "N"), ("PatchTST", "L"), ("PatchTST", "H"), ("iTransformer", "L"),
            ("TimeKAN", "H"), ("DLinear", "L"), ("DLinear", "H"))
# REPORTED[(method, source)][(dataset, H)] = (mse, mae)
REPORTED = {mc: {c: v[i] for c, v in _REP_ROWS.items()} for i, mc in enumerate(REP_COLS)}
REP_MAIN = (("PatchTST", "N"), ("PatchTST", "L"), ("iTransformer", "L"), ("TimeKAN", "H"),
            ("DLinear", "L"), ("DLinear", "H"))  # p8: PatchTST[H] only in supplementary
WORDING = {  # T-ML-11-p2, verbatim (Russian, section 6 of the paper)
    ("win", "win"): "календарные рёбра, согласованные с суточным/недельным циклом, снижают MSE на X при равном бюджете",
    ("win", "other"): "при календарном входе T-ребро лучше B-ребра на X; снижение MSE от календаря в этом протоколе не установлено",
    ("eqne", "win"): "календарный вход снижает MSE на X; преимущество согласованного ребра над B-ребром не установлено",
    ("eqne", "eqne"): "согласованные календарные рёбра дают X при равном бюджете; механизм, при котором согласование окупается, показан на синтетических целях (§7)",
    ("loss", "any"): "T-ребро уступает B-ребру на X; C4 сужается до отрицательного результата в одинаковых условиях",
    ("eqne", "loss"): (  # T-ML-11-p9 (added after outcomes were known; disclosed there), English, frozen
        "In this protocol the calendar input does not reduce the error: the arm without calendar inputs is more "
        "accurate by X in all 8 cells. Trigonometric and B-spline edges on the calendar inputs are equivalent here, "
        "since for the chosen grid (n = 5 intervals on [−0.5, 0.5], γh ≤ 1.2) their bases nearly coincide "
        "(max |T − B| = 0.024)."),
}
SUPP_SCHEDULE_P9 = (  # T-ML-11-p9, supplementary, English, frozen
    "The models were trained with the standard TSLib schedule (type1, 10 epochs), under which the KAN arms do "
    "not reach early stopping on ETTh1; with a cosine schedule and 20 epochs the directions of the comparisons "
    "are the same (Table S…).")
CAVEAT_P9 = {  # T-ML-11-p9, secondary comparisons: do not rely on them in the text
    "D": "secondary observation; not used in conclusions: the calendar of arm D enters through nn.Linear with "
         "PyTorch default initialization, about 5x the initial scale of the edges of A (validation M4, rule 13)",
    "DLinear": "secondary observation; the absolute level of the KAN arms reflects undertraining under type1, "
               "10 epochs (validation M3); our DLinear converges",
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


OUTCOMES = ("win", "loss", "equivalence", "not established")
# Exhaustive map (p2 table + p9 row): every (A vs B, A vs C) outcome pair -> a declared wording key.
# A pair without a declared row raises (no silent substitution; T-ML-11-p9, validation M1).
WORDING_KEY = {}
for _b in OUTCOMES:
    for _c in OUTCOMES:
        if _b == "loss":
            WORDING_KEY[(_b, _c)] = ("loss", "any")
        elif _b == "win":
            WORDING_KEY[(_b, _c)] = ("win", "win" if _c == "win" else "other")
        elif _c == "win":
            WORDING_KEY[(_b, _c)] = ("eqne", "win")
        elif _c == "loss":
            WORDING_KEY[(_b, _c)] = ("eqne", "loss")  # p9
        else:
            WORDING_KEY[(_b, _c)] = ("eqne", "eqne")


class UndeclaredOutcome(ValueError):
    pass


def wording(oAB, oAC):
    key = WORDING_KEY.get((oAB, oAC))
    if key is None or key not in WORDING:
        raise UndeclaredOutcome(f"no declared wording for A vs B = {oAB!r}, A vs C = {oAC!r} (T-ML-11-p2/p9)")
    return WORDING[key]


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



def quartiles(v):
    """(q1, median, q3), linear interpolation (same rule as stats11.rel_change)."""
    x = sorted(v)
    n = len(x)

    def q(t):
        pos = t * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        return x[lo] + (x[hi] - x[lo]) * (pos - lo)
    return q(0.25), st.median(x), q(0.75)


def seed_values(rows, lradj, epochs, metric="mse"):
    """{(dataset, H, method): {seed: value}} over ok rows of one schedule."""
    acc = defaultdict(dict)
    for r in rows:
        if ok(r) and r.get("lradj") == lradj and r.get("epochs") == epochs:
            acc[(r["dataset"], r["horizon"], r["method"])][r["seed"]] = r[metric]
    return acc


def required_keys():
    """(schedule, dataset, H, method) that the p8d analysis needs, each with seeds 1-10."""
    req = [("type1", d, h, m) for (d, h) in CELLS for m in ARMS + OUR_BASES]
    req += [("supp", d, h, m) for d in SUPP["datasets"] for h in HORIZONS for m in ARMS]
    req += [("type1", "ETTh1", 96, m) for m in RERUN_H96]
    return req


def completeness(rows):
    """Problems that forbid any outcome (p8d task): seeds != 1-10, duplicate ok rows, failed-only
    seeds, unequal test windows. Returns a list of strings (empty = complete)."""
    sched = {"type1": ("type1", 10), "supp": (SUPP["lradj"], SUPP["epochs"])}
    seen = defaultdict(lambda: defaultdict(int))
    failed = defaultdict(set)
    for r in rows:
        for name, (lr, ep) in sched.items():
            if r.get("lradj") == lr and r.get("epochs") == ep:
                k = (name, r["dataset"], r["horizon"], r["method"])
                if ok(r):
                    seen[k][r["seed"]] += 1
                else:
                    failed[k].add(r["seed"])
    probs = []
    for k in required_keys():
        s = seen.get(k, {})
        if set(s) != set(FULL_SEEDS):
            miss = sorted(set(FULL_SEEDS) - set(s))
            extra = sorted(set(s) - set(FULL_SEEDS))
            probs.append(f"{'|'.join(map(str, k))}: seeds missing {miss} extra {extra} failed {sorted(failed.get(k, ()))}")
        dup = sorted(x for x, c in s.items() if c > 1)
        if dup:
            probs.append(f"{'|'.join(map(str, k))}: duplicate ok rows for seeds {dup}")
    win = defaultdict(set)
    for r in rows:
        if ok(r) and r.get("n_test") is not None:
            win[(r["dataset"], r["horizon"])].add(r["n_test"])
    for c, vals in sorted(win.items()):
        exp = TEST_WINDOWS.get(c)
        if len(vals) > 1 or (exp is not None and vals != {exp}):
            probs.append(f"{c[0]}|{c[1]}: test windows {sorted(vals)} (expected {exp})")
    return probs


def full(rows):
    """Declared outcomes (p2, p8d). Assumes completeness(rows) == [] (checked in main)."""
    mse = seed_values(rows, "type1", 10, "mse")
    mae = seed_values(rows, "type1", 10, "mae")
    med = {k: st.median(v.values()) for k, v in mse.items()}
    medae = {k: st.median(v.values()) for k, v in mae.items()}
    iqr = {k: quartiles(list(v.values())) for k, v in mse.items()}
    iqrae = {k: quartiles(list(v.values())) for k, v in mae.items()}
    res = {"protocol": "T-ML-11-p8 (p8d) + p9", "seeds": list(FULL_SEEDS)}

    def r_of(rival):
        return [med[(d, h, rival)] / med[(d, h, "A")] for (d, h) in CELLS]
    rAB, rAC = r_of("B"), r_of("C")
    oAB, oAC = S.compare_primary(rAB, rAC)
    res["A_vs_B"], res["A_vs_C"] = oAB, oAC
    res["wording_primary"] = wording(oAB["outcome"], oAC["outcome"])
    res["wording_key"] = list(WORDING_KEY[(oAB["outcome"], oAC["outcome"])])
    res["X_vs_B"] = S.rel_change([med[(d, h, "B")] for d, h in CELLS], [med[(d, h, "A")] for d, h in CELLS])
    res["X_vs_C"] = S.rel_change([med[(d, h, "C")] for d, h in CELLS], [med[(d, h, "A")] for d, h in CELLS])
    if tuple(res["wording_key"]) == ("eqne", "loss"):  # p9: X = -X_vs_C, percent, one decimal
        x = -res["X_vs_C"]["median"] * 100
        res["X_p9_percent"] = round(x, 1)
        res["wording_primary_filled"] = res["wording_primary"].replace("by X", f"by {x:.1f}%")
    res["holm_note"] = ("8 cells, Holm over 2: the first threshold 0.025 needs 8/8 signs (p = 0.0078); "
                        "at 7/8 the outcome is 'not established' (T-ML-11-p3, risk 7)")
    sec = {}
    for rival in ("D",) + OUR_BASES:
        o = S.compare_secondary(r_of(rival))
        o["label"] = "secondary observation"
        if rival in CAVEAT_P9:
            o["caveat_p9"] = CAVEAT_P9[rival]
        sec[rival] = o
    res["secondary"] = sec
    if sec["D"]["outcome"] in ("equivalence", "not established"):
        res["wording_AD"] = WORDING_AD  # p9: the C-2 wording is not used for a win of A over D
    elif sec["D"]["outcome"] == "loss":
        res["wording_AD"] = "A хуже D — печатается как есть"
    # p8d: A vs reported transformers / DLinear — descriptive only, no test, no p
    desc = {}
    for (m, src), per in REPORTED.items():
        if (m, src) not in REP_MAIN:
            continue
        desc[f"{m}[{src}]"] = {f"{d}|{h}": {"A_median_mse": med[(d, h, "A")], "reported_mse": per[(d, h)][0],
                                            "ratio_reported_to_A": per[(d, h)][0] / med[(d, h, "A")]}
                               for (d, h) in CELLS}
    res["descriptive_vs_reported"] = desc
    res["descriptive_note"] = "reported numbers: other protocols, hyperparameters and seeds; no test, no p (p8d)"
    res["no_sota_claim"] = True
    res["supplementary"] = {"rerun_ETTh1_H96": rerun_h96(mse), "supp_block": supp_block(rows)}
    tabs = dict(med=med, mae=medae, iqr=iqr, iqrae=iqrae)
    return res, tabs


def rerun_h96(mse):
    """p8d supplementary: our ETTh1 x H96 reruns next to reported numbers (no tolerance, no test)."""
    out = {}
    for m in RERUN_H96:
        q1, mdn, q3 = quartiles(list(mse[("ETTh1", 96, m)].values()))
        rep = {f"{mm}[{src}]": per[("ETTh1", 96)][0] for (mm, src), per in REPORTED.items() if mm == m}
        out[m] = {"median_mse": mdn, "iqr_mse": [q1, q3], "n_seeds": len(mse[("ETTh1", 96, m)]),
                  "reported_mse": rep}
    out["note"] = SUPP_RERUN_TEXT
    return out


def supp_block(rows):
    """p2: supp block (A-D, ETTh1, cosine, 20 epochs): medians (IQR) and the sign of A vs B; limitation."""
    v = seed_values(rows, SUPP["lradj"], SUPP["epochs"], "mse")
    cells = [(d, h) for d in SUPP["datasets"] for h in HORIZONS]
    tab = {f"{d}|{h}|{m}": dict(zip(("q1", "median", "q3"), quartiles(list(v[(d, h, m)].values()))))
           for (d, h) in cells for m in ARMS}
    r = [st.median(v[(d, h, "B")].values()) / st.median(v[(d, h, "A")].values()) for (d, h) in cells]
    return {"cells": [f"{d}|{h}" for d, h in cells], "table_mse": tab,
            "sign_A_vs_B": {"A_better": sum(x > 1 for x in r), "B_better": sum(x < 1 for x in r),
                            "ties": sum(x == 1 for x in r), "ratios_B_over_A": r},
            "median_ratio_B_over_A": st.median(r),
            "limitation": "длина задана расписанием type1",
            "schedule_text_p9": SUPP_SCHEDULE_P9,
            "note": "descriptive (p2): sign only, no test, no outcome"}


# Frozen captions: T-ML-11-p8, section p8d, item 4 (verbatim), without its last sentence "No state-of-the-art
# claim is made." (removed in the manuscript after cold read r2, round-log 2026-10-23 ~21:45: no SOTA claim is made,
# so the disclaimer is not printed).
CAPTION_P8D = (
    "Arms A--D and DLinear: our runs with the TSLib data pipeline (commit 4e938a1), the same split, test "
    "windows, metrics and seeds 1--10; median (IQR) over seeds. PatchTST, iTransformer and TimeKAN were not "
    "rerun on the full grid because of their CPU cost (for a rerun on ETTh1 at horizon 96 see the "
    "supplementary); their numbers are as reported for look-back window 96 [Nie et al. 2023, "
    "Table 9, L = 96; Liu et al. 2024, Table 10 (also PatchTST); Huang et al. 2025, Table 1]. DLinear at "
    "window 96 is also given as reported in [Liu et al. 2024, Table 10; Huang et al. 2025, Table 1]. Reported "
    "numbers come from other training protocols, hyperparameters and seeds; the comparison of arm A with them "
    "is descriptive and enters no hypothesis.")
SUPP_RERUN_TEXT = (
    "iTransformer (official scripts, official hyperparameters) and TimeKAN (authors' code, commit 3a7c366, "
    "with the same seed and test-window patches) were rerun on ETTh1 at horizon 96 with seeds 1--10; "
    "median (IQR) is shown next to the reported numbers. No tolerance or test is applied.")


def fmt(m, q):
    return "--" if m is None else f"{m:.3f}\\,{{\\scriptsize[{q[0]:.3f}, {q[2]:.3f}]}}"


def latex_ours(tabs, methods, label, caption, reported=()):
    """Rows = dataset x H; our methods as median [Q1, Q3] of MSE and MAE; reported columns
    (method[source]) as MSE / MAE, kept to the right and labelled 'reported'."""
    med, mae, iqr, iqrae = tabs["med"], tabs["mae"], tabs["iqr"], tabs["iqrae"]
    cols = "l r " + " ".join("cc" for _ in methods) + " cc" * len(reported)
    head = " & ".join(r"\multicolumn{2}{c}{%s}" % m for m in methods)
    head += "".join(r" & \multicolumn{2}{c}{%s [%s], reported}" % mc for mc in reported)
    sub = " & ".join("MSE & MAE" for _ in list(methods) + list(reported))
    lines = [r"\begin{table}[t]", r"\centering", r"\caption{%s}" % caption, r"\label{%s}" % label,
             r"\small", r"\begin{tabular}{%s}" % cols, r"\toprule", r"Data & $H$ & " + head + r" \\",
             r" & & " + sub + r" \\", r"\midrule"]
    for d in DATASETS:
        for h in HORIZONS:
            cells = []
            for m in methods:
                k = (d, h, m)
                cells += [fmt(med.get(k), iqr.get(k)), fmt(mae.get(k), iqrae.get(k))]
            for mc in reported:
                a, b = REPORTED[mc][(d, h)]
                cells += [f"{a:.3f}", f"{b:.3f}"]
            lines.append(f"{d} & {h} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if d != DATASETS[-1] else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def latex_sources():
    return "\n".join(f"% [{k}] {v}" for k, v in SOURCES.items()) + "\n"


def latex_supp(res):
    """Supplementary: ETTh1 x H96 rerun next to reported; supp block (cosine, 20 epochs)."""
    rr = res["supplementary"]["rerun_ETTh1_H96"]
    lines = [r"\begin{tabular}{lccl}", r"\toprule", r"Method & median MSE & IQR & reported MSE \\", r"\midrule"]
    for m in RERUN_H96:
        e = rr[m]
        rep = "; ".join(f"{k} {v:.3f}" for k, v in e["reported_mse"].items())
        lines.append(f"{m} & {e['median_mse']:.3f} & [{e['iqr_mse'][0]:.3f}, {e['iqr_mse'][1]:.3f}] & {rep} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", "% " + SUPP_RERUN_TEXT, ""]
    sb = res["supplementary"]["supp_block"]
    lines += [r"\begin{tabular}{l r " + "c" * len(ARMS) + "}", r"\toprule",
              r"Data & $H$ & " + " & ".join(ARMS) + r" \\", r"\midrule"]
    for c in sb["cells"]:
        d, h = c.split("|")
        vals = [sb["table_mse"][f"{c}|{m}"] for m in ARMS]
        lines.append(f"{d} & {h} & " + " & ".join(
            f"{v['median']:.3f}\\,{{\\scriptsize[{v['q1']:.3f}, {v['q3']:.3f}]}}" for v in vals) + r" \\")
    s = sb["sign_A_vs_B"]
    lines += [r"\bottomrule", r"\end{tabular}",
              f"% supp (cosine, 20 epochs): median ratio B/A over {len(sb['cells'])} cells = "
              f"{sb['median_ratio_B_over_A']:.5f} (range {min(s['ratios_B_over_A']):.5f}--{max(s['ratios_B_over_A']):.5f}); "
              f"limitation: {sb['limitation']}",
              "% " + SUPP_SCHEDULE_P9]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("gates", "full"), required=True)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--cpu-h", type=float, default=None, help="full-run CPU-h estimate from pilot timings")
    ap.add_argument("--raw", default=None, help="path to the jsonl (default raw/<tag>.jsonl)")
    ap.add_argument("--out", default=None, help="output dir for JSON (default raw/)")
    ap.add_argument("--tables", default=None, help="output dir for LaTeX (default tables/)")
    a = ap.parse_args()
    tag = a.tag or ("pilot" if a.mode == "gates" else "full")
    rows = load(a.raw or os.path.join(HERE, "raw", f"{tag}.jsonl"), tag)
    outdir = a.out or os.path.join(HERE, "raw")
    os.makedirs(outdir, exist_ok=True)
    if a.mode == "gates":
        g = gates(rows, a.cpu_h)
        json.dump(g, open(os.path.join(outdir, f"{tag}-gates.json"), "w"), indent=1, ensure_ascii=False)
        print(json.dumps(g, indent=1, ensure_ascii=False))
        return 0
    probs = completeness(rows)
    if probs:
        print(f"INCOMPLETE: {len(probs)} problem(s); no outcome is computed (T-ML-11-p8d)")
        for p in probs[:50]:
            print("  " + p)
        return 2
    try:
        res, tabs = full(rows)
    except UndeclaredOutcome as e:
        print(f"UNDECLARED OUTCOME: {e}")
        return 3
    json.dump(res, open(os.path.join(outdir, f"{tag}-analysis.json"), "w"), indent=1, ensure_ascii=False, default=str)
    tdir = a.tables or os.path.join(HERE, "tables")
    os.makedirs(tdir, exist_ok=True)
    open(os.path.join(tdir, "tab_tml11_arms.tex"), "w").write(latex_ours(
        tabs, ARMS, "tab:signals-arms",
        "ETTh1 and ETTm1, window 96: median [IQR] over seeds 1--10 of MSE and MAE of the calendar arms."))
    open(os.path.join(tdir, "tab_tml11_bases.tex"), "w").write(latex_sources() + latex_ours(
        tabs, ("A",) + OUR_BASES, "tab:signals-bases", CAPTION_P8D, reported=REP_MAIN))
    open(os.path.join(tdir, "tab_tml11_supp.tex"), "w").write(latex_supp(res))
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
