"""T-ML-13 analysis (frozen protocol p3, with p2 by reference). Run only after the full run.

Usage: python analyse_t13.py [--raw raw] [--tag full] [--out results.json] [--md out.md]

Cell value = median over seeds (main seeds 1-10, stage 'main'); ACC_log, BWT_log, F are recomputed
from the stored R matrices (same formulas as t13core.metrics). Hypotheses (p2 'Гипотезы', p3 minors):
  H1      ms-naive vs {cheb, fourier_per, rbf, mlp}-naive, Holm on 4;
  H1-lok  ms-naive vs {B, bspl3}-naive, Holm on 2;
  H2      ms-naive vs the per-cell best of eight {cheb, fourier_per, rbf, mlp} x {replay, ewc},
          intersection-union, no Holm; eight pairwise comparisons descriptive.
Rule 12: if in any hypothesis cell the sign of the median Delta (seeds 1-3) of an H1 or H2 comparison
changes between the normal and the doubled budget, the doubled budget (seeds 1-3) is the main one.
Wordings: pre-written in p2/p3, selected from the computed outcomes; scope phrase of p3 N1 added.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import t13stats as ST

HERE = os.path.dirname(os.path.abspath(__file__))

HYP_CELLS = (["s_low-edge", "s_mid-edge", "s_high-edge", "d_low-edge", "d_mid-edge", "d_high-edge"]
             + ["a1-21", "a2-21", "a3-21", "a1-251", "a2-251", "a3-251"])
DESC_CELLS = ["R-edge", "k-edge", "a4-21", "a4-251", "a1-21-one", "a2-21-one", "a3-21-one"]
GLOBAL = ("cheb", "fourier_per", "rbf", "mlp")
LOCAL = ("B", "bspl3")
REMEDY = tuple((m, v) for m in GLOBAL for v in ("replay", "ewc"))   # tie order: cheb, fourier, rbf, mlp; replay < ewc
NAMES = {"phi_hat": "minimal splines", "cheb": "Chebyshev", "fourier_per": "Fourier", "rbf": "RBF",
         "mlp": "MLP", "B": "quadratic B-spline", "bspl3": "cubic B-spline", "ms_oracle": "ms-oracle"}
TAU = math.log10(2.0)
VERIF = 1e-13
SCOPE = "on low-dimensional additive input-drift tasks"


# ---------------------------------------------------------------- metrics (= t13core.metrics)
def metrics(R: List[List[float]]) -> Dict[str, float]:
    T = len(R)
    L = [[math.log10(max(float(x), 1e-300)) for x in row] for row in R]
    acc_log = sum(L[T - 1]) / T
    acc = sum(float(x) for x in R[T - 1]) / T
    bwt = sum(L[T - 1][j] - L[j][j] for j in range(T - 1)) / (T - 1)
    ratios = [float(R[T - 1][j]) / float(R[j][j]) for j in range(T - 1) if float(R[j][j]) >= VERIF]
    F = ST.median(ratios) if ratios else float("nan")
    return {"ACC_log": acc_log, "ACC": acc, "BWT_log": bwt, "F": F}


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def _finite_or_worst(v: float) -> float:
    """Diverged / non-finite runs count as the worst value (not dropped)."""
    return v if math.isfinite(v) else float("inf")


# ---------------------------------------------------------------- loading
def load_cell(raw: str, tag: str, cell: str) -> Optional[Dict]:
    path = os.path.join(raw, f"{tag}_{cell}.jsonl")
    if not os.path.exists(path):
        return None
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass   # truncated last line of an interrupted write
    st_path = os.path.join(raw, f"{tag}_{cell}_state.json")
    state = json.load(open(st_path)) if os.path.exists(st_path) else {}
    return {"rows": rows, "state": state}


def runs(cell: Dict, stage: str) -> Dict[Tuple[str, str], Dict[int, Dict]]:
    """(method, variant) -> seed -> {metrics, R, diverged}. Later duplicates overwrite earlier ones."""
    out: Dict[Tuple[str, str], Dict[int, Dict]] = {}
    for r in cell["rows"]:
        if r.get("stage") != stage or "R" not in r:
            continue
        R = [[_num(x) for x in row] for row in r["R"]]
        m = metrics(R)
        out.setdefault((r["method"], r["variant"]), {})[int(r["seed"])] = {
            "m": m, "R": R, "diverged": bool(r.get("diverged", False))}
    return out


def cell_stat(rs: Dict[int, Dict], key: str, seeds=None) -> float:
    """Median over seeds. ACC_log / ACC / BWT_log: a non-finite value (diverged run) counts as the
    worst value (+inf), not dropped. F: 'not computed' (denominator < 1e-13, rule 7) is dropped."""
    raw_vals = [v["m"][key] for s, v in rs.items() if seeds is None or s in seeds]
    if key == "F":
        vals = [v for v in raw_vals if math.isfinite(v)]
    else:
        vals = [_finite_or_worst(v) for v in raw_vals]
    return ST.median(vals) if vals else float("nan")


def is_verification(rs: Dict[int, Dict], seeds=None) -> bool:
    """All final-row errors < 1e-13 in the median over seeds."""
    if not rs:
        return False
    T = len(next(iter(rs.values()))["R"])
    for j in range(T):
        col = [v["R"][T - 1][j] for s, v in rs.items() if seeds is None or s in seeds]
        if not col or ST.median(col) >= VERIF:
            return False
    return True


# ---------------------------------------------------------------- comparisons
def best_remedy(M: Dict, seeds=None) -> Optional[Tuple[str, str]]:
    """argmin median ACC_log over the 8 remedy variants; ties (|diff| < 1e-12): smaller median ACC,
    then order cheb, fourier, rbf, mlp; replay before ewc (p3 minor 1)."""
    cands = []
    for idx, mv in enumerate(REMEDY):
        if mv in M and M[mv]:
            cands.append((cell_stat(M[mv], "ACC_log", seeds), cell_stat(M[mv], "ACC", seeds), idx, mv))
    if not cands:
        return None
    cands.sort(key=lambda c: (c[0], c[1], c[2]))
    best = cands[0]
    ties = [c for c in cands if abs(c[0] - best[0]) < ST.TIE]
    ties.sort(key=lambda c: (c[1], c[2]))
    return ties[0][3]


def delta(M: Dict, comp: Tuple[str, str], seeds=None) -> Optional[float]:
    ours = M.get(("phi_hat", "naive"))
    theirs = M.get(comp)
    if not ours or not theirs:
        return None
    if is_verification(ours, seeds) and is_verification(theirs, seeds):
        return None   # verification cell, excluded (rules 7, 20)
    return cell_stat(theirs, "ACC_log", seeds) - cell_stat(ours, "ACC_log", seeds)


def collect(cells: Dict[str, Dict], stage: str, seeds=None) -> Dict[str, Dict]:
    """Per hypothesis cell: Delta for every comparison of H1, H1-lok, H2 (+ pairwise)."""
    out = {}
    for c in HYP_CELLS:
        if c not in cells or cells[c] is None:
            continue
        M = runs(cells[c], stage)
        d = {}
        for m in GLOBAL + LOCAL:
            d[m] = delta(M, (m, "naive"), seeds)
        b = best_remedy(M, seeds)
        d["H2_best"] = b
        d["H2"] = delta(M, b, seeds) if b else None
        for mv in REMEDY:
            d["pw_" + "_".join(mv)] = delta(M, mv, seeds)
        out[c] = d
    return out


def rule12(cells: Dict[str, Dict]) -> Dict:
    norm = collect(cells, "main", seeds={1, 2, 3})
    dbl = collect(cells, "double", seeds={1, 2, 3})
    changed = []
    for c in HYP_CELLS:
        if c not in norm or c not in dbl:
            continue
        for k in GLOBAL + ("H2",):
            a, b = norm[c].get(k), dbl[c].get(k)
            if a is None or b is None:
                continue
            sa = 0 if abs(a) < ST.TIE else (1 if a > 0 else -1)
            sb = 0 if abs(b) < ST.TIE else (1 if b > 0 else -1)
            if sa != sb:
                changed.append({"cell": c, "comparison": k, "normal": a, "double": b})
    have_double = any(c in dbl and any(v is not None for k, v in dbl[c].items() if k != "H2_best")
                      for c in HYP_CELLS)
    return {"switch_to_double": bool(changed) and have_double, "changes": changed,
            "double_available": have_double}


def family(deltas_by_comp: Dict[str, List[float]], holm_m: Optional[int]) -> Dict[str, Dict]:
    """Decide each comparison; Holm over the family if holm_m is given."""
    names = list(deltas_by_comp)
    pre = {k: ST.decide(v) for k, v in deltas_by_comp.items()}
    if holm_m:
        testable = [k for k in names if pre[k]["outcome"] != "not_testable"]
        pv = [pre[k]["p"] if k in testable else 1.0 for k in names]   # untestable counts with p = 1
        rej, adj = ST.holm(pv)
        res = {}
        for i, k in enumerate(names):
            r = ST.decide(deltas_by_comp[k], rejected=rej[i])
            r["p_holm"] = adj[i]
            res[k] = r
        return res
    return pre


def analyse(raw: str, tag: str = "full") -> Dict:
    cells = {c: load_cell(raw, tag, c) for c in HYP_CELLS + DESC_CELLS}
    missing = [c for c, v in cells.items() if v is None]
    r12 = rule12(cells)
    stage, seeds = ("double", {1, 2, 3}) if r12["switch_to_double"] else ("main", None)
    per_cell = collect(cells, stage, seeds)
    used = [c for c in HYP_CELLS if c in per_cell]

    def vec(k):
        return [per_cell[c][k] for c in used if per_cell[c].get(k) is not None]

    H1 = family({m: vec(m) for m in GLOBAL}, holm_m=4)
    H1lok = family({m: vec(m) for m in LOCAL}, holm_m=2)
    H2 = ST.decide(vec("H2"))
    pairwise = {"_".join(mv): ST.signs(vec("pw_" + "_".join(mv))) for mv in REMEDY}
    thresholds = {}
    for name, m in (("H1", 4), ("H1-lok", 2), ("H2", 1)):
        n = max([v["n"] for v in (H1.values() if name == "H1" else H1lok.values())] or [0]) \
            if name != "H2" else H2["n"]
        thresholds[name] = {"n": n, "steps": ST.holm_thresholds(n, m) if n else []}

    # N2 retain rule (descriptive), main stage medians of BWT_log / F, hypothesis cells
    retain = n2_retain(cells, used, stage, seeds)
    desc = descriptive(cells, stage, seeds)
    opposite = opposite_251(per_cell)
    res = {"tag": tag, "missing_cells": missing, "hyp_cells_used": used, "rule12": r12,
           "stage_used": stage, "per_cell": per_cell, "H1": H1, "H1_lok": H1lok, "H2": H2,
           "H2_pairwise_signs": pairwise, "thresholds": thresholds, "retain": retain,
           "descriptive": desc, "opposite_251": opposite}
    res["wording"] = wording(res)
    return res


def n2_retain(cells, used, stage, seeds) -> Dict:
    n = len(used)
    need = max(math.ceil(0.8 * n), 10)
    out = {"n": n, "need": need, "usable": n >= 10}
    ms_ok, per_cell = 0, {}
    less = {m: 0 for m in GLOBAL + LOCAL}
    for c in used:
        M = runs(cells[c], stage)
        ms = M.get(("phi_hat", "naive"), {})
        b, f = cell_stat(ms, "BWT_log", seeds), cell_stat(ms, "F", seeds)
        ok = (b <= TAU) and (f <= 2.0)
        ms_ok += ok
        per_cell[c] = {"BWT_log": b, "F": f, "retains": ok}
        for m in GLOBAL + LOCAL:
            bx = cell_stat(M.get((m, "naive"), {}), "BWT_log", seeds)
            if math.isfinite(bx) and math.isfinite(b) and bx - b >= TAU:
                less[m] += 1
    out.update({"ms_retains_cells": ms_ok, "per_cell": per_cell,
                "ms_retains": out["usable"] and ms_ok >= need,
                "forgets_less_than": {m: k for m, k in less.items()},
                "forgets_less_than_ok": [m for m, k in less.items() if out["usable"] and k >= need]})
    return out


def descriptive(cells, stage, seeds) -> Dict:
    d = {"cells": {}, "lambda_edge": {}, "buffer_choice": {}, "K_eff": {}, "diverged": {}}
    for c, cell in cells.items():
        if cell is None:
            continue
        M = runs(cell, "main")
        d["cells"][c] = {f"{m}|{v}": {k: cell_stat(r, k) for k in ("ACC_log", "ACC", "BWT_log", "F")}
                         for (m, v), r in M.items()}
        d["diverged"][c] = sum(1 for r in M.values() for s in r.values() if s["diverged"])
        st = cell["state"]
        d["lambda_edge"][c] = {m: bool(v.get("edge")) for m, v in st.get("lambda", {}).items()}
        d["buffer_choice"][c] = {m: v.get("B") for m, v in st.get("buffer", {}).items()}
        d["K_eff"][c] = {m: v.get("K_eff") for m, v in st.get("spaces", {}).items()}
        B10 = runs(cell, "buffer10")
        if B10:
            d["cells"][c]["buffer10"] = {m: cell_stat(r, "ACC_log") for (m, v), r in B10.items()}
    lam = [x for v in d["lambda_edge"].values() for x in v.values()]
    buf = [x for v in d["buffer_choice"].values() for x in v.values() if x is not None]
    d["lambda_edge_fraction"] = (sum(lam) / len(lam)) if lam else None
    d["buffer_fraction"] = {str(b): buf.count(b) / len(buf) for b in sorted(set(buf))} if buf else {}
    return d


def opposite_251(per_cell) -> List[str]:
    """H1 comparisons whose median sign over the [2,5,1] cells is opposite to the other cells."""
    out = []
    for m in GLOBAL:
        a = [per_cell[c][m] for c in per_cell if c.endswith("-251") and per_cell[c].get(m) is not None]
        b = [per_cell[c][m] for c in per_cell if not c.endswith("-251") and per_cell[c].get(m) is not None]
        if a and b and ST.median(a) * ST.median(b) < 0:
            out.append(m)
    return out


# ---------------------------------------------------------------- wordings (p2/p3, frozen)
def _list(ms: List[str]) -> str:
    ns = [NAMES[m] for m in ms]
    return ns[0] if len(ns) == 1 else ", ".join(ns[:-1]) + " and " + ns[-1]


def wording(res: Dict) -> Dict[str, str]:
    w = {}
    H1 = res["H1"]
    wins = [m for m in GLOBAL if H1[m]["outcome"] == "win"]
    others = [m for m in GLOBAL if m not in wins]
    n = res["thresholds"]["H1"]["n"]
    retains = res["retain"]["ms_retains"]
    if wins:
        k = min(H1[m]["k_pos"] for m in wins)
        pmax = max(H1[m]["p_holm"] for m in wins)
        if not others:
            w["H1"] = (f"Without a replay buffer or a regularizer, minimal-spline KANs reach a lower average "
                       f"log-error than naive Chebyshev-, Fourier-, RBF-KANs and MLPs {SCOPE} in {k} of {n} "
                       f"cells (sign test, Holm-adjusted p = {pmax:.2g}).")
        else:
            w["H1"] = (f"Without a replay buffer or a regularizer, minimal-spline KANs reach a lower average "
                       f"log-error than naive {_list(wins)} {SCOPE} in {k} of {n} cells (sign test, "
                       f"Holm-adjusted p = {pmax:.2g}); against {_list(others)} the difference is not "
                       f"established.")
    else:
        w["H1"] = ("[H1 not a win] Negative result goes to the supplementary as is; continual learning is "
                   "not part of the thesis; entry in dead-end-log.md.")
    if res["opposite_251"]:
        w["H1_251"] = (f"In the [2,5,1] cells the sign against {_list(res['opposite_251'])} is opposite to the "
                       f"other cells (the hidden layer carries the drift).")
    H2 = res["H2"]
    n2 = H2["n"]
    keep = ("minimal splines retain earlier tasks without a buffer" if retains
            else "minimal splines reach a lower final average (log) error without a buffer")
    if H2["outcome"] == "win":
        w["H2"] = (f"…and also than the best of the replay- and EWC-equipped global-basis KANs and MLPs in each "
                   f"cell (the per-cell best of eight variants), {SCOPE}, in {H2['k_pos']} of {n2} cells "
                   f"(sign test, p = {H2['p']:.2g}). Assuming that past data cannot be stored.")
    elif H2["outcome"] == "equivalence":
        w["H2"] = (f"Without any remedy, minimal splines match the per-cell best of eight replay- or "
                   f"EWC-equipped variants {SCOPE} (median ratio {H2['median_r']:.3g} within [0.8, 1.25]); "
                   f"assuming that past data cannot be stored.")
    elif H2["outcome"] == "loss":
        w["H2"] = (f"The per-cell best of eight replay- or EWC-equipped variants is more accurate than minimal "
                   f"splines in {H2['k_neg']} of {n2} cells {SCOPE}; the advantage of minimal splines is "
                   f"limited to settings where neither a buffer nor a penalty is used.")
    elif H2["outcome"] == "not_testable":
        w["H2"] = f"[H2 not testable: n = {n2} < 10 cells; descriptive only]"
    else:
        sweep = [k for k, (kp, kn, nt) in res["H2_pairwise_signs"].items() if kn == 0 and kp > 0]
        txt = (f"With replay or EWC, the best global-basis model is on par with or better than minimal "
               f"splines in some cells; we do not claim an advantage over these remedies. Assuming that "
               f"past data cannot be stored, {keep} {SCOPE}.")
        if sweep:
            txt += f" Descriptively, minimal splines are better than {', '.join(sweep)} in every cell."
        w["H2"] = txt
    lok = res["H1_lok"]
    if all(lok[m]["outcome"] != "win" for m in LOCAL):
        w["H1_lok"] = ("The retention is a property of local bases and is shared by B-spline KANs "
                       f"{SCOPE}.")
    else:
        lw = [m for m in LOCAL if lok[m]["outcome"] == "win"]
        w["H1_lok"] = (f"[no pre-written wording for an H1-lok win] H1-lok: win against {_list(lw)} — "
                       f"wording to be written by the author; facts: k+/n = "
                       + ", ".join(f"{m} {lok[m]['k_pos']}/{lok[m]['n']}" for m in LOCAL))
    w["retain_rule"] = ("'retain' wording ALLOWED (N2)" if retains else
                        "'retain' wording NOT allowed (N2) — use 'lower final average (log) error'")
    w["ewc_limitation"] = "λ is selected with one penalty term and used with up to three."
    w["abstract"] = ("CL may enter the abstract only as the memory-free property (H1 win)." if wins else
                     "CL does not enter the abstract.")
    return w


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    return x


def write_md(res: Dict, path: str) -> None:
    L = ["# T-ML-13 (continual learning) — results", "",
         "**Status: implementer, not validated (role 12 validation pending).** Generated by "
         "`analyse_t13.py` from the frozen protocol T-ML-13-p3 (p2 by reference).", "",
         f"- Tag: `{res['tag']}`; hypothesis cells used: {len(res['hyp_cells_used'])} of 12; missing cells: "
         f"{res['missing_cells'] or 'none'}.",
         f"- Rule 12: switch to doubled budget = {res['rule12']['switch_to_double']} "
         f"(sign changes: {len(res['rule12']['changes'])}); stage used: `{res['stage_used']}`.", "",
         "## Hypotheses", "", "| Comparison | k+ | k− | ties | n | p | p (Holm) | median r | 95% CI | outcome |",
         "|---|---|---|---|---|---|---|---|---|---|"]

    def row(name, r):
        ci = r.get("ci")
        cis = f"[{ci[0]:.3g}; {ci[1]:.3g}]" if ci else "—"
        mr = r.get("median_r")
        L.append(f"| {name} | {r['k_pos']} | {r['k_neg']} | {r['n_ties']} | {r['n']} | {r['p']:.3g} | "
                 f"{r.get('p_holm', float('nan')):.3g} | {mr:.3g} | {cis} | {r['outcome']} |"
                 if mr is not None else
                 f"| {name} | {r['k_pos']} | {r['k_neg']} | {r['n_ties']} | {r['n']} | {r['p']:.3g} | — | — | — "
                 f"| {r['outcome']} |")
    for m in GLOBAL:
        row(f"H1 vs {NAMES[m]}", res["H1"][m])
    for m in LOCAL:
        row(f"H1-lok vs {NAMES[m]}", res["H1_lok"][m])
    row("H2 vs per-cell best of eight", res["H2"])
    L += ["", "Thresholds (minimal concordant signs) for the realised n: " +
          "; ".join(f"{k}: n={v['n']} → {v['steps']}" for k, v in res["thresholds"].items()), "",
          "## Pre-written wordings selected", ""]
    for k, v in res["wording"].items():
        L.append(f"- **{k}:** {v}")
    rt = res["retain"]
    L += ["", "## N2 retain rule (descriptive)", "",
          f"- ms-naive retains (median BWT_log ≤ log10 2 and median F ≤ 2) in {rt['ms_retains_cells']} of "
          f"{rt['n']} cells; required ≥ {rt['need']}; usable = {rt['usable']} → retain wording "
          f"{'allowed' if rt['ms_retains'] else 'not allowed'}.",
          f"- 'forgets less than X' allowed for: {rt['forgets_less_than_ok'] or 'none'} "
          f"(counts {rt['forgets_less_than']}).", "",
          "## Descriptive", "",
          f"- λ at a grid edge: {res['descriptive']['lambda_edge_fraction']}; buffer choices: "
          f"{res['descriptive']['buffer_fraction']}; divergences per cell: {res['descriptive']['diverged']}.",
          "- Per-cell medians, ms-oracle, local replay, controls R/k/a4, one-coordinate drift, buffer 10: "
          "see `analysis_t13.json` (key `descriptive`) and the LaTeX tables.", ""]
    with open(path, "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(HERE, "raw"))
    ap.add_argument("--tag", default="full")
    ap.add_argument("--out", default=os.path.join(HERE, "raw", "analysis_t13.json"))
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    res = analyse(a.raw, a.tag)
    with open(a.out, "w") as f:
        json.dump(to_jsonable(res), f, indent=1)
    if a.md:
        write_md(res, a.md)
    print(json.dumps({"H1": {m: res["H1"][m]["outcome"] for m in GLOBAL},
                      "H1_lok": {m: res["H1_lok"][m]["outcome"] for m in LOCAL},
                      "H2": res["H2"]["outcome"], "missing": res["missing_cells"]}))
