#!/usr/bin/env python3
"""Analysis of mode L of T-ML-12 (r9 scheme, r11 amendments; pilot or full): P_eps (M4) with the
nearest grid node >= P_eps (m1), ratios and censoring (M3), ties (m-b), K_eff (M2), cond2_nz (the one
reported conditioning metric, N1), stage-2 sensitivity curve. Reads raw/L/<mode>.jsonl, writes
raw/L/<mode>-analysis.json and prints a compact table.

r11 (plan-critique-protocols-10): a censored base whose curve has a failed / not-computed node is
excluded (N1(c)); a Chebyshev cell where Chebyshev does not reach eps is excluded, no sign for
phi_hat (NB1); n(cheb, eps) = number of class-C cells with a Chebyshev ratio; if n < 7, H(cheb, eps)
is "not testable" and H12(eps) is stated against all bases except Chebyshev (declared in -p11).

r12 (plan-critique-protocols-11): M-A a sweep counts as stopped only if the declared stop rule holds
at its last three computed nodes (modeL12.sweep_state); a partial sweep gets None at every missing grid
node, so N1(c) excludes a censored cell; M-B rank / K of every final fit is printed; m1 the Holm family
is fixed before the pilot (2 hypotheses per base, eps in {1e-3, 1e-5}), an untestable hypothesis
enters with p = 1; m2 with n(cheb, eps) < 7 the remaining Chebyshev cell signs are printed; m3 the
number of non-censored cells whose curves contain a failed / not-computed node is printed.
Hypothesis outcomes (sign tests) are computed only with --hypotheses (full run, not the pilot)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "src")))
from grant_bench import modeL12 as ML    # noqa: E402
from grant_bench import peps12 as PE     # noqa: E402
from grant_bench import stats as ST      # noqa: E402

BASES = ("B", "bspl3", "cheb", "fourier", "fourier_per", "rbf")   # r10: fourier_per declared
N_CHEB_MIN = 7      # r11 (NB1): H(cheb, eps) testable only with >= 7 class-C cells
EPS = (1e-3, 1e-5)


def load(path):
    rows = [json.loads(l) for l in open(path)]
    by = defaultdict(list)
    for r in rows:
        by[(r["target"], r["method"])].append(r)
    for k in by:
        by[k].sort(key=lambda r: r["P_budget"])
    return by


def sweep_state(nodes, dim):
    """r12 (M-A): 'complete' | 'stopped' (declared rule on the last three nodes) | 'partial'."""
    hist = [n.get("final", []) if n.get("status") == "ok" else [] for n in nodes]
    return ML.sweep_state([n["P_budget"] for n in nodes], hist, dim)


def curves(nodes, eps, cond_key, dim):
    """Per final seed: list of (P_budget, E or None) and the 'complete' flag for peps12.p_eps.
    r12 (M-A): a complete or stopped sweep is passed as is (a stopped sweep held eps = 1e-5 at its
    last three nodes for every seed, so the remaining grid is treated as holding); a partial sweep
    (crash / kill) gets None at every missing grid node, so the curve has a failed / not-computed
    node and N1(c) excludes a censored cell; it is never treated as stopped."""
    grid = ML.p_grid(dim)
    state = sweep_state(nodes, dim)
    seeds = sorted({f["seed"] for n in nodes if n.get("status") == "ok" for f in n["final"]})
    if not seeds:
        seeds = list(ML.FINAL_SEEDS)
    out = {}
    for s in seeds:
        cv = []
        for n in nodes:
            f = next((x for x in n.get("final", []) if x["seed"] == s), None)
            ok = f is not None and f.get("status") == "ok"     # r10 (N1): no cond gate
            cv.append((n["P_budget"], f["rmse"] if ok else None))
        if state == "partial":
            cv += [(P, None) for P in grid[len(nodes):]]
        out[s] = (cv, True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="pilot")
    ap.add_argument("--hypotheses", action="store_true",
                    help="compute H(b, eps) and H12 (full run only; never on the pilot)")
    a = ap.parse_args()
    path = os.path.join(HERE, "..", "raw", "L", f"{a.mode}.jsonl")
    by = load(path)
    targets = sorted({t for t, _ in by})
    res = {"cells": {}, "ratios": {}, "k_eff": {}, "cond": {}, "m1": {}, "rank": {}, "state": {}}
    for cond_key in ("cond2_nz",):            # r10 (N1(d)): one declared metric, printed only
        for t in targets:
            for m in {mm for tt, mm in by if tt == t}:
                nodes = by[(t, m)]
                dim = 2 if nodes[0]["cls"] == "additive" else 1
                for eps in EPS:
                    cv = curves(nodes, eps, cond_key, dim)
                    pe = [PE.p_eps(c, eps, comp) for c, comp in cv.values()]
                    med = PE.median([x.value for x in pe])
                    res["cells"][f"{cond_key}|{t}|{m}|{eps:g}"] = {
                        "median": med, "node": ML.node_at_or_above(med, dim),   # m1
                        "censored": sum(x.censored for x in pe), "n": len(pe),
                        "has_fail": sum(x.has_fail for x in pe),
                        "pe": [[x.value, x.p_low, x.p_high, x.censored, x.at_first_node,
                                x.has_fail] for x in pe]}
            dim_t = 2 if (t, "phi_hat") in by and by[(t, "phi_hat")][0]["cls"] == "additive" else 1
            pmax = ML.P_MAX[dim_t] if (t, "phi_hat") in by else None     # r11 (NM4)
            for b in BASES:
                for eps in EPS:
                    kp, kb = f"{cond_key}|{t}|phi_hat|{eps:g}", f"{cond_key}|{t}|{b}|{eps:g}"
                    if kp in res["cells"] and kb in res["cells"]:
                        mk = lambda c: [PE.PEps(*v) for v in res["cells"][c]["pe"]]
                        r = PE.ratio(mk(kp), mk(kb), pmax, grid=ML.p_grid(dim_t),
                                     exclude_censored_base=(b == "cheb"))
                        res["ratios"][f"{cond_key}|{t}|{b}|{eps:g}"] = r.__dict__
    for (t, m), nodes in by.items():
        res["k_eff"][f"{t}|{m}"] = [(n["P_budget"], n.get("K_eff"), n.get("n_admissible"))
                                    for n in nodes]
        res["cond"][f"{t}|{m}"] = [(n["P_budget"], max((f.get("cond2_nz") or 0) for f in n["final"]))
                                   for n in nodes if n.get("status") == "ok"]   # N1: cond2_nz only
        res["rank"][f"{t}|{m}"] = rank_rows(nodes)                              # r12 (M-B)
        res["state"][f"{t}|{m}"] = sweep_state(nodes, 2 if nodes[0]["cls"] == "additive" else 1)
        if m == "phi_hat":
            res["m1"][t] = [(n["P_budget"], [e["val"] for e in n["sel_log"]][-6:])
                            for n in nodes if n.get("status") == "ok"]
    res["cheb_testable"] = cheb_testable(res["ratios"])
    res["fail_noncensored"] = fail_noncensored(res["cells"])                   # r12 (m3)
    if a.hypotheses:
        res["hypotheses"] = hypotheses(res["ratios"], res["cheb_testable"])   # r9 H12 (superseded, p14)
        res["hypotheses_p14"] = hypotheses_p14(res["ratios"], res["cheb_testable"])
    json.dump(res, open(path.replace(".jsonl", "-analysis.json"), "w"), default=float, indent=0)
    for ck in ("cond2_nz",):
        print("==", ck)
        for t in targets:
            for eps in EPS:
                line = [f"{t:10s} {eps:g}"]
                for m in ("phi_hat",) + BASES:                       # r11: no duplicated column
                    c = res["cells"].get(f"{ck}|{t}|{m}|{eps:g}")
                    line.append(f"{m}:{c['median']:.4g}[{c['node']}]({c['censored']}c)" if c
                                else f"{m}:-")
                print(" ".join(line))
            for eps in EPS:
                rs = [f"{b}:rho={res['ratios'][k]['rho']:.3g},s={res['ratios'][k]['sign']},"
                      f"k={res['ratios'][k]['k_cons']}"
                      for b in BASES if (k := f"{ck}|{t}|{b}|{eps:g}") in res["ratios"]]
                print("   rho", eps, " ".join(rs))
    for eps, v in res["cheb_testable"].items():
        print(f"n(cheb, {eps}) = {v['n']}: {v['statement']}")
        if not v["testable"]:                                                  # r12 (m2)
            print("   remaining Chebyshev cell signs:", v["signs"])
    print("failed / not-computed nodes in non-censored cells (m3):", res["fail_noncensored"]["n"])
    res_t = node_times(by)                                                     # r12 (m5)
    json.dump(res_t, open(path.replace(".jsonl", "-times.json"), "w"), default=float, indent=0)
    print("== seconds per node at P >= 768 per edge (m5; median over targets, max)")
    for m, v in sorted(res_t.items()):
        print("   " + m, " ".join(f"{P}:{x['median']:.0f}s/{x['max']:.0f}s" for P, x in sorted(v.items())))
    print("== rank / K of final fits (M-B; min..max over seeds; rcond = %g)" % ML.RCOND)
    for k, v in sorted(res["rank"].items()):
        low = [(P, lo) for P, lo, hi in v if lo is not None and lo < 1.0]
        print(f"   {k:28s} {res['state'][k]:8s} rank-deficient nodes: "
              + (" ".join(f"{P}:{lo:.3f}" for P, lo in low) if low else "none"))
    if a.hypotheses:
        hp = res["hypotheses_p14"]
        for eps, x in hp["H12-B"].items():
            print(f"H12-B({eps}) [headline, vs best of {LOCAL_BASES} per cell]: n={x['n']} "
                  f"pos={x['pos']} neg={x['neg']} p={x['p']:.4g} holm_reject={x['holm_reject']} "
                  f"outcome={x['outcome']} median_rho={x['median_rho']} ci={x['ci']} k={x['k_cons_median']} "
                  f"untestable={x['untestable']} single-candidate cells={x['n_single_candidate']}")
            print("   n_cand per cell:", {t: c["n_cand"] for t, c in sorted(x["cells"].items())})
        for b, d in hp["H12-G"].items():
            for eps, x in d.items():
                print(f"H12-G {b}({eps}) [secondary]: n={x['n']} pos={x['pos']} neg={x['neg']} "
                      f"p={x['p']:.4g} untestable={x['untestable']} outcome={x['outcome']} "
                      f"median_rho={x['median_rho']} ci={x['ci']}"
                      + (f" [{x['label']}]" if x.get("label") else ""))
                if "cheb_line" in x:
                    print("   " + x["cheb_line"])
        for eps, h in res["hypotheses"].items():
            # p14 closure minor 1: the superseded r9 H12 is reported as a result with a README r4 outcome
            print(f"(superseded r9 H12, formal outcome)({eps}): outcome={h['H12']['outcome']} "
                  f"against={h['H12']['against']} loss_vs={h['H12']['loss_vs']}",
                  {b: (x["pos"], x["neg"], round(x["p"], 4), x["reject"], x["outcome"])
                   for b, x in h["bases"].items()})


def cheb_testable(ratios):
    """r11 (NB1): n(cheb, eps) over class C (targets c_*); < N_CHEB_MIN -> not testable.
    r12 (m2): the signs of all Chebyshev class-C cells are kept (printed when not testable)."""
    out = {}
    for eps in EPS:
        cells = {k.split("|")[1]: r["sign"] for k, r in ratios.items()
                 if k.split("|")[1].startswith("c_") and k.split("|")[2] == "cheb"
                 and k.endswith(f"|{eps:g}")}
        n = sum(1 for k, r in ratios.items()
                if k.split("|")[1].startswith("c_") and k.split("|")[2] == "cheb"
                and k.endswith(f"|{eps:g}") and r["sign"] != 0 and "excluded" not in r["note"])
        out[f"{eps:g}"] = {"n": n, "testable": n >= N_CHEB_MIN, "signs": cells,
                           "statement": "H(cheb, eps) tested" if n >= N_CHEB_MIN else
                           "H(cheb, eps) not testable; H12(eps) stated against all bases except "
                           "Chebyshev"}
    return out


def rank_rows(nodes):
    """r12 (M-B): per node (P, min rank/K, max rank/K) over the final seeds (None if not written)."""
    out = []
    for n in nodes:
        fr = [f["rank"] / f["n_cols"] for f in n.get("final", [])
              if f.get("status") == "ok" and f.get("n_cols")]
        out.append((n["P_budget"], min(fr) if fr else None, max(fr) if fr else None))
    return out


def fail_noncensored(cells):
    """r12 (m3): cells whose median P_eps is finite but some seed curve has a failed / not-computed
    node (such a node can only delay P_eps of that base)."""
    ks = [k for k, c in cells.items()
          if math.isfinite(c["median"]) and c["has_fail"] > 0]
    return {"n": len(ks), "cells": ks}


def node_times(by, p_min_per_edge=768):
    """r12 (m5): wall seconds of one node (selection + final refits) at P/dim >= 768, per method
    and architecture: {"method|[d,1]": {P: {"median", "max", "n"}}}."""
    acc = defaultdict(lambda: defaultdict(list))
    for (t, m), nodes in by.items():
        dim = 2 if nodes[0]["cls"] == "additive" else 1
        for n in nodes:
            if n["P_budget"] // dim >= p_min_per_edge and "seconds" in n:
                acc[f"{m}|[{dim},1]"][n["P_budget"]].append(n["seconds"])
    out = {}
    for k, v in acc.items():
        out[k] = {P: {"median": sorted(x)[len(x) // 2], "max": max(x), "n": len(x)} for P, x in v.items()}
    return out


HOLM_FAMILY = len(EPS)          # r12 (m1): fixed before the pilot, per base


def hypotheses(ratios, cheb, bases=BASES, target_prefix="c_"):
    """H(b, eps) over class C by the sign test (README rule), Holm over eps within each base with the
    family size fixed to HOLM_FAMILY; an untestable hypothesis (no signed cell, or Chebyshev with
    n < N_CHEB_MIN) enters with p = 1 (r12, m1). H12(eps) by intersection-union over the bases, except
    Chebyshev when H(cheb, eps) is not testable (declared in -p11)."""
    res = {f"{e:g}": {"bases": {}} for e in EPS}
    for b in bases:
        ps, rows = [], []
        for e in EPS:
            sg = [r["sign"] for k, r in ratios.items()
                  if k.split("|")[1].startswith(target_prefix) and k.split("|")[2] == b
                  and k.endswith(f"|{e:g}") and r["sign"] != 0]
            pos, neg = sg.count(1), sg.count(-1)
            untestable = (pos + neg == 0) or (b == "cheb" and not cheb[f"{e:g}"]["testable"])
            p = 1.0 if untestable else ST.sign_test([2.0] * pos + [0.5] * neg)[2]
            ps.append(p)
            rows.append({"pos": pos, "neg": neg, "p": p, "untestable": untestable})
        assert len(ps) == HOLM_FAMILY
        rej = ST.holm(ps)
        for e, row, rj in zip(EPS, rows, rej):
            row["reject"] = bool(rj and row["pos"] > row["neg"])
            # p14 closure minor 1: README r4 outcome per base (win / loss / equivalence / not established)
            kept = [r for r in _cells(ratios, b, e, target_prefix).values()
                    if r.get("note", "") not in EXCLUDED and r.get("rho") is not None
                    and not _isnan(r["rho"])]
            rhos = [r["rho"] for r in kept]
            row["n_ties"] = sum(1 for r in kept if r["sign"] == 0)
            rjb = bool(rj) and not row["untestable"]
            row["outcome"] = ("not testable" if row["untestable"]
                              else _outcome(row["pos"], row["neg"], rhos, rjb, row["n_ties"]))
            res[f"{e:g}"]["bases"][b] = row
    for e in EPS:
        h = res[f"{e:g}"]["bases"]
        used = [b for b in bases if not (b == "cheb" and not cheb[f"{e:g}"]["testable"])]
        res[f"{e:g}"]["H12"] = {"against": used, "accepted": all(h[b]["reject"] for b in used),
                                "outcome": superseded_outcome([h[b]["outcome"] for b in used]),
                                "loss_vs": [b for b in used if h[b]["outcome"] == "loss"]}
    return res


def superseded_outcome(outcomes):
    """p14 closure minor 1: outcome of the superseded r9 H12 (intersection-union over the used bases) by the
    README r4 rule: 'win' iff phi_hat wins against every used base; 'equivalence' iff equivalence with every
    used base; 'loss' iff loss against every used base; otherwise 'difference not established' (the bases
    with a loss are printed separately as loss_vs). No used base -> 'not testable'."""
    if not outcomes:
        return "not testable"
    for oc in ("win", "equivalence", "loss"):
        if all(o == oc for o in outcomes):
            return oc
    return "difference not established"


# ---- r14 (T-ML-12-p14): headline H12-B vs local polynomial bases, secondary H12-G vs global bases ----
LOCAL_BASES = ("B", "bspl3")
GLOBAL_BASES = ("cheb", "fourier", "fourier_per", "rbf")
EQ_BAND = (0.8, 1.25)       # README rule: equivalence band, declared before the run
EQ_MIN_CELLS = 6            # -c-p9: with k <= 5 cells there is no equivalence
#                             (p14 fix m2: a 'cell' here = any non-excluded cell, ties included)
H12B_MIN_N = 6              # p14 fix M2: n <= 5 signed cells -> H12-B(eps) untestable (p = 1);
#                             n = 6 is testable but can win only at Holm step 2 (6/6, p = 0.03125)
SECONDARY_LABEL = "secondary, no correction across bases"   # p14 fix m4
NB1_NOTE = "Chebyshev did not reach eps: excluded (NB1)"


def _cells(ratios, b, e, target_prefix="c_", cond_key="cond2_nz"):
    """{target: ratio dict} of base b at eps e over class C (target prefix)."""
    out = {}
    for k, r in ratios.items():
        ck, t, bb, ee = k.split("|")
        if ck == cond_key and t.startswith(target_prefix) and bb == b and ee == f"{e:g}":
            out[t] = r
    return out


def best_local_cells(ratios, e, bases=LOCAL_BASES, target_prefix="c_"):
    """Per class-C target: the rival with the smallest rho among the non-excluded local bases (the base
    needing the fewest parameters). Its sign is the cell sign (intersection-union: a + sign means phi_hat
    beats every non-excluded local base, since rho is minimal; a tie of the best base gives 0). A target
    where every local base is excluded gives no cell."""
    per = {b: _cells(ratios, b, e, target_prefix) for b in bases}
    targets = sorted(set().union(*[set(d) for d in per.values()]))
    out = {}
    for t in targets:
        cand = [(per[b][t]["rho"], b, per[b][t]) for b in bases
                if t in per[b] and per[b][t]["note"] not in EXCLUDED and not _isnan(per[b][t]["rho"])]
        if not cand:
            continue
        rho, b, r = min(cand, key=lambda x: x[0])
        ks = [c[2]["k_cons"] for c in cand if not _isnan(c[2]["k_cons"]) and c[2]["k_cons"] is not None]
        k_cons = min(ks) if ks else r["k_cons"]       # p14 fix M3: conservative k = min over all candidates
        out[t] = {"best": b, "rho": rho, "sign": r["sign"], "k_cons": k_cons, "note": r["note"],
                  "n_cand": len(cand)}                 # p14 fix m1: number of non-excluded local rivals
    return out


def _isnan(x):
    return isinstance(x, float) and math.isnan(x)


EXCLUDED = ("both censored: excluded", "censored base with a failed / not-computed node: excluded (N1(c))",
            "Chebyshev did not reach eps: excluded (NB1)")


TIE_SHARE_MAX = 0.5        # -e-p10 (m-b): ties in more than 50 % of the cells of a base -> 'difference not
#                            established' (rule-conflicts 2026-10-22, T-ML-12 r14: closed in favour of -e-p10)


def _outcome(pos, neg, rhos, holm_reject, n_ties=0):
    """README rule: win / loss by the sign test after the declared correction; equivalence if the median
    rho and its >= 95 % sign-method CI lie in EQ_BAND (only with >= EQ_MIN_CELLS cells); otherwise
    'difference not established'. -e-p10 (m-b): if ties exceed TIE_SHARE_MAX of the non-excluded cells of
    the base (rhos = those cells, ties included), the outcome is 'difference not established'."""
    if rhos and n_ties > TIE_SHARE_MAX * len(rhos):
        return "difference not established"
    if holm_reject and pos > neg:
        return "win"
    if holm_reject and neg > pos:
        return "loss"
    ci = ST.median_ci_sign([r for r in rhos if not _isnan(r)]) if rhos else None
    if (ci is not None and len(rhos) >= EQ_MIN_CELLS and all(math.isfinite(v) for v in ci)
            and EQ_BAND[0] <= ci[1] and ci[2] <= EQ_BAND[1]):
        return "equivalence"
    return "difference not established"


def _signed(cells):
    sg = [c["sign"] for c in cells.values() if c["sign"] != 0]
    return sg.count(1), sg.count(-1)


def hypotheses_p14(ratios, cheb, target_prefix="c_"):
    """T-ML-12-p14. H12-B (headline): phi_hat vs the best local polynomial base per class-C cell
    (intersection-union), sign test, Holm over eps (family 2, fixed; untestable -> p = 1).
    H12-G (secondary): phi_hat vs each global base separately, as in -c-p9/-p11/-p12 (Holm over eps within
    each base, family 2; Chebyshev untestable with n < N_CHEB_MIN -> p = 1); its Holm families are separate
    from H12-B. Every outcome is reported (win / loss / equivalence / difference not established)."""
    res = {"H12-B": {}, "H12-G": {}}
    rows, ps = [], []
    for e in EPS:
        cells = best_local_cells(ratios, e, target_prefix=target_prefix)
        pos, neg = _signed(cells)
        untestable = pos + neg < H12B_MIN_N                                   # p14 fix M2 (table)
        p = 1.0 if untestable else ST.sign_test([2.0] * pos + [0.5] * neg)[2]
        rhos = [c["rho"] for c in cells.values()]
        ks = [c["k_cons"] for c in cells.values() if c["sign"] == 1 and not _isnan(c["k_cons"])]
        rows.append({"n": pos + neg, "pos": pos, "neg": neg, "p": p, "untestable": untestable,
                     "cells": cells, "rhos": rhos,
                     "n_ties": sum(1 for c in cells.values() if c["sign"] == 0),
                     "n_single_candidate": sum(1 for c in cells.values() if c["n_cand"] == 1),
                     "k_cons_median": PE.median(ks) if ks else None,
                     "best_counts": {b: sum(1 for c in cells.values() if c["best"] == b) for b in LOCAL_BASES}})
        ps.append(p)
    assert len(ps) == HOLM_FAMILY
    rej = ST.holm(ps)
    for e, row, rj in zip(EPS, rows, rej):
        ci = ST.median_ci_sign([r for r in row["rhos"] if not _isnan(r)]) if row["rhos"] else None
        rj = bool(rj) and not row["untestable"]
        row.update({"holm_reject": rj,
                    "outcome": _outcome(row["pos"], row["neg"], row["rhos"], rj, row["n_ties"]),
                    "median_rho": ci[0] if ci else None, "ci": [ci[1], ci[2]] if ci else None})
        res["H12-B"][f"{e:g}"] = row
    for b in GLOBAL_BASES:
        ps, rows = [], []
        for e in EPS:
            allc = _cells(ratios, b, e, target_prefix)
            not_reached = sum(1 for r in allc.values() if r["note"] == NB1_NOTE)
            both_cens = sum(1 for r in allc.values() if r["note"] == EXCLUDED[0])
            n1c = sum(1 for r in allc.values() if r["note"] == EXCLUDED[1])
            cells = {t: r for t, r in allc.items() if r["note"] not in EXCLUDED}
            pos, neg = _signed(cells)
            untestable = (pos + neg == 0) or (b == "cheb" and not cheb[f"{e:g}"]["testable"])
            p = 1.0 if untestable else ST.sign_test([2.0] * pos + [0.5] * neg)[2]
            rows.append({"n": pos + neg, "pos": pos, "neg": neg, "p": p, "untestable": untestable,
                         "rhos": [r["rho"] for r in cells.values()],
                         "n_ties": sum(1 for r in cells.values() if r["sign"] == 0)})
            if b == "cheb":                                                   # p14 fix m3 (mandatory line)
                # p14 closure minor 2: 'reached' counts only non-excluded cells; other exclusions separately
                rows[-1]["cheb_line"] = (f"Chebyshev reached eps={e:g} in {len(cells)} cells; "
                                         f"phi_hat won {pos} / lost {neg}; not reached {not_reached}; "
                                         f"excluded both censored {both_cens}; excluded N1(c) {n1c}")
                rows[-1]["cheb_counts"] = {"reached": len(cells), "won": pos, "lost": neg,
                                           "not_reached": not_reached, "both_censored": both_cens,
                                           "n1c": n1c}
            ps.append(p)
        assert len(ps) == HOLM_FAMILY
        rej = ST.holm(ps)
        res["H12-G"][b] = {}
        for e, row, rj in zip(EPS, rows, rej):
            rj = bool(rj) and not row["untestable"]
            ci = ST.median_ci_sign([r for r in row["rhos"] if not _isnan(r)]) if row["rhos"] else None
            oc = ("not testable" if row["untestable"]
                  else _outcome(row["pos"], row["neg"], row["rhos"], rj, row["n_ties"]))
            row.update({"holm_reject": rj, "outcome": oc,
                        "label": SECONDARY_LABEL if oc == "win" else None,          # p14 fix m4
                        "median_rho": ci[0] if ci else None, "ci": [ci[1], ci[2]] if ci else None})
            res["H12-G"][b][f"{e:g}"] = row
    return res


if __name__ == "__main__":
    main()
