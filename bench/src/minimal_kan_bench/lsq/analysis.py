"""Analysis of a least-squares parameter sweep (protocol T-ML-12, mode L; r9-r14 rules).

Ported verbatim from ``experiments/paper-ml/T-ML-12/scripts/analyse_tml12_L.py`` (statistics from
``minimal_kan_bench.stats``, identical to the former grant_bench.stats). ``analyse(nodes, hypotheses=True)``
returns the dict that the former script wrote to ``raw/L/<mode>-analysis.json``: P_eps per cell (M4) with the
nearest grid node (m1), ratios and censoring (M3, N1(c), NB1, m-b), K_eff (M2), cond2_nz (reported only),
rank / K (M-B), sweep states (M-A), the Chebyshev testability rule (NB1) and, with ``hypotheses``, the
superseded r9 H12 and the r14 hypotheses H12-B (headline) and H12-G (secondary).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict

from .. import stats as ST
from ..analysis import register_analysis
from . import peps as PE
from . import sweep as ML
from . import tables as _tables

__all__ = ["analyse", "group", "load", "BASES", "EPS", "LOCAL_BASES", "GLOBAL_BASES"]

BASES = ("B", "bspl3", "cheb", "fourier", "fourier_per", "rbf")   # r10: fourier_per declared
N_CHEB_MIN = 7      # r11 (NB1): H(cheb, eps) testable only with >= 7 class-C cells
EPS = (1e-3, 1e-5)


def load(path):
    """Node rows of a JSONL file (``common.jsonl.read_records``: closed file, blank lines skipped)."""
    from ..common.jsonl import read_records
    return group(read_records(path))


def group(rows):
    """{(target, method): node rows sorted by P_budget}."""
    by = defaultdict(list)
    for r in rows:
        by[(r["target"], r["method"])].append(r)
    for k in by:
        by[k].sort(key=lambda r: r["P_budget"])
    return by


def sweep_state(nodes, dim, final_seeds=None):
    """r12 (M-A): 'complete' | 'stopped' | 'partial'."""
    hist = [n.get("final", []) if n.get("status") == "ok" else [] for n in nodes]
    return ML.sweep_state([n["P_budget"] for n in nodes], hist, dim, final_seeds=final_seeds)


def _observed_seeds(nodes):
    return {f["seed"] for n in nodes if n.get("status") == "ok" for f in n.get("final", [])}


def curves(nodes, dim, final_seeds=None):
    """Build each seed curve on the declared budget grid, inserting None at every missing node.

    Only a genuinely stopped prefix can omit the remaining budget nodes. Missing or invalid seed
    results count as failures, and are never silently removed from the denominator.
    """
    grid = ML.p_grid(dim)
    seeds = sorted(set(final_seeds) if final_seeds is not None else
                   (_observed_seeds(nodes) or set(ML.FINAL_SEEDS)))
    by_p = {}
    for n in nodes:
        p = n["P_budget"]
        if p not in grid or p in by_p:
            raise ValueError(f"invalid or duplicate sweep budget {p}")
        rows = n.get("final", []) if n.get("status") == "ok" else []
        by_seed = {f["seed"]: f for f in rows}
        if len(by_seed) != len(rows) or not set(by_seed) <= set(seeds):
            raise ValueError(f"invalid or duplicate final seeds at budget {p}")
        by_p[p] = by_seed
    ordered = sorted(nodes, key=lambda n: n["P_budget"])
    state = sweep_state(ordered, dim, final_seeds=seeds)
    budgets = grid[:len(nodes)] if state == "stopped" else grid
    out = {}
    for seed in seeds:
        cv = []
        for p in budgets:
            f = by_p.get(p, {}).get(seed)
            cv.append((p, f["rmse"] if f is not None and ML.counts(f, math.inf) else None))
        out[seed] = (cv, True)
    return out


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
            p = 1.0 if untestable else ST.sign_test_ratios([2.0] * pos + [0.5] * neg)[2]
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
    ci = ST.median_ci_sign_tuple([r for r in rhos if not _isnan(r)]) if rhos else None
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
        p = 1.0 if untestable else ST.sign_test_ratios([2.0] * pos + [0.5] * neg)[2]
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
        ci = ST.median_ci_sign_tuple([r for r in row["rhos"] if not _isnan(r)]) if row["rhos"] else None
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
            p = 1.0 if untestable else ST.sign_test_ratios([2.0] * pos + [0.5] * neg)[2]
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
            ci = ST.median_ci_sign_tuple([r for r in row["rhos"] if not _isnan(r)]) if row["rhos"] else None
            oc = ("not testable" if row["untestable"]
                  else _outcome(row["pos"], row["neg"], row["rhos"], rj, row["n_ties"]))
            row.update({"holm_reject": rj, "outcome": oc,
                        "label": SECONDARY_LABEL if oc == "win" else None,          # p14 fix m4
                        "median_rho": ci[0] if ci else None, "ci": [ci[1], ci[2]] if ci else None})
            res["H12-G"][b][f"{e:g}"] = row
    return res




def analyse(rows, hypotheses_flag: bool = True, final_seeds=None):
    """Analysis dict of node rows (former ``main`` without printing and file output)."""
    final_seeds = sorted(set(final_seeds) if final_seeds is not None else
                         (_observed_seeds(rows) or set(ML.FINAL_SEEDS)))
    by = group(rows)
    targets = sorted({t for t, _ in by})
    res = {"cells": {}, "ratios": {}, "k_eff": {}, "cond": {}, "m1": {}, "rank": {}, "state": {}}
    for cond_key in ("cond2_nz",):
        for t in targets:
            for m in {mm for tt, mm in by if tt == t}:
                nodes = by[(t, m)]
                dim = 2 if nodes[0]["cls"] == "additive" else 1
                for eps in EPS:
                    cv = curves(nodes, dim, final_seeds=final_seeds)
                    pe = [PE.p_eps(c, eps, comp) for c, comp in cv.values()]
                    med = PE.median([x.value for x in pe])
                    res["cells"][f"{cond_key}|{t}|{m}|{eps:g}"] = {
                        "median": med, "node": ML.node_at_or_above(med, dim),
                        "censored": sum(x.censored for x in pe), "n": len(pe),
                        "has_fail": sum(x.has_fail for x in pe),
                        "pe": [[x.value, x.p_low, x.p_high, x.censored, x.at_first_node,
                                x.has_fail] for x in pe]}
            dim_t = 2 if (t, "phi_hat") in by and by[(t, "phi_hat")][0]["cls"] == "additive" else 1
            pmax = ML.P_MAX[dim_t] if (t, "phi_hat") in by else None
            for b in BASES:
                for eps in EPS:
                    kp, kb = f"{cond_key}|{t}|phi_hat|{eps:g}", f"{cond_key}|{t}|{b}|{eps:g}"
                    if kp in res["cells"] and kb in res["cells"]:
                        mk = lambda c: [PE.PEps(*v) for v in res["cells"][c]["pe"]]  # noqa: E731
                        r = PE.ratio(mk(kp), mk(kb), pmax, grid=ML.p_grid(dim_t),
                                     exclude_censored_base=(b == "cheb"))
                        res["ratios"][f"{cond_key}|{t}|{b}|{eps:g}"] = r.__dict__
    for (t, m), nodes in by.items():
        res["k_eff"][f"{t}|{m}"] = [(n["P_budget"], n.get("K_eff"), n.get("n_admissible"))
                                    for n in nodes]
        res["cond"][f"{t}|{m}"] = [(n["P_budget"], max((f.get("cond2_nz") or 0 for f in n.get("final", [])), default=None))
                                   for n in nodes if n.get("status") == "ok"]
        res["rank"][f"{t}|{m}"] = rank_rows(nodes)
        res["state"][f"{t}|{m}"] = sweep_state(nodes, 2 if nodes[0]["cls"] == "additive" else 1, final_seeds=final_seeds)
        if m == "phi_hat":
            res["m1"][t] = [(n["P_budget"], [e["val"] for e in n["sel_log"]][-6:])
                            for n in nodes if n.get("status") == "ok"]
    res["cheb_testable"] = cheb_testable(res["ratios"])
    res["fail_noncensored"] = fail_noncensored(res["cells"])
    if hypotheses_flag:
        res["hypotheses"] = hypotheses(res["ratios"], res["cheb_testable"])
        res["hypotheses_p14"] = hypotheses_p14(res["ratios"], res["cheb_testable"])
    return json.loads(json.dumps(res, default=float))   # JSON normal form (tuples -> lists, numpy -> float)


def analyse_records(records, spec=None):
    """Bench entry point (analysis.yaml ``kind: lsq-sweep``): records of the ``lsq-sweep`` task -> analysis.

    spec keys: ``hypotheses`` (default true).  The result is the former analysis dict plus ``kind``,
    ``n_nodes`` and printable ``summary`` lines (headline outcomes)."""
    spec = spec or {}
    rows = [r["node"] for r in records if r.get("status") == "ok" and "node" in r]
    final_seeds = spec.get("final_seeds")
    if final_seeds is None and spec.get("_exp_dir"):
        from ..config import load_config
        cfg = load_config(spec["_exp_dir"])
        final_seeds = tuple(int(s) for s in cfg.task_params.get("final_seeds", cfg.seeds.data))
    res = analyse(rows, hypotheses_flag=bool(spec.get("hypotheses", True)), final_seeds=final_seeds)
    res["kind"] = "lsq-sweep"
    res["n_nodes"] = len(rows)
    summary = []
    for eps, x in (res.get("hypotheses_p14") or {}).get("H12-B", {}).items():
        summary.append(f"H12-B({eps}): n={x['n']} pos={x['pos']} neg={x['neg']} p={x['p']:.4g} "
                       f"outcome={x['outcome']}")
    for b, d in (res.get("hypotheses_p14") or {}).get("H12-G", {}).items():
        for eps, x in d.items():
            summary.append(f"H12-G {b}({eps}): n={x['n']} pos={x['pos']} neg={x['neg']} outcome={x['outcome']}")
    res["summary"] = summary
    return res


register_analysis("lsq-sweep", analyse_records, _tables.render)
