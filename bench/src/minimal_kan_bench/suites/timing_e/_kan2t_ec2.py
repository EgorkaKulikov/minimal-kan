"""EC2-t part of the analysis kind ``kan2-step-time``: the time columns of the former ``summarize_ec2.py``
(``raw/EC2-summary.txt``) and the verdict H-EC2a, from the stored EC2t-<cfg>.json runs.

Times are only re-aggregated (medians / quartiles of the stored repeats, ratios to B); the stored
``t_tol`` per seed (= s_adam t_A + k_L t_L) is recomputed from the stored training records of EC2 and the
stored medians as a consistency check (non-time inputs s_adam, k_lbfgs, reached).
"""
from __future__ import annotations

import math
import statistics as st
from typing import Any, Dict, List

CF = ("f2e2", "ET15", "EP27", "P1k2", "P2m2")
CF2 = ("P1k2", "P2m2")
H_MAX = 1.10                                            # H-EC2a: spec/B Adam-step median ratio <= 1.10


def g(x: float) -> str:
    return "%.3g" % x


def qs(x: List[float]) -> str:
    q = st.quantiles(x, n=4)
    return "%s[%s,%s]" % (g(st.median(x)), g(q[0]), g(q[2]))


def ora(c: str, v: str) -> bool:
    return v == "spec" or (v == "spec_hat" and c in ("ET15", "EP27"))


def rel(a, b) -> float:
    if a is None or b is None:
        return 0.0 if a is b else math.inf
    return 0.0 if a == b else abs(a - b) / max(abs(a), abs(b))


def runs(records) -> Dict[str, Dict[str, Any]]:
    """{cfg: {'meta': run_meta, 'res': {variant: former per-variant dict}}} from the ec2t-step records."""
    T: Dict[str, Dict[str, Any]] = {}
    for r in records:
        if r.get("method_name") != "ec2t-step" or r.get("status") != "ok":
            continue
        f = r["factors"]
        m = dict(r["metrics"])
        t = T.setdefault(f["cfg"], {"meta": m.pop("run_meta"), "res": {}})
        m.pop("run_meta", None)
        t["res"][f["variant"]] = m
    return T


def per_variant(tr: Dict[str, Any], tb: Dict[str, Any]) -> Dict[str, Any]:
    ev = [a / max(k, 1) for a, k in zip(tr["t_lbfgs"], tr["func_evals"])]
    mb_a, mb_e = st.median(tb["t_adam"]), st.median(a / max(k, 1) for a, k in zip(tb["t_lbfgs"], tb["func_evals"]))
    out = dict(med_t_adam=st.median(tr["t_adam"]), med_t_lbfgs=st.median(tr["t_lbfgs"]), med_t_eval=st.median(ev),
               n_repeats=len(tr["t_adam"]), func_evals_median=st.median(tr["func_evals"]))
    out["ratio_adam_vs_B"] = out["med_t_adam"] / mb_a
    out["ratio_eval_vs_B"] = out["med_t_eval"] / mb_e
    out["stored_medians_max_rel"] = max(rel(out[k], tr[k]) for k in ("med_t_adam", "med_t_lbfgs", "med_t_eval"))
    out["t_tol_median"] = (tr.get("t_tol") or {}).get("median")
    out["_text"] = "%s | %s %.2f | %s %.2f" % (
        "-" if out["t_tol_median"] is None else g(out["t_tol_median"]), qs([1e3 * x for x in tr["t_adam"]]),
        out["ratio_adam_vs_B"], qs([1e3 * x for x in ev]), out["ratio_eval_vs_B"])
    return out


def t_tol_check(tr: Dict[str, Any], train: Dict[str, Any] | None) -> Dict[str, Any]:
    """Recompute the stored t_tol of one variant from its stored training records and the stored medians."""
    s = tr.get("t_tol")
    if s is None or train is None:
        return {"checked": False}
    recs = train["records"]
    per = [r["s_adam"] * tr["med_t_adam"] + r["k_lbfgs"] * tr["med_t_lbfgs"] for r in recs if r["reached"]]
    return {"checked": True, "n": len(recs), "n_reached": len(per), "same_n": (s["n"], s["n_reached"]) == (
        len(recs), len(per)), "max_rel": max([rel(a, b) for a, b in zip(per, s["per_seed"])] + [
            rel(st.median(per) if per else None, s["median"])])}


def analyse_ec2(records, train: Dict[tuple, Dict[str, Any]]) -> Dict[str, Any]:
    T = runs(records)
    lines = ["timing parts %d (plan 5)" % len(T),
             "timing others_after %s; timing torch threads %s" % (
                 sorted({str(T[c]["meta"]["other_processes_after"]) for c in T}),
                 sorted({T[c]["meta"]["torch_num_threads"] for c in T}))]
    cells: Dict[str, Dict[str, Any]] = {}
    for c in CF:
        if c not in T:
            continue
        res = T[c]["res"]
        lines += ["== %s" % c, "var t_tol_med,s | Adam step ms med[q1,q3] /B | LBFGS eval ms /B"]
        cells[c] = {}
        for v in sorted(res):
            pv = per_variant(res[v], res["B"])
            pv["t_tol_check"] = t_tol_check(res[v], train.get((c, v)))
            lines.append("%s%s %s" % (v, "*" if ora(c, v) else "", pv.pop("_text")))
            cells[c][v] = pv
    lines.append("== H-EC2a: spec/B Adam-step median ratio <=1.10 in every [2,R,1] cell")
    ref, hc = False, {}
    for c in CF2:
        h = T[c]["meta"]["H_EC2a"]
        r = cells[c]["spec"]["ratio_adam_vs_B"]
        hc[c] = dict(ratio_adam=r, ratio_lbfgs_eval=cells[c]["spec"]["ratio_eval_vs_B"], stored=h,
                     stored_max_rel=max(rel(r, h["ratio_adam"]),
                                        rel(cells[c]["spec"]["ratio_eval_vs_B"], h["ratio_lbfgs_eval"])),
                     refuted=r > H_MAX)
        ref |= r > H_MAX
        lines.append("%s ratio_adam %.3f ratio_lbfgs_eval %.3f" % (c, r, hc[c]["ratio_lbfgs_eval"]))
    verdict = "REFUTED" if ref else "not refuted"
    lines.append("H-EC2a: %s" % verdict)
    ratio11 = {c: cells[c]["spec"]["ratio_adam_vs_B"] for c in CF if c in cells and c not in CF2}
    return {"cells": cells, "H-EC2a": {"verdict": verdict, "threshold": H_MAX, "cells": hc},
            "spec_over_B_adam": {"[2,R,1]": {c: hc[c]["ratio_adam"] for c in CF2}, "[1,1]": ratio11},
            "text": "\n".join(lines) + "\n"}

