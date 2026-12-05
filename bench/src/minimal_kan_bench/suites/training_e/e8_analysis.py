"""Analysis kind ``shape-estimation`` (former E8): the former raw files rebuilt from the cells, the aggregates of
``run_e810_fixups`` part A (true median), the cost summary, the ratio stability of part C, and the statements of
the manuscript (sec6-r1-bspline.tex: Q1 median / max deviation, practicality gain range and median, Q2 converged
counts).  Verdict wording from the docstring of ``run_e8_shape.py``; no new hypotheses.
"""
from __future__ import annotations

import statistics as st
from typing import Any, Dict, List

from ._e8_targets import FAIL_CASES, Q1_CASES, Q2_CASES

__all__ = ["analyse"]


def _name(kind, sh) -> str:
    return kind if sh is None else f"{kind}({sh:g})"


def _collect(records: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    P: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        if r.get("status") != "ok":
            continue
        f = dict(r.get("factors") or {})
        row = dict(f, family=r["method"], target=r["target"][3:], **(r.get("metrics") or {}))
        P.setdefault(f["part"], []).append(row)
    return P


def _order(rows, cases, keys):
    pos = {(_name(k, s), f): i for i, (k, s, f) in enumerate(cases)}
    return sorted(rows, key=lambda r: (pos.get((r["target"], r["family"]), 99),) + tuple(r[k] for k in keys))


def _agg(v: List[float]) -> Dict[str, Any]:
    s = sorted(v)
    return {"n": len(s), "median": st.median(s), "upper_central": s[len(s) // 2], "max": max(s), "min": min(s)}


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    P = _collect(records)
    true = {_name(k, s): s for k, s, _ in Q1_CASES + Q2_CASES}
    res: Dict[str, Any] = {"kind": "shape-estimation"}
    res["grad_path"] = {r["family"]: {k: r[k] for k in ("grad", "fd", "rel_err", "cache_in_graph", "passes")}
                        for r in sorted(P.get("grad", []), key=lambda r: r["family"])}
    q1 = [{"target": r["target"], "family": r["family"], "n": r["n"], "seed": r["seed"], "true": true[r["target"]],
           **{k: r[k] for k in ("est", "rel_dev", "e_val", "e_test", "n_evals", "n_rejected")}}
          for r in _order(P.get("q1", []), Q1_CASES, ("n", "seed"))]
    q2_keys = ("start_gh", "final_gh", "physical", "rmse", "seconds", "edge", "n_params", "rel_dev")
    q2 = [{"target": r["target"], "family": r["family"], "n": r["n"], "seed": r["seed"], "true": true[r["target"]],
           **{k: r[k] for k in q2_keys}}
          for r in _order(P.get("q2", []), Q2_CASES, ("n", "start", "seed"))]
    prac_keys = ("gamma_hat", "e_baseline", "e_est", "e_true", "gain_vs_baseline", "loss_vs_oracle")
    prac = [{"target": r["target"], "n": r["n"], **{k: r[k] for k in prac_keys}}
            for r in _order(P.get("prac", []), Q2_CASES, ("n",))]
    fail = []
    for r in _order(P.get("fail", []), FAIL_CASES, ("n",)):
        keys = ("est", "error") if r.get("est") is None else ("est", "gh", "e_test", "e_baseline", "gain", "edge")
        fail.append({"target": r["target"], "family": r["family"], "n": r["n"], **{k: r.get(k) for k in keys}})
    res.update(q1_two_stage=q1, q2_joint=q2, practicality=prac, failure_modes=fail)
    cost = {}
    if P.get("cost"):
        cost["t_lsq_ms"] = P["cost"][0]["t_lsq_ms"]
    if q1:
        cost["n_evals_median"] = sorted(r["n_evals"] for r in q1)[len(q1) // 2]
    if q2:
        cost["joint_seconds_median"] = sorted(r["seconds"] for r in q2)[len(q2) // 2]
    res["cost"] = cost
    A: Dict[str, Any] = {}
    if q1:
        A["q1_two_stage"] = _agg([r["rel_dev"] for r in q1])
    if q2:
        A["q2_joint"] = _agg([r["rel_dev"] for r in q2])
    if q1:
        A["n_evals_median"] = st.median(sorted(r["n_evals"] for r in q1))
    if q2:
        A["q2_converged"] = sum(1 for r in q2 if r["rel_dev"] < 0.05)
    res["A_e8_aggregates"] = A
    labs = ("B", "T(g=4)", "cubic", "fourier", "chebyshev")
    cg = [{"n_eval": r["n_eval"], **{k: r[k] for k in labs}} for r in sorted(P.get("cgrid", []),
                                                                            key=lambda r: r["n_eval"])]
    res["C_eval_grid"] = cg
    res["C_ratio_stability"] = [c["fourier"] / c["B"] for c in cg]
    res["D_layer_scan"] = []
    res["E_grad_decay"] = [{k: r[k] for k in ("theta", "value", "edge", "grad")}
                           for r in sorted(P.get("decay", []), key=lambda r: r["theta"])]
    res["B_H1_multiseed"] = [{"d": r["d"], "epochs": r["epochs"], **{k: r[k] for k in
                                                                     ("e0", "median", "min", "max", "spread", "all")}}
                             for r in sorted(P.get("e10h1", []), key=lambda r: (r["d"], r["epochs"]))]
    res["statements"] = _statements(res)
    return res


def _statements(res: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    A = res["A_e8_aggregates"]
    if "q1_two_stage" in A:
        out["q1_rel_dev_median"] = A["q1_two_stage"]["median"]
        out["q1_rel_dev_max"] = A["q1_two_stage"]["max"]
    g = [r["gain_vs_baseline"] for r in res["practicality"] if r["gain_vs_baseline"] is not None]
    if g:
        out["practicality_gain_min"], out["practicality_gain_max"] = min(g), max(g)
        out["practicality_gain_median"] = st.median(g)
        out["practicality_all_above_baseline"] = all(x > 1.0 for x in g)
    q2 = res["q2_joint"]
    if q2:
        out["q2_converged"] = A["q2_converged"]
        for fam in ("T", "H"):
            sub = [r for r in q2 if r["family"] == fam]
            out[f"q2_converged_{fam}"] = [sum(1 for r in sub if r["rel_dev"] < 0.05), len(sub)]
    fm = res["failure_modes"]
    out["failure_at_range_edge"] = sum(1 for r in fm if r.get("edge") in ("\u043d\u0438\u0437", "\u0432\u0435\u0440\u0445"))
    out["failure_total"] = len(fm)
    out["grad_path_passes"] = all(bool(r["passes"]) for r in res["grad_path"].values())
    return out
