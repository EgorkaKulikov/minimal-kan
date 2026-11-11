"""Analysis kind ``kan2-ex``: EX-summary.txt (former summarize_ex.py) byte for byte, plus the numbers behind new-kan2
sec8 tab:C-params (RBF-w column), tab:C-damped and the EC4 rows of tab:C-classes in analysis.json.

analysis.yaml: ``ec1_legacy`` (stored EC1-all.json: spec sides and EC1 summaries for N_tol), ``timing_raw`` (stored
EX2-timing.json, read only -- t_tol column), ``ex3_json`` (stored EX3-extended.json, section EX3 only formatted).
Paths absolute or relative to the repository root."""
from __future__ import annotations

import copy
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from ..ec1 import _cell as G
from ..ec1 import _pair as PR
from . import _sumlib as SL
from ._summary import summary_text

REPO = Path(__file__).resolve().parents[6]
VORDER = ["B", "CB3", "CHEB", "RBF", "RBFw", "spec+0.05", "spec-0.05", "spec_hat_n", "FOURIER", "mlp", "spec"]
TARGETS = ["f2:0.01", "f2:0.001", "ET:0.5,3", "ET:1,5", "EP:2,7", "TE:20", "es3b", "es3a:0.01", "es3c", "es3d"]


def _load(spec, key):
    p = spec.get(key)
    if not p:
        return None
    p = p if os.path.isabs(p) else str(REPO / p)
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _ex1_pairs(records):
    by = {r["target"].split(":", 1)[1]: r["metrics"] for r in records if r["method"] == "ex1:RBFw"}
    pairs, cens, ctl = [], [], []
    for ts in TARGETS:
        if ts not in by:
            continue
        m, T = by[ts], G.target(ts)
        pairs.append(dict(target=ts, par="RBFw", records=m["records"], summary=PR.summarize(m["records"], "RBFw", T)))
        if m.get("records_n"):
            rn = m["records_n"]
            s = PR.seed_median([PR.summarize([r for r in rn if r.get("seed") == q], "RBFw", T) for q in PR.SEEDS])
            pairs.append(dict(target=ts, par="RBFw_n", records=rn, summary=s))
        cens += m["censor"]
        ctl.append(m["control"])
    return pairs, cens, ctl


def ntol(ts, ec1, pairs):
    out = {}
    for q in list(ec1["pairs"]) + list(pairs):
        if q["target"] == ts:
            out[q["par"]] = {k: [v["N_tol"], v["N_tol_strict"]] for k, v in q["summary"].items()
                             if k in ("E@0.0001", "E@1e-06")}
    return out


def _steps(tr, q, tau):
    z = [next((c for c in r.get("checkpoints", []) if c[2] <= tau), None) for r in tr if r["variant"] == q]
    return SL.med(None if c is None else c[1] if c[0] == "adam" else 3000 + c[1] for c in z)


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    ec1, tim_doc, e3 = _load(spec, "ec1_legacy"), _load(spec, "timing_raw"), _load(spec, "ex3_json")
    tim = (tim_doc or {}).get("results")
    pairs, cens, ctl = _ex1_pairs(records)
    lrec = next((r["metrics"] for r in records if r["method"] == "ex2:lsq"), None)
    doc = dict(lrec["doc"]) if lrec else {}
    lq = lrec["lsq"] if lrec else []
    doc["N_tol"] = ntol("ET:1,5", ec1, pairs) if lrec else {}
    tr = sorted((dict(r["metrics"], status=r["node"].get("status", "ok"), **(
        {"error": r["node"]["error"]} if r["node"].get("error") else {})) for r in records
        if r["method"].startswith("ex2:") and r["method"] != "ex2:lsq"),
        key=lambda m: (VORDER.index(m["variant"]), m["seed"]))
    text, row, bad = summary_text(pairs, copy.deepcopy(cens), doc, lq, tr, tim, e3)
    _, cnt = SL.ex1_lines(copy.deepcopy(cens))
    res: Dict[str, Any] = {"kind": "kan2-ex", "n_ex1_pairs": len(pairs), "n_lsq": len(lq), "n_train": len(tr),
                           "integrity": "FAIL" if bad else "PASS", "N_tol_ET15": doc["N_tol"]}
    hyp = [c for c in cens if c["role"] == "hyp"]
    a4 = sum(v for k, v in cnt.items() if k.startswith("A-4"))
    res["EX1"] = {"hyp_cells": len(hyp), "counts": cnt, "verdict": text.split("EX1 verdict: ")[1].split("\n")[0],
                  "tab_C_params_rbf": {"WIN": cnt.get("WIN", 0), "ratio_below_2": a4,
                                       "not_comparable": cnt.get("not_comparable", 0), "both_fu": cnt.get("both_fu", 0),
                                       "ill_cond_rule": cnt.get("ill_cond_rule", 0), "total": len(hyp)},
                  "control_rbf_c1_max_rel": max((c["rel"] for c in ctl), default=None),
                  "c_edge": {"%s %s" % (p["target"], p["par"]): [sum(bool(r["c_edge"]) for r in p["records"]),
                                                                 len(p["records"])] for p in pairs},
                  "c_edge_total": [sum(bool(r["c_edge"]) for p in pairs for r in p["records"]),
                                   sum(len(p["records"]) for p in pairs)]}
    if row:
        cells, rec, hh, tl = row
        cols = ("E", "N_tol E@0.0001", "N_tol E@1e-06", "t_tol")
        med = {q: SL.med(r["E"] for r in tr if r["variant"] == q) for q in VORDER}
        tau = tl.get("spec_hat_n/B")
        res["EX2"] = {"columns": {k: dict(sorted(Counter(c[k] for c in cells).items())) for k in cols},
                      "recommendation_EC4": rec, "H-EC5": hh, "cells": cells, "t_tol_tau": tl, "E_median": med,
                      "e_al_dir_median": {q: SL.med(r["e_al_dir"] for r in tr if r["variant"] == q and "e_al_dir" in r)
                                          for q in SL.SPEC},
                      "tab_C_damped": {"E_spec_hat_n": med["spec_hat_n"], "E_B": med["B"],
                                       "steps_to_tau_spec_hat_n": _steps(tr, "spec_hat_n", tau),
                                       "steps_to_tau_B": _steps(tr, "B", tau),
                                       "stored_t_adam_ms": {q: 1e3 * tim[q]["med_t_adam"] for q in ("spec_hat_n", "B")}
                                       if tim else None}}
        res["EC4"] = {"coefficients_vs_RBFw": "depends on parameters" if cnt.get("WIN") and a4 else "single outcome",
                      "damped_harmonic_four_quantities": rec}
    res["tables"] = {"EX-summary.txt": text}
    res["summary"] = ["EX1 H-EC1-RBF %s %s; EX2 recommendation %s, H-EC5 %s" % (
        res["EX1"]["verdict"], cnt, res.get("EX2", {}).get("recommendation_EC4"), res.get("EX2", {}).get("H-EC5"))]
    return res


def render(res: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, str]:
    return dict(res["tables"])
