"""Analysis kind ``ec1-param-count``: EC1-summary.txt (former summarize_ec1.py) from the pair records, plus the
H-EC1 verdict, counts and the fragile cell (ET:0.5,3 spec+0.05 vs B, E@1e-4; A-29 (d)) in analysis.json."""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

from . import _cell as G
from . import _pair as PR
from ._summary import summary, english_summary

FRAGILE = ("ET:0.5,3", "spec+0.05", "B", "E@0.0001")


def _pairs(records: List[Dict[str, Any]]):
    from . import pairs_plan
    by = {(r["target"].split(":", 1)[1], r["method"].split(":", 1)[1]): r for r in records
          if r.get("status") == "ok"}
    meta = next((r["metrics"]["former_run"] for r in records if "former_run" in r.get("metrics", {})), None)
    P = []
    for ts, par in pairs_plan():
        r = by.get((ts, par))
        if r is None:
            continue
        T = G.target(ts)
        recs = r["metrics"]["records"]
        P.append(dict(target=ts, par=par, records=recs, dense_n=r["metrics"].get("dense_n", {}),
                      summary=PR.summarize(recs, G.KIND[par], T)))
    return P, meta, len(by)


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    P, meta, n = _pairs(records)
    partial = meta["partial"] if meta else False
    lines, cens = summary(P, G.LEVELS, partial, meta["censor"] if meta else [], spec.get("forecast_p4", ""))
    if not meta:                                    # fresh run: no stored censor; line 1-2 describe this run
        lines, cens = summary(P, G.LEVELS, partial, cens, spec.get("forecast_p4", ""))
    H = [e for e in cens if e["role"] == "hyp"]
    K = [e for e in H if not e["excl"]]
    F = [[e["target"], e["spec"], e["X"], e["metric"]] for e in K if e["outcome"] == "A-4"]
    fr = next(e for e in cens if (e["target"], e["spec"], e["X"], e["metric"]) == FRAGILE)
    pf = next(p for p in P if (p["target"], p["par"]) == FRAGILE[:2])
    dz = {int(k.split(":")[0]): v["E"] for k, v in pf["dense_n"].items() if int(k.split(":")[0]) < 30}
    res: Dict[str, Any] = {
        "kind": "ec1-param-count", "n_pairs": n,
        "H-EC1": {"cells": len(H), "counts": dict(sorted(Counter(e["excl"] or e["outcome"] for e in H).items())),
                  "kept": len(K), "verdict": "REFUTED" if F else "not refuted", "refuting_cells": F},
        "fragile_cell": {"cell": list(FRAGILE), "N_s": fr["N_s"], "N_x": fr["N_x"], "dense": fr.get("dense"),
                         "outcome_scan": fr.get("outcome_scan"), "outcome": fr["outcome"],
                         "E_dense_spec": {str(k): dz[k] for k in sorted(dz)},
                         "tau_excess_at_22": dz[22] / 1e-4 - 1 if 22 in dz else None},
        "tables": {"EC1-summary.txt": "\n".join(lines) + "\n"}}
    res["summary"] = [f"EC1: {n} pairs; H-EC1 {res['H-EC1']['verdict']} ({len(F)} cells); "
                      f"fragile cell outcome {fr['outcome']} (dense {fr.get('dense')})"]
    return res


def render(res: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, str]:
    return {name: english_summary(text) for name, text in res["tables"].items()}
