"""Analysis kind ``edge-structure``: the former summaries of EC3 (summarize_ec3.py -> EC3-summary.txt),
EC3x (ec3_sep_extended.py -> EC3-sep-extended.txt) and EX3 (ex3_extended.py -> EX3-extended.txt / .json,
EX3 section of EX-summary.txt) from stored (or resampled) records; verdicts H-EC3a / H-EC3b / H-EC3y.

analysis.yaml: ``former_log`` = {parts, rc_nonzero} of the former batch log raw/logs/ec-all.log (not in
the repository; header line of EC3-summary.txt), ``validator_dir`` = directory of the seed-1 validator
probe texts (relative to the repository root)."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from . import _sum_ec3, _sum_ex3, _sum_sepx

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 5))


def _former(rec: Dict[str, Any]) -> Dict[str, Any]:
    m = dict(rec["metrics"])
    m.pop("part", None)
    m["status"] = rec["node"].get("status")
    m["error"] = rec["node"].get("error")
    return m


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    runs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {"EC3": {}, "EC3x": {}, "EX3": {}}
    for r in records:
        runs[r["factors"]["run"]].setdefault(r["metrics"]["part"], []).append(_former(r))
    ec3 = sorted(runs["EC3"].items(), key=lambda kv: f"EC3-{kv[0]}.json")
    fl = spec.get("former_log") or {}
    rc = {f"p{i}": "0" for i in range(int(fl.get("parts", 0)) - len(fl.get("rc_nonzero", [])))}
    rc.update({k: "1" for k in fl.get("rc_nonzero", [])})
    t_ec3, v_ec3 = _sum_ec3.summarise(ec3, rc)
    recs = {f"EC3-{p}": rs for p, rs in ec3}
    x = {p.rsplit("_", 1)[1]: rs for p, rs in runs["EC3x"].items()}
    ckpt = sorted(os.path.basename(r["edges_npz"]) for rs in x.values() for r in rs[:1] if r.get("edges_npz"))
    vdir = os.path.join(REPO, spec.get("validator_dir", "experiments/kan2/raw/ec3-val"))
    t_sep, sepx = _sum_sepx.summarise(recs, x, ckpt, vdir)
    ec3_E: Dict[Any, Dict[Any, float]] = {}
    for _, rs in ec3:
        for r in rs:
            ec3_E.setdefault((r["target"], r["arch_key"], r["variant"]), {})[r["seed"]] = r["E"]
    ex3 = sorted(runs["EX3"].items(), key=lambda kv: f"EC3x-{kv[0]}.json")
    t_ex3, doc, ex_lines, v_ex3 = _sum_ex3.summarise(ex3, ec3_E)
    res: Dict[str, Any] = {"kind": "edge-structure", "n_records": len(records),
                           "n_ec3": sum(map(len, runs["EC3"].values())), "n_ec3x": sum(map(len, runs["EC3x"].values())),
                           "n_ex3": sum(map(len, runs["EX3"].values())), **v_ec3, "H-EC3y": v_ex3, "EC3x": sepx}
    res["tables"] = {"EC3-summary.txt": t_ec3, "EC3-sep-extended.txt": t_sep, "EX3-extended.txt": t_ex3,
                     "EX3-extended.json": json.dumps(doc, indent=1), "EX-summary-EX3.txt": "\n".join(ex_lines) + "\n"}
    a, b = v_ec3["H-EC3a main"], v_ec3["H-EC3b main"]
    res["summary"] = [f"H-EC3a [E<=1e-3]: testable {a['testable']}/6, fails {a['fails']}, holds {a['holds']}; "
                      f"H-EC3b [E<=1e-3]: {b['verdict']} (testable {b['testable']}/12); "
                      f"H-EC3y: {v_ex3['H']} (testable {v_ex3['testable']}); EX3 E vs EC3: equal {v_ex3['equal_E']}, "
                      f"differ {v_ex3['differ_E']}"]
    return res


def render(res: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, str]:
    return dict(res["tables"])
