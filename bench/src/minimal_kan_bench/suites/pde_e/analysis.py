"""Analysis kind ``pde-separable``: the former summarize_es5.py (raw/ES5-summary.txt, byte for byte) and the
verdicts H-ES5.1 / H-ES5.2 / H-ES5.3 and the budget check, from stored (or resampled) records."""
from __future__ import annotations

from typing import Any, Dict, List

from ._summary import summarise


def _former(rec: Dict[str, Any]) -> Dict[str, Any]:
    m = dict(rec["metrics"])
    m.pop("part", None)
    m["status"] = rec["node"].get("status")
    m["error"] = rec["node"].get("error")
    return m


def analyse(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    by: Dict[str, List[Dict[str, Any]]] = {}
    order = {"spec-i": 0, "B-i": 1, "A1": 2}
    for r in sorted(records, key=lambda r: (order.get(r["method"].split(":", 1)[1], 0), r["seed"])):
        by.setdefault(r["metrics"]["part"], []).append(_former(r))
    det = by.pop("deterministic", [])
    parts = sorted(by.items(), key=lambda kv: f"ES5-{kv[0]}.json")
    text, verdicts = summarise(parts, det)
    res: Dict[str, Any] = {"kind": "pde-separable", "n_records": len(records), "n_parts": len(parts),
                           "n_deterministic": len(det), **verdicts}
    res["tables"] = {"ES5-summary.txt": text}
    res["summary"] = [f"H-ES5.1 {verdicts['H-ES5.1']['verdict']} (max E_inf {verdicts['H-ES5.1']['max_E_inf']:.3g}); "
                      f"H-ES5.2 {verdicts['H-ES5.2']['verdict']} (determined {verdicts['H-ES5.2']['determined']}); "
                      f"H-ES5.3 {verdicts['H-ES5.3']['verdict']}"]
    return res


def render(res: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, str]:
    return dict(res["tables"])
