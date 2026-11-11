"""Comparison of results with stored copies: numbers with a relative tolerance, verdicts exactly.

``compare_json(a, b, rtol)`` walks two JSON trees and reports every numeric leaf that differs by
more than ``rtol`` (relative, with an absolute floor ``atol`` for values near zero), every string
leaf that differs (verdicts, labels) and every structural difference.  Keys matching ``ignore``
(timing, provenance, utc, versions) are skipped.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Optional

__all__ = ["compare_json", "compare_records", "record_key", "DEFAULT_IGNORE", "rel_diff"]

DEFAULT_IGNORE = (r"^timing$", r"^seconds$", r"^s_per_epoch$", r"^wall_s$", r"^utc$",
                  r"^versions$", r"^provenance$", r"^traceback$", r"^curve$", r"^experiment$",
                  r"^t_fit$", r"^t_select$")


def rel_diff(a: float, b: float, atol: float = 0.0) -> float:
    if a == b or (math.isnan(a) and math.isnan(b)):
        return 0.0
    if not (math.isfinite(a) and math.isfinite(b)):
        return math.inf
    d = abs(a - b)
    if d <= atol:
        return 0.0
    return d / max(abs(a), abs(b))


def compare_json(a: Any, b: Any, rtol: float = 1e-6, atol: float = 1e-300,
                 ignore: Iterable[str] = DEFAULT_IGNORE, path: str = "") -> List[Dict[str, Any]]:
    pats = [re.compile(p) for p in ignore]
    out: List[Dict[str, Any]] = []

    def walk(x: Any, y: Any, p: str) -> None:
        if isinstance(x, bool) or isinstance(y, bool):
            if x != y:
                out.append({"path": p, "kind": "value", "a": x, "b": y})
            return
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            r = rel_diff(float(x), float(y), atol)
            if r > rtol:
                out.append({"path": p, "kind": "number", "a": x, "b": y, "rel": r})
            return
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if any(pt.search(str(k)) for pt in pats):
                    continue
                q = f"{p}.{k}" if p else str(k)
                if k not in x or k not in y:
                    out.append({"path": q, "kind": "missing", "in": "b" if k not in x else "a"})
                else:
                    walk(x[k], y[k], q)
            return
        if isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                out.append({"path": p, "kind": "length", "a": len(x), "b": len(y)})
                return
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{p}[{i}]")
            return
        if x != y:
            out.append({"path": p, "kind": "value", "a": x, "b": y})

    walk(a, b, path)
    return out


def record_key(r: Dict[str, Any]) -> tuple:
    """(cell, seed) of a record, plus the step of a sequential task."""
    return (r["cell"], r["seed"]) + ((r["step"],) if "step" in r else ())


def compare_records(stored: List[Dict[str, Any]], fresh: List[Dict[str, Any]], rtol: float = 1e-6,
                    fields: Optional[Iterable[str]] = ("metrics",), atol: float = 1e-300,
                    ignore: Iterable[str] = DEFAULT_IGNORE) -> Dict[str, Any]:
    """Match fresh records to stored ones by (cell, seed[, step]) and compare the given fields.

    ``atol``: absolute floor below which numeric differences are not counted (default: none)."""
    idx = {record_key(r): r for r in stored if r.get("status") == "ok"}
    diffs, unmatched, max_rel = [], [], 0.0
    for r in fresh:
        key = record_key(r)
        s = idx.get(key)
        if s is None:
            unmatched.append(key)
            continue
        if r.get("status") != "ok":
            diffs.append({"cell": key[0], "seed": key[1], "kind": "status", "b": r.get("error")})
            continue
        for f in fields or ():
            for d in compare_json(s.get(f), r.get(f), rtol=rtol, atol=atol, ignore=ignore, path=f):
                d.update(cell=key[0], seed=key[1], **({"step": key[2]} if len(key) > 2 else {}))
                diffs.append(d)
            for d in compare_json(s.get(f), r.get(f), rtol=0.0, atol=atol, ignore=ignore, path=f):
                if d.get("kind") == "number":
                    max_rel = max(max_rel, d["rel"])
    return {"compared": len(fresh) - len(unmatched), "unmatched": unmatched, "diffs": diffs,
            "max_rel": max_rel, "ok": not diffs and not unmatched}
