"""Declarative analysis (analysis.yaml) -> analysis.json.

    metric: rmse_test            # metric of the records (records[i]["metrics"][metric])
    aggregate: median            # over seeds within a cell: median | mean | min
    ours: T                      # method label whose error is the denominator
    rivals: [B, cheb, mlp]       # default: every other method
    band: [0.8, 1.25]            # equivalence band of the outcome rule
    alpha: 0.05

A *cell* is (target, extra factors); r = E_rival / E_ours per cell; the outcome of each rival is
``stats.outcome`` over the cells.  Cells where either side has no finite value are listed under
``missing`` and left out of the rule.  An experiment whose question is not a pairwise comparison
may provide ``analysis.py`` with ``analyse(records, spec) -> dict`` instead (it receives the same
arguments and must return a JSON-serialisable dict).
"""
from __future__ import annotations

import importlib.util
import math
import os
import statistics
from collections import defaultdict
from typing import Any, Dict, List, Optional

from .stats import outcome

__all__ = ["load_spec", "analyse_records", "analyse_dir", "cell_of"]

AGGREGATES = {"median": statistics.median, "mean": statistics.fmean, "min": min}


def load_spec(path: str) -> Dict[str, Any]:
    import yaml
    with open(path, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh) or {}
    if not isinstance(spec, dict) or "metric" not in spec:
        raise ValueError(f"{path}: analysis spec must be a mapping with at least 'metric'")
    return spec


def cell_of(rec: Dict[str, Any]) -> str:
    extra = ",".join(f"{k}={v}" for k, v in sorted((rec.get("factors") or {}).items()))
    return rec["target"] + (f"|{extra}" if extra else "")


def analyse_records(records: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    metric = spec["metric"]
    agg = AGGREGATES[spec.get("aggregate", "median")]
    vals: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    n_err = 0
    for r in records:
        if r.get("status") != "ok":
            n_err += 1
            continue
        v = (r.get("metrics") or {}).get(metric)
        if v is not None and math.isfinite(float(v)):
            vals[r["method"]][cell_of(r)].append(float(v))
    cells = sorted({c for m in vals.values() for c in m})
    table = {m: {c: (agg(v) if v else None) for c, v in sorted(cv.items())}
             for m, cv in sorted(vals.items())}
    out: Dict[str, Any] = {"metric": metric, "aggregate": spec.get("aggregate", "median"),
                           "n_records": len(records), "n_errors": n_err, "cells": cells,
                           "per_cell": table,
                           "n_seeds": {m: {c: len(v) for c, v in sorted(cv.items())}
                                       for m, cv in sorted(vals.items())}}
    ours = spec.get("ours")
    if ours is None:
        return out
    if ours not in table:
        raise ValueError(f"analysis: method {ours!r} has no finite '{metric}' values")
    rivals = spec.get("rivals") or [m for m in table if m != ours]
    band = tuple(spec.get("band", (0.8, 1.25)))
    alpha = float(spec.get("alpha", 0.05))
    comps = {}
    for rv in rivals:
        ratios, used, missing = [], [], []
        for c in cells:
            e_o, e_r = table[ours].get(c), table.get(rv, {}).get(c)
            if e_o is None or e_r is None or e_o <= 0:
                missing.append(c)
                continue
            ratios.append(e_r / e_o)
            used.append(c)
        res = outcome(ratios, band=band, alpha=alpha)
        res.update(cells=used, ratios=ratios, missing=missing)
        comps[rv] = res
    out.update(ours=ours, band=list(band), alpha=alpha, comparisons=comps)
    return out


def analyse_dir(exp_dir: str, records: Optional[List[Dict[str, Any]]] = None,
                raw_path: Optional[str] = None) -> Dict[str, Any]:
    """Analysis of an experiment directory (analysis.py wins over analysis.yaml)."""
    from .config import load_config
    from .runner import read_records
    cfg = load_config(exp_dir)
    if records is None:
        records = read_records(raw_path or cfg.raw_path)
    spec_path = os.path.join(exp_dir, "analysis.yaml")
    spec = load_spec(spec_path) if os.path.isfile(spec_path) else {"metric": cfg.metrics[0]}
    custom = os.path.join(exp_dir, "analysis.py")
    if os.path.isfile(custom):
        s = importlib.util.spec_from_file_location(f"_mkb_analysis_{cfg.name}", custom)
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
        res = mod.analyse(records, spec)
    else:
        res = analyse_records(records, spec)
    res["experiment"] = cfg.name
    return res
