"""Declarative analysis (analysis.yaml) -> analysis.json.

    metric: rmse_test            # metric of the records (records[i]["metrics"][metric])
    aggregate: median            # over seeds within a cell: median | mean | min
    ours: T                      # method label whose error is the denominator
    rivals: [B, cheb, mlp]       # default: every other method
    band: [0.8, 1.25]            # equivalence band of the outcome rule
    alpha: 0.05

A *cell* is (target, extra factors); r = E_rival / E_ours per cell; the outcome of each rival is
``stats.outcome`` over the cells.  Cells where either side has no finite value are listed under
``missing`` and left out of the rule.  An exact fit is decisive: E_ours = 0 < E_rival gives r = inf (a
win), E_rival = 0 < E_ours gives r = 0 (a loss); both zero is a tie (r = 1).  A rival that is not a
method of the records is an error.  An experiment whose question is not a pairwise comparison
may provide ``analysis.py`` with ``analyse(records, spec) -> dict`` instead (it receives the same
arguments and must return a JSON-serialisable dict).
"""
from __future__ import annotations

import importlib.util
import math
import os
import statistics
import warnings
from collections import defaultdict
from typing import Any, Dict, List, Optional

from .stats import outcome

__all__ = ["load_spec", "analyse_records", "analyse_dir", "cell_of", "experiment_records", "extra_tables",
           "register_analysis", "ANALYSIS_KINDS"]

AGGREGATES = {"median": statistics.median, "mean": statistics.fmean, "min": min}


def load_spec(path: str) -> Dict[str, Any]:
    import yaml
    with open(path, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh) or {}
    if not isinstance(spec, dict) or ("metric" not in spec and "kind" not in spec):
        raise ValueError(f"{path}: analysis spec must be a mapping with 'metric' (or a built-in 'kind')")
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
    unknown = [rv for rv in rivals if rv not in table]
    if unknown:
        raise ValueError(f"analysis: rivals {unknown} have no finite '{metric}' values "
                         f"(methods: {sorted(table)})")
    band = tuple(spec.get("band", (0.8, 1.25)))
    alpha = float(spec.get("alpha", 0.05))
    comps = {}
    for rv in rivals:
        ratios, used, missing = [], [], []
        for c in cells:
            e_o, e_r = table[ours].get(c), table[rv].get(c)
            if e_o is None or e_r is None or e_o < 0 or e_r < 0:
                missing.append(c)
                continue
            ratios.append(_ratio(e_r, e_o))
            used.append(c)
        res = outcome(ratios, band=band, alpha=alpha)
        res.update(cells=used, ratios=ratios, missing=missing)
        comps[rv] = res
    out.update(ours=ours, band=list(band), alpha=alpha, comparisons=comps)
    return out


def _ratio(e_r: float, e_o: float) -> float:
    """E_rival / E_ours with exact fits: 0/0 = 1 (tie), x/0 = inf (ours exact)."""
    if e_o == 0:
        return 1.0 if e_r == 0 else math.inf
    return e_r / e_o


def experiment_records(cfg, raw_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Records of an experiment: stored records of the task (e.g. a former raw format, read in place)
    overlaid by results/raw (a record with the same (cell, seed[, step]) key replaces the stored one).
    Hashed raw records must match a job of the current configuration, as in runner resume. Unhashed
    historical records retain their legacy key-only semantics.
    """
    from .common.jsonl import read_records
    from .compare import record_key
    from .tasks.base import get_task
    task = get_task(cfg)
    merged: Dict[tuple, Dict[str, Any]] = {}
    for r in task.stored_records():
        merged[record_key(r)] = r
    raw = read_records(raw_path or cfg.raw_path)
    current = {}
    if any(r.get("job_hash") for r in raw):
        from .runner import job_hash

        current = {(cell.key, seed): job_hash(cfg, cell) for cell, seed in task.jobs()}
    stale = 0
    for r in raw:
        key = record_key(r)
        if r.get("job_hash") and current.get(key[:2]) != r["job_hash"]:
            stale += 1
            continue
        merged[key] = r
    if stale:
        warnings.warn(f"{cfg.name}: ignored {stale} raw record(s) from another configuration; "
                      "run pending jobs before comparing results", RuntimeWarning, stacklevel=2)
    return list(merged.values())


# analysis kinds contributed by suites: kind -> (analyse(records, spec) -> dict, tables(res, spec) -> {name: text})
ANALYSIS_KINDS: Dict[str, Any] = {}


def register_analysis(kind: str, analyse, tables=None) -> None:
    """Register an analysis ``kind`` of analysis.yaml (used by suites; the result must carry 'kind')."""
    ANALYSIS_KINDS[kind] = (analyse, tables)


def _builtin_analysis(kind: str):
    from .registry import _load_builtins
    _load_builtins()
    if kind in ANALYSIS_KINDS:
        return ANALYSIS_KINDS[kind][0]
    raise ValueError(f"analysis: unknown kind {kind!r} (known: {', '.join(sorted(ANALYSIS_KINDS))}; "
                     "or omit 'kind')")


def extra_tables(res: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, str]:
    """Tables of a built-in analysis kind: {file name: text} (written into results/tables/)."""
    if res.get("kind") and res.get("kind") not in ANALYSIS_KINDS:
        from .registry import _load_builtins
        _load_builtins()
    entry = ANALYSIS_KINDS.get(res.get("kind"))
    if entry is not None and entry[1] is not None:
        return entry[1](res, spec)
    return {}


def analyse_dir(exp_dir: str, records: Optional[List[Dict[str, Any]]] = None,
                raw_path: Optional[str] = None) -> Dict[str, Any]:
    """Analysis of an experiment directory: analysis.py, else analysis.yaml (built-in ``kind`` or the
    pairwise rule)."""
    from .config import load_config
    cfg = load_config(exp_dir)
    if records is None:
        records = experiment_records(cfg, raw_path)
    spec_path = os.path.join(exp_dir, "analysis.yaml")
    spec = load_spec(spec_path) if os.path.isfile(spec_path) else {"metric": cfg.metrics[0]}
    # data paths of the spec are resolved against this directory first (common.paths, PK-1)
    spec = dict(spec, _exp_dir=os.path.abspath(exp_dir))
    custom = os.path.join(exp_dir, "analysis.py")
    if spec.get("kind"):
        res = _builtin_analysis(spec["kind"])(records, spec)
    elif os.path.isfile(custom):
        s = importlib.util.spec_from_file_location(f"_mkb_analysis_{cfg.name}", custom)
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
        res = mod.analyse(records, spec)
    else:
        res = analyse_records(records, spec)
    res["experiment"] = cfg.name
    return res
