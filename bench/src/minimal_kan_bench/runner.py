"""Run an experiment: cells x seeds, process pool, resume, one JSONL schema, provenance.

Every job writes one line to ``<output>/raw/runs.jsonl``::

    {"experiment", "cell", "factors", "seed", "method", "method_name", "method_params", "target",
     "status": "ok" | "error", "metrics": {...}, "timing": {...}, "train": {...},
     "versions": {...}, "utc", ["error"]}

Jobs whose (cell, seed) is already in the file with status "ok" are skipped (resume); failed jobs
are retried.  A provenance record ``raw/PROVENANCE-<utc>.json`` is written at every launch.
Results are independent of the number of workers: each job is a pure function of
(config, cell, seed).
"""
from __future__ import annotations

import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .config import ExperimentConfig, config_from_dict
from .provenance import collect, versions
from .tasks.base import Cell, get_task

__all__ = ["run", "read_records", "done_keys", "job_key", "run_job"]


def job_key(cell_key: str, seed: int) -> str:
    return f"{cell_key}#{seed}"


def read_records(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def done_keys(path: str) -> Set[str]:
    return {job_key(r["cell"], r["seed"]) for r in read_records(path) if r.get("status") == "ok"}


def run_job(cfg_dict: Dict[str, Any], root: Optional[str], cell: Cell, seed: int) -> Dict[str, Any]:
    """One (cell, seed) job; never raises (errors are recorded)."""
    cfg = config_from_dict(cfg_dict, root=root)
    spec = next(m for m in cfg.methods if m.key == cell.method)
    rec: Dict[str, Any] = {"experiment": cfg.name, "cell": cell.key, "factors": dict(cell.factors),
                           "seed": int(seed), "method": cell.method, "method_name": spec.name,
                           "method_params": spec.params, "target": cell.target}
    try:
        out = get_task(cfg).run_cell(cell, seed)
        rec.update(status="ok", **out)
    except Exception as e:  # recorded, never silently dropped
        rec.update(status="error", error=repr(e), traceback=traceback.format_exc(limit=5),
                   metrics={}, timing={})
    rec["versions"] = versions()
    rec["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return rec


def _append(path: str, rec: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, default=float, sort_keys=True) + "\n")


def run(cfg: ExperimentConfig, workers: int = 1, limit: Optional[int] = None,
        resume: bool = True, out_path: Optional[str] = None,
        select: Optional[Callable[[Cell, int], bool]] = None,
        provenance: bool = True, log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Run all pending jobs of ``cfg``; returns a summary dict."""
    path = out_path or cfg.raw_path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    task = get_task(cfg)
    have = done_keys(path) if resume else set()
    jobs: List[Tuple[Cell, int]] = [(c, s) for c, s in task.jobs()
                                    if job_key(c.key, s) not in have and (select is None or select(c, s))]
    if limit is not None:
        jobs = jobs[: int(limit)]
    if provenance and jobs:
        prov = collect(start=cfg.root)
        prov.update(experiment=cfg.name, n_jobs=len(jobs), config=cfg.to_dict())
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        with open(os.path.join(os.path.dirname(path), f"PROVENANCE-{stamp}.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(prov, fh, indent=1, default=str)
    cfg_dict, root = cfg.to_dict(), cfg.root
    n_ok = n_err = 0
    t0 = time.perf_counter()
    if workers <= 1:
        for c, s in jobs:
            rec = run_job(cfg_dict, root, c, s)
            _append(path, rec)
            n_ok += rec["status"] == "ok"
            n_err += rec["status"] != "ok"
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
            futs = [ex.submit(run_job, cfg_dict, root, c, s) for c, s in jobs]
            for f in as_completed(futs):
                rec = f.result()
                _append(path, rec)
                n_ok += rec["status"] == "ok"
                n_err += rec["status"] != "ok"
    summary = {"experiment": cfg.name, "jobs": len(jobs), "ok": n_ok, "errors": n_err,
               "skipped_done": len(have), "seconds": time.perf_counter() - t0, "raw": path}
    log(f"{cfg.name}: {n_ok} ok, {n_err} errors, {len(have)} already done -> {path}")
    return summary
