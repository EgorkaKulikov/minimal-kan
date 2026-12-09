"""Run an experiment: cells x seeds, process pool, resume, one JSONL schema, provenance.

Every job writes one line to ``<output>/raw/runs.jsonl``::

    {"experiment", "cell", "factors", "seed", "method", "method_name", "method_params", "target",
     "status": "ok" | "error", "metrics": {...}, "timing": {...}, "train": {...},
     "versions": {...}, "utc", ["error"]}

Jobs whose (cell, seed) is already in the file with status "ok" are skipped (resume); failed jobs
are retried.  Every record carries ``job_hash`` -- a sha1 of everything in the config that defines the
job (method spec, target, factors, task, task_params, data seeds, budget, stop, metrics): a record with a
hash counts as done only if the hash matches the current config, so a job whose parameters were edited
is run again (records written before the hash existed match by (cell, seed) only).  A last line cut
by a killed writer is skipped with a warning when reading and dropped before the next append.  Sequential tasks (``Task.steps``) write one record per step (field ``step``); a sweep is
done when its last step was written or the task's stop rule holds on the written steps; otherwise it is
resumed at its next step.  A provenance record ``raw/PROVENANCE-<utc>.json`` is written at every launch.
Results are independent of the number of workers: each job is a pure function of
(config, cell, seed).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .config import ConfigError, ExperimentConfig, config_from_dict
from .provenance import collect, versions
from .tasks.base import Cell, get_task

__all__ = ["run", "read_records", "done_keys", "job_key", "job_hash", "run_job", "run_sweep",
           "sweep_history"]


def job_key(cell_key: str, seed: int) -> str:
    return f"{cell_key}#{seed}"


def job_hash(cfg: ExperimentConfig, cell: Cell) -> str:
    """sha1 (12 hex digits) of the part of the config that defines the jobs of ``cell``.

    Covers the cell's method spec (name, params, label), target and factors, the task and its
    task_params, the data seeds, non-factored mini-batch seeds, budget, stop rule and metrics.
    Not covered: the init seed (part of
    the key), the experiment name, aliases, description and output directory.
    """
    d = cfg.to_dict()
    spec = next((m for m in d["methods"] if (m.get("label") or m["name"]) == cell.method), None)
    payload = {"method": spec, "target": cell.target, "factors": [list(f) for f in cell.factors],
               "task": d["task"], "task_params": d["task_params"], "data_seeds": d["seeds"]["data"],
               "budget": d["budget"], "stop": d["stop"], "metrics": d["metrics"]}
    # A singleton batch seed is not a cell factor, but it still changes the
    # mini-batch trajectory. Include the implicit (init-seed) case as None so
    # older ambiguous hashes cannot be reused when switching between the two.
    if cfg.budget and cfg.budget.batch_size and "batch_seed" not in dict(cell.factors):
        payload["batch_seeds"] = d["seeds"]["batch"]
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def read_records(path: str) -> List[Dict[str, Any]]:
    """Records of a JSONL file (empty list if absent).

    The single reader of runner JSONL files.  A last line that is not valid JSON (a writer killed
    mid-line) is skipped with a ``RuntimeWarning``; an invalid line elsewhere raises ``ValueError``
    naming the file and the line number.
    """
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    last = max((i for i, ln in enumerate(lines) if ln.strip()), default=-1)
    out = []
    for i, ln in enumerate(lines):
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError as e:
            if i == last:
                warnings.warn(f"{path}:{i + 1}: truncated last line skipped ({e})", RuntimeWarning,
                              stacklevel=2)
                continue
            raise ValueError(f"{path}:{i + 1}: invalid JSON line ({e})") from e
    return out


def done_keys(path: str, records: Optional[List[Dict[str, Any]]] = None) -> Set[str]:
    """Keys of finished one-shot jobs: ``cell#seed#hash`` for records with ``job_hash``, ``cell#seed``
    for records written before the hash existed."""
    recs = read_records(path) if records is None else records
    return {job_key(r["cell"], r["seed"]) + (f"#{r['job_hash']}" if r.get("job_hash") else "")
            for r in recs if r.get("status") == "ok" and "step" not in r}


def _is_done(have: Set[str], cell_key: str, seed: int, h: str) -> bool:
    k = job_key(cell_key, seed)
    return f"{k}#{h}" in have or k in have


def _plan(task) -> List[Tuple[Cell, int]]:
    """All (cell, seed) jobs of a task.  A task that cannot build its design from an incomplete config
    (a required method / parameter missing: StopIteration, KeyError) raises ConfigError naming it."""
    try:
        return list(task.jobs())
    except ConfigError:
        raise
    except (StopIteration, KeyError, RuntimeError) as e:
        if isinstance(e, RuntimeError) and not isinstance(e.__cause__, StopIteration):
            raise
        raise ConfigError(f"config: incomplete for task {task.config.task!r}: the design cannot be "
                          f"built ({type(e).__name__}: {e}); check 'methods' and 'task_params'") from e


def _bookkeeping(cfg: ExperimentConfig, spec, cell: Cell, seed: int) -> Dict[str, Any]:
    return {"experiment": cfg.name, "cell": cell.key, "factors": dict(cell.factors),
            "seed": int(seed), "method": cell.method, "method_name": spec.name,
            "method_params": spec.params, "target": cell.target, "job_hash": job_hash(cfg, cell)}


def _finish(rec: Dict[str, Any]) -> Dict[str, Any]:
    rec["versions"] = versions()
    rec["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return rec


def sweep_history(records: List[Dict[str, Any]], cell_key: str, seed: int, steps: List[Any],
                  job_hash_: Optional[str] = None) -> List[Dict[str, Any]]:
    """Written ok records of one sweep in step order (the longest prefix of ``steps``).  With
    ``job_hash_``, records carrying a different ``job_hash`` are ignored."""
    by = {r["step"]: r for r in records
          if r.get("cell") == cell_key and r.get("seed") == seed and "step" in r and r.get("status") == "ok"
          and (job_hash_ is None or r.get("job_hash") in (None, job_hash_))}
    out = []
    for st in steps:
        if st not in by:
            break
        out.append(by[st])
    return out


def run_sweep(cfg_dict: Dict[str, Any], root: Optional[str], cell: Cell, seed: int,
              history: List[Dict[str, Any]], out_path: Optional[str] = None,
              only_steps: Optional[List[Any]] = None) -> List[Dict[str, Any]]:
    """Run the remaining steps of one sequential job; records are appended to ``out_path`` as they
    are produced (a killed sweep keeps its finished steps).  ``only_steps``: run exactly these steps
    (no stop rule; used by resample).  Never raises: an error ends the sweep with an error record."""
    cfg = config_from_dict(cfg_dict, root=root)
    task = get_task(cfg)
    spec = task.method_spec(cell.method)
    steps = task.steps(cell)
    hist = list(history)
    todo = list(only_steps) if only_steps is not None else steps[len(hist):]
    new = []
    for st in todo:
        if only_steps is None and task.stop(cell, seed, hist):
            break
        rec = _bookkeeping(cfg, spec, cell, seed)
        rec["step"] = st
        try:
            rec.update(status="ok", **task.run_step(cell, seed, st))
        except Exception as e:  # recorded, never silently dropped
            rec.update(status="error", error=repr(e), traceback=traceback.format_exc(limit=5),
                       metrics={}, timing={})
        _finish(rec)
        if out_path:
            _append(out_path, rec)
        new.append(rec)
        if rec["status"] != "ok":
            break
        hist.append(rec)
    return new


def run_job(cfg_dict: Dict[str, Any], root: Optional[str], cell: Cell, seed: int) -> Dict[str, Any]:
    """One (cell, seed) job; never raises (errors are recorded)."""
    cfg = config_from_dict(cfg_dict, root=root)
    task = get_task(cfg)
    spec = task.method_spec(cell.method)
    rec: Dict[str, Any] = _bookkeeping(cfg, spec, cell, seed)
    try:
        out = task.run_cell(cell, seed)
        rec.update(status="ok", **out)
    except Exception as e:  # recorded, never silently dropped
        rec.update(status="error", error=repr(e), traceback=traceback.format_exc(limit=5),
                   metrics={}, timing={})
    return _finish(rec)


def _repair_tail(path: str) -> None:
    """Make ``path`` end with a newline: a complete last line gets its newline, a cut one is dropped."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as fh:
        data = fh.read()
        if data.endswith(b"\n"):
            return
        cut = data.rfind(b"\n") + 1
        try:
            json.loads(data[cut:].decode("utf-8"))
            fh.write(b"\n")
        except (ValueError, UnicodeDecodeError):
            warnings.warn(f"{path}: truncated last line dropped before appending", RuntimeWarning,
                          stacklevel=3)
            fh.truncate(cut)


def _append(path: str, rec: Dict[str, Any]) -> None:
    _repair_tail(path)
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
    try:
        first = next(iter(task.cells()), None)
    except (StopIteration, KeyError) as e:
        raise ConfigError(f"config: incomplete for task {cfg.task!r}: the design cannot be built "
                          f"({type(e).__name__}: {e}); check 'methods' and 'task_params'") from e
    if first is not None and task.steps(first) is not None:
        return _run_sequential(cfg, task, path, workers, limit, resume, select, provenance, log)
    have = done_keys(path) if resume else set()
    hashes: Dict[str, str] = {}
    jobs: List[Tuple[Cell, int]] = []
    n_have = 0
    for c, s in _plan(task):
        h = hashes.setdefault(c.key, job_hash(cfg, c))
        if _is_done(have, c.key, s, h):
            n_have += 1
        elif select is None or select(c, s):
            jobs.append((c, s))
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
               "skipped_done": n_have, "seconds": time.perf_counter() - t0, "raw": path}
    log(f"{cfg.name}: {n_ok} ok, {n_err} errors, {n_have} already done -> {path}")
    return summary


def _sweep_worker(args):
    cfg_dict, root, cell, seed, history, path = args
    return run_sweep(cfg_dict, root, cell, seed, history, out_path=path)


def _run_sequential(cfg, task, path, workers, limit, resume, select, provenance, log):
    """Sequential tasks: one job per (cell, seed) sweep, resumed at its next step."""
    recs = read_records(path) if resume else []
    jobs = []
    n_done = 0
    for c, s in _plan(task):
        if select is not None and not select(c, s):
            continue
        steps = task.steps(c)
        hist = sweep_history(recs, c.key, s, steps, job_hash(cfg, c))
        if len(hist) == len(steps) or (hist and task.stop(c, s, hist)):
            n_done += 1
            continue
        jobs.append((c, s, hist))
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
    args = [(cfg_dict, root, c, s, h, path) for c, s, h in jobs]
    if workers <= 1:
        results = (_sweep_worker(a) for a in args)
    else:
        ex = ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
        results = (f.result() for f in as_completed([ex.submit(_sweep_worker, a) for a in args]))
    try:
        for new in results:
            n_ok += sum(r["status"] == "ok" for r in new)
            n_err += sum(r["status"] != "ok" for r in new)
    finally:
        if workers > 1:
            ex.shutdown()
    summary = {"experiment": cfg.name, "jobs": len(jobs), "ok": n_ok, "errors": n_err,
               "skipped_done": n_done, "seconds": time.perf_counter() - t0, "raw": path}
    log(f"{cfg.name}: {len(jobs)} sweeps, {n_ok} steps ok, {n_err} errors, {n_done} sweeps already "
        f"done -> {path}")
    return summary
