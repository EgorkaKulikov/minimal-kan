"""Run an experiment: cells x seeds, process pool, resume, one JSONL schema, provenance.

Every job writes one line to ``<output>/raw/runs.jsonl``::

    {"experiment", "cell", "factors", "seed", "method", "method_name", "method_params", "target",
     "status": "ok" | "error", "metrics": {...}, "timing": {...}, "train": {...},
     "versions": {...}, "utc", ["error"]}

Live resume requires a successful record for the same cell, seed, config (``job_hash``), and
execution inputs (``execution_hash``). Archives without execution identities remain readable by
analysis and verification, but do not satisfy live resume.  A last line cut
by a killed writer is skipped with a warning when reading and dropped before the next append.  Sequential tasks (``Task.steps``) write one record per step (field ``step``); a sweep is
done when its last step was written or the task's stop rule holds on the written steps; otherwise it is
resumed at its next step. When provenance is enabled, each stage with scheduled jobs writes a
unique ``PROVENANCE-<utc>-<run_id>[-<phase>].json`` beside the journal. New rows link to that
filename in their optional ``provenance`` field. Timing tasks must run without concurrent jobs.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait
from functools import partial
from queue import Full
from multiprocessing import get_context
from typing import Any, Callable, Dict, List, Optional, Set
from uuid import uuid4

from .common.jsonl import append_record as _append
from .common.jsonl import journal_lock, read_records, repair_tail
from .compare import record_key
from .config import ConfigError, ExperimentConfig, config_from_dict
from .execution import (ExecutionInputs, execution_base, execution_hash, matches_execution,
                        write_execution_selection)
from .plan import ExperimentPlan, job_hash, resolve_records
from .provenance import collect, git, repo_root, versions
from .tasks.base import Cell, get_task

__all__ = ["run", "read_records", "done_keys", "job_key", "job_hash", "run_job", "run_sweep",
           "sweep_history"]


def job_key(cell_key: str, seed: int) -> str:
    return f"{cell_key}#{seed}"


def done_keys(path: str, records: Optional[List[Dict[str, Any]]] = None) -> Set[str]:
    """Keys of finished one-shot jobs: ``cell#seed#hash`` for records with ``job_hash``, ``cell#seed``
    for records written before the hash existed."""
    recs = read_records(path) if records is None else records
    return {job_key(r["cell"], r["seed"]) + (f"#{r['job_hash']}" if r.get("job_hash") else "")
            for r in recs if r.get("status") == "ok" and "step" not in r}


def _bookkeeping(cfg: ExperimentConfig, spec, cell: Cell, seed: int) -> Dict[str, Any]:
    return {"experiment": cfg.name, "cell": cell.key, "factors": dict(cell.factors),
            "seed": int(seed), "method": cell.method, "method_name": spec.name,
            "method_params": spec.params, "target": cell.target, "job_hash": job_hash(cfg, cell)}


def _finish(rec: Dict[str, Any], provenance_file: str | None) -> Dict[str, Any]:
    if provenance_file is not None:
        rec["provenance"] = provenance_file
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
              only_steps: Optional[List[Any]] = None, *, execution_base: str | None = None,
              input_value: Any = None, provenance_file: str | None = None,
              _emit: Optional[Callable[[Dict[str, Any]], None]] = None) -> List[Dict[str, Any]]:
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
            if execution_base is not None:
                rec["execution_hash"] = execution_hash(execution_base, input_value)
            if input_value is None:
                out = task.run_step(cell, seed, st)
            else:
                out = task.run_step_with_input(cell, seed, st, input_value)
            rec.update(status="ok", **out)
        except Exception as e:  # recorded, never silently dropped
            rec.update(status="error", error=repr(e), traceback=traceback.format_exc(limit=5),
                       metrics={}, timing={})
        _finish(rec, provenance_file)
        if _emit is not None:
            _emit(rec)
        elif out_path:
            _append(out_path, rec)
        new.append(rec)
        if rec["status"] != "ok":
            break
        hist.append(rec)
    return new


def run_job(cfg_dict: Dict[str, Any], root: Optional[str], cell: Cell, seed: int, *,
            execution_base: str | None = None, provenance_file: str | None = None) -> Dict[str, Any]:
    """One (cell, seed) job; never raises (errors are recorded)."""
    cfg = config_from_dict(cfg_dict, root=root)
    task = get_task(cfg)
    spec = task.method_spec(cell.method)
    rec: Dict[str, Any] = _bookkeeping(cfg, spec, cell, seed)
    try:
        if execution_base is not None:
            rec["execution_hash"] = execution_hash(execution_base)
        out = task.run_cell(cell, seed)
        rec.update(status="ok", **out)
    except Exception as e:  # recorded, never silently dropped
        rec.update(status="error", error=repr(e), traceback=traceback.format_exc(limit=5),
                   metrics={}, timing={})
    return _finish(rec, provenance_file)


def _live_records(plan, path, resume, jobs, expected):
    if not resume or not jobs:
        return {}

    def accept(key, row):
        return (key[:2] in jobs and row.get("status") == "ok"
                and matches_execution(expected, key, row))

    have, _ = resolve_records(plan, read_records(path), accept=accept)
    return have


def _write_run_provenance(cfg: ExperimentConfig, path: str, n_jobs: int, inputs: ExecutionInputs,
                          run_id: str, phase: str = "") -> str:
    """Write an exclusive stage stamp and return its journal-relative filename."""
    from . import _CHECKOUT_ROOT

    prov = collect(start=str(_CHECKOUT_ROOT))
    manifest = inputs.manifest()
    # A wheel can live inside an unrelated checkout's venv. Do not attribute its Git SHA to the wheel.
    for source in manifest["sources"].values():
        origin = Path(source["origin"])
        repo = repo_root(str(origin if origin.is_dir() else origin.parent))
        if repo is not None and not {".venv", "site-packages", "dist-packages"}.intersection(origin.parts):
            source.update(repo=repo, commit=(git(repo, "rev-parse", "HEAD") or "unavailable").strip())
    prov.update(experiment=cfg.name, n_jobs=n_jobs, config=cfg.to_dict(), execution=manifest,
                run_id=run_id, phase=phase or None, journal=os.path.basename(path))
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    suffix = f"-{phase}" if phase else ""
    filename = f"PROVENANCE-{stamp}-{run_id}{suffix}.json"
    with open(os.path.join(os.path.dirname(path), filename), "x", encoding="utf-8") as fh:
        json.dump(prov, fh, indent=1, default=str)
    return filename


def run(cfg: ExperimentConfig, workers: int = 1, limit: Optional[int] = None,
        resume: bool = True, out_path: Optional[str] = None,
        select: Optional[Callable[[Cell, int], bool]] = None,
        provenance: bool = True, log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Run all pending jobs of ``cfg``; returns a summary dict."""
    return _run_plan(ExperimentPlan(cfg), workers, limit, resume, out_path, select, provenance, log)


def _run_plan(plan: ExperimentPlan, workers: int = 1, limit: Optional[int] = None,
              resume: bool = True, out_path: Optional[str] = None,
              select: Optional[Callable[[Cell, int], bool]] = None,
              provenance: bool = True, log: Callable[[str], None] = print, *,
              persist_selection: bool = True) -> Dict[str, Any]:
    cfg = plan.cfg
    if workers > 1 and not plan.task.allows_parallel:
        raise ConfigError(f"{cfg.name}: task {cfg.task!r} requires --workers 1; "
                          "concurrent jobs change the measurement conditions")
    path = os.path.realpath(out_path or cfg.raw_path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    run_id = uuid4().hex if provenance else None
    with journal_lock(path):
        return _run_locked_plan(plan, path, workers, limit, resume, select, run_id, log, persist_selection)


def _run_locked_plan(plan, path, workers, limit, resume, select, run_id, log, persist_selection):
    cfg = plan.cfg
    task = plan.task
    runnable = {(c.key, s): c for c, s in plan.jobs if not task.execution_blocker(c)}
    candidates = {key: c for key, c in runnable.items() if select is None or select(c, key[1])}
    inputs = ExecutionInputs()
    cells = {c.key: c for c in (runnable if persist_selection else candidates).values()}
    bases = {k: execution_base(cfg, task, c, inputs) for k, c in cells.items()}
    expected = {k: execution_hash(base) for k, base in bases.items()}
    if plan.sequential and any(task.prerequisite(c) is not None for c in cells.values()):
        return _run_with_prerequisites(plan, path, workers, limit, resume, run_id, log,
                                       runnable, candidates, bases, expected, inputs, persist_selection)
    if persist_selection:
        write_execution_selection(path, cfg, expected)
    have = _live_records(plan, path, resume, candidates, expected)
    if plan.sequential:
        return _run_sequential(plan, path, workers, limit, run_id, log, candidates, bases, have, inputs)
    jobs = [(c, s) for (key, s), c in candidates.items() if (key, s) not in have]
    n_have = len(candidates) - len(jobs)
    if limit is not None:
        jobs = jobs[: int(limit)]
    provenance_file = (_write_run_provenance(cfg, path, len(jobs), inputs, run_id)
                       if run_id is not None and jobs else None)
    cfg_dict, root = cfg.to_dict(), cfg.root
    n_ok = n_err = 0
    t0 = time.perf_counter()
    if workers <= 1:
        for c, s in jobs:
            rec = run_job(cfg_dict, root, c, s, execution_base=bases[c.key], provenance_file=provenance_file)
            _append(path, rec)
            n_ok += rec["status"] == "ok"
            n_err += rec["status"] != "ok"
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
            futs = [ex.submit(run_job, cfg_dict, root, c, s, execution_base=bases[c.key],
                              provenance_file=provenance_file) for c, s in jobs]
            for f in as_completed(futs):
                rec = f.result()
                _append(path, rec)
                n_ok += rec["status"] == "ok"
                n_err += rec["status"] != "ok"
    summary = {"experiment": cfg.name, "jobs": len(jobs), "ok": n_ok, "errors": n_err,
               "skipped_done": n_have, "seconds": time.perf_counter() - t0, "raw": path}
    log(f"{cfg.name}: {n_ok} ok, {n_err} errors, {n_have} already done -> {path}")
    return summary


def _run_with_prerequisites(plan, path, workers, limit, resume, run_id, log,
                            runnable, candidates, bases, expected, inputs, persist_selection):
    """Finish independent prerequisite sweeps before selecting or scheduling dependent jobs."""
    cfg, task = plan.cfg, plan.task
    if limit == 0 and not resume:
        # No prerequisite can be reused or run; keep the existing selection intact.
        log(f"{cfg.name}: 0 sweeps, 0 steps ok, 0 errors, 0 sweeps already done -> {path}")
        return {"experiment": cfg.name, "jobs": 0, "ok": 0, "errors": 0,
                "skipped_done": 0, "seconds": 0.0, "raw": path}
    prerequisites = {c.key: task.prerequisite(c) for c in runnable.values() if c.key in bases}
    required = {key[:2] for key in prerequisites.values() if key is not None}
    if persist_selection:
        # A first run needs a sidecar to expose its prerequisite rows offline.
        # On resume, keep the previous selection until all inputs are resolved.
        write_execution_selection(path, cfg, expected, if_missing=True)

    first = {k: c for k, c in candidates.items() if k in required}
    completed = _live_records(plan, path, resume, required, expected)
    initial = _run_sequential(plan, path, workers, limit, run_id, log, first, bases, completed, inputs,
                              completed=completed, phase="prerequisite")
    remaining = None if limit is None else max(0, int(limit) - initial["jobs"])
    values, unavailable = {}, {}
    for c in runnable.values():
        key = prerequisites.get(c.key)
        if key is None or c.key in values or c.key in unavailable:
            continue
        if plan.matching_cell(key[:2]) is not None and key not in completed:
            unavailable[c.key] = f"prerequisite {key[0]} has no successful result for this run"
            continue
        try:
            values[c.key] = task.input_value(c, completed.get(key))
        except ValueError as exc:
            unavailable[c.key] = str(exc)
            continue
        expected[c.key] = execution_hash(bases[c.key], values[c.key])
    if persist_selection:
        write_execution_selection(path, cfg, expected)

    ready = {k: c for k, c in candidates.items() if k not in first and c.key not in unavailable}
    have = _live_records(plan, path, resume, ready, expected)
    result = _run_sequential(plan, path, workers, remaining, run_id, log, ready, bases, have, inputs,
                             input_values=values, phase="dependent")
    if remaining is None or result["jobs"] < remaining:
        blocked = {c.key for c in candidates.values() if c.key in unavailable}
        for key in sorted(blocked):
            log(f"{cfg.name}: {key}: {unavailable[key]}")
        result["errors"] += len(blocked)
    for key in ("jobs", "ok", "errors", "skipped_done", "seconds"):
        result[key] += initial[key]
    return result


def _sweep_worker(args, *, path=None, emit=None):
    cfg_dict, root, cell, seed, history, base, input_value, provenance_file = args
    return run_sweep(cfg_dict, root, cell, seed, history, out_path=path, execution_base=base,
                     input_value=input_value, provenance_file=provenance_file, _emit=emit)


def _write_sweep_rows(path, rows):
    for row in iter(rows.get, None):
        _append(path, row, repair=False)


def _enqueue_sweep_row(rows, stopped, row):
    while not stopped.is_set():
        try:
            rows.put(row, timeout=0.1)
            return
        except Full:
            continue
    raise RuntimeError("journal writer has stopped")


def _abort_sweep_pool(ex):
    if hasattr(ex, "terminate_workers"):
        ex.terminate_workers()
        return
    # Python 3.12–3.13 do not expose the worker handles publicly. On a sink
    # failure only, terminate them so even a long step cannot delay the error.
    for process in (getattr(ex, "_processes", None) or {}).copy().values():
        try:
            process.terminate()
        except ProcessLookupError:
            pass  # The worker exited before the signal.
    ex.shutdown(cancel_futures=True)


def _parallel_sweeps(args, path, workers):
    # Only the parent repairs and writes the journal. The manager queue retains
    # published rows even if a worker dies before its sweep returns.
    repair_tail(path)
    ctx = get_context("spawn")
    with ctx.Manager() as manager, ThreadPoolExecutor(max_workers=1) as sink:
        rows = manager.Queue(maxsize=2 * workers)
        stopped = manager.Event()
        ex = ProcessPoolExecutor(max_workers=workers, mp_context=ctx)
        writer = sink.submit(_write_sweep_rows, path, rows)
        # Wake blocked producers on sink failure; running sweeps stop at their next emit.
        writer.add_done_callback(lambda _: stopped.set())
        emit = partial(_enqueue_sweep_row, rows, stopped)
        pending = set()
        jobs = iter(args)
        try:
            for a in jobs:
                pending.add(ex.submit(_sweep_worker, a, emit=emit))
                if len(pending) == workers:
                    break
            while pending:
                done, _ = wait(pending | {writer}, return_when=FIRST_COMPLETED)
                if writer in done:
                    writer.result()
                for future in done:
                    pending.remove(future)
                    yield future.result()
                    if not writer.done() and (a := next(jobs, None)) is not None:
                        pending.add(ex.submit(_sweep_worker, a, emit=emit))
        finally:
            try:
                if writer.done() and writer.exception() is not None:
                    _abort_sweep_pool(ex)
                else:
                    ex.shutdown(cancel_futures=True)
            finally:
                # Flush published rows even on a worker error, but never queue
                # a sentinel to a failed writer that is no longer draining rows.
                if not writer.done():
                    try:
                        emit(None)
                    except RuntimeError:
                        if not writer.done():
                            raise
                writer.result()


def _run_sequential(plan, path, workers, limit, run_id, log, candidates, bases, have, inputs,
                    *, completed=None, input_values=None, phase=""):
    """Sequential tasks: one job per (cell, seed) sweep, resumed at its next step."""
    cfg, task = plan.cfg, plan.task
    jobs = []
    n_done = 0
    for (key, s), c in candidates.items():
        steps = task.steps(c)
        hist = []
        for step in steps:
            row = have.get((key, s, step))
            if row is None:
                break
            hist.append(row)
        if len(hist) == len(steps) or (hist and task.stop(c, s, hist)):
            n_done += 1
            continue
        jobs.append((c, s, hist))
    if limit is not None:
        jobs = jobs[: int(limit)]
    provenance_file = (_write_run_provenance(cfg, path, len(jobs), inputs, run_id, phase)
                       if run_id is not None and jobs else None)
    cfg_dict, root = cfg.to_dict(), cfg.root
    n_ok = n_err = 0
    t0 = time.perf_counter()
    args = [(cfg_dict, root, c, s, h, bases[c.key], (input_values or {}).get(c.key), provenance_file)
            for c, s, h in jobs]
    results = (_parallel_sweeps(args, path, workers) if workers > 1 and args else
               (_sweep_worker(a, path=path) for a in args))
    for new in results:
        if completed is not None:
            completed.update((record_key(r), r) for r in new if r["status"] == "ok")
        n_ok += sum(r["status"] == "ok" for r in new)
        n_err += sum(r["status"] != "ok" for r in new)
    summary = {"experiment": cfg.name, "jobs": len(jobs), "ok": n_ok, "errors": n_err,
               "skipped_done": n_done, "seconds": time.perf_counter() - t0, "raw": path}
    log(f"{cfg.name}: {len(jobs)} sweeps, {n_ok} steps ok, {n_err} errors, {n_done} sweeps already "
        f"done -> {path}")
    return summary
