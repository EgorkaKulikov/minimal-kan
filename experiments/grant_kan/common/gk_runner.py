# -*- coding: utf-8 -*-
"""Parallel job runner for the synthetic protocols (one torch thread per process).

Jobs are JSON-serialisable dicts; `worker(job) -> dict` must be a top-level
function of the calling script (multiprocessing 'spawn').  Each finished job is
appended as one JSON line to `out_jsonl` together with its wall time, so that
an interrupted run keeps its finished jobs and a restart skips them (key `id`).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from typing import Callable, Dict, Iterable, List


def _init():
    import torch
    torch.set_num_threads(1)


def _wrap(args):
    worker, job = args
    t0 = time.perf_counter()
    try:
        res = worker(job)
        err = None
    except Exception as exc:                       # recorded, never silently dropped
        res, err = {}, f"{type(exc).__name__}: {exc}"
    return {"id": job["id"], "job": job, "result": res, "error": err,
            "wall": time.perf_counter() - t0}


def done_ids(out_jsonl: str) -> set:
    if not os.path.exists(out_jsonl):
        return set()
    with open(out_jsonl) as fh:
        return {json.loads(l)["id"] for l in fh if l.strip()}


def run_jobs(jobs: Iterable[Dict], worker: Callable[[Dict], Dict], out_jsonl: str,
             nproc: int = 4) -> List[Dict]:
    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)
    skip = done_ids(out_jsonl)
    todo = [j for j in jobs if j["id"] not in skip]
    print(f"[runner] {len(todo)} jobs to run, {len(skip)} already done -> {out_jsonl}", flush=True)
    out = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(nproc, initializer=_init) as pool, open(out_jsonl, "a") as fh:
        for i, rec in enumerate(pool.imap_unordered(_wrap, [(worker, j) for j in todo])):
            fh.write(json.dumps(rec, default=float) + "\n")
            fh.flush()
            out.append(rec)
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                print(f"[runner] {i + 1}/{len(todo)}", flush=True)
    return out


def load(out_jsonl: str) -> List[Dict]:
    with open(out_jsonl) as fh:
        return [json.loads(l) for l in fh if l.strip()]
