"""Blocks of the edge-evaluation-cost study (former T-ML-12c): ``t12c-plan`` (the timing plan derived from
the stored param-efficiency analysis: P_eps cells, phi_hat families, blocks) and ``t12c-time`` (one plan
block in one mode ``threads:prec``: interleaved timing of its layers, former ``time12c.py``).

A ``t12c-time`` record keeps the non-time description of the block's layers under ``layers`` (compared by
``mkbench resample``) and every timing attempt in the former raw row format under ``attempts`` (times;
never compared).  The stored run is the former ``time12c.jsonl`` read in place (``line`` = row index).
"""
from __future__ import annotations

from ...common.jsonio import jsonable

import json
from typing import Any, Dict, List

from ...common.archived_records import legacy_raw
from ...registry import REGISTRY
from ...tasks.base import Cell
from . import _t12c_plan as P
from . import _t12c_timer as TM
from ._task import Block, TimingTask, add_block

for _t, _d in (("cells", "cell blocks (one (target, eps) of param-efficiency each)"),
               ("curves", "curve blocks (one (K, d_in), all methods)"), ("plan", "timing plan only")):
    REGISTRY.add("target", f"t12c:{_t}", _t, doc=f"[timing_e] T-ML-12c {_d}")

def plan_paths(task: TimingTask, run: str) -> tuple[str, ...]:
    if task.runs()[run]:
        snapshot = (task.p("archived_plans") or {}).get(run)
        if not snapshot:
            raise ValueError(f"T-ML-12c run {run!r}: set task_params.archived_plans.{run} to its plan snapshot")
        return (task.path(snapshot),)
    pe = task.p("param_efficiency") or {}
    return task.path(pe["analysis"]), task.path(pe["raw"])


def plan_inputs(task: TimingTask, run: str) -> Dict[str, Any]:
    """Read the archived snapshot or derive the live plan once per source per task."""
    paths = plan_paths(task, run)
    if not hasattr(task, "_t12c_plans"):
        task._t12c_plans = {}
    if paths not in task._t12c_plans:
        if len(paths) == 1:
            with open(paths[0], encoding="utf-8") as fh:
                task._t12c_plans[paths] = json.load(fh)
            return task._t12c_plans[paths]
        analysis, raw_path = paths
        with open(analysis, encoding="utf-8") as fh:
            an = json.load(fh)
        raw = legacy_raw(raw_path)
        fam = {f"{t}|{n}": P.modal_family(v)[0] for (t, n), v in sorted(P.families(raw).items())}
        task._t12c_plans[paths] = {"cells": P.cells(an), "fam_of": fam,
                                   "blocks": P.plan_p3(an, raw, list(task.p("curve_K") or ()) or None)}
    return task._t12c_plans[paths]


def modes(task: TimingTask) -> List[str]:
    return [str(m) for m in task.p("modes", ["1:f64"])]


class Plan(Block):
    name = "t12c-plan"
    doc = "T-ML-12c timing plan: P_eps cells of param-efficiency, modal phi_hat families, cell/curve blocks"

    def cells(self, task, key):
        return [Cell(key, "t12c:plan", (("run", r),)) for r in task.runs()]

    def run_step(self, task, cell, seed):
        return {"metrics": jsonable(plan_inputs(task, dict(cell.factors)["run"]), default=None)}

    def stored(self, task, key, run, raw):
        return [(Cell(key, "t12c:plan", (("run", run),)), jsonable(plan_inputs(task, run), default=None), {})]


def _layers(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    keep = ("method", "family", "shape", "K", "d_in", "roles", "ops", "mem")
    return {P.layer_key(r["method"], r["family"], r["shape"], r["K"]): {k: r[k] for k in keep}
            for r in rows if r.get("final")}


class Time(Block):
    name = "t12c-time"
    doc = "T-ML-12c per-layer fwd / fwd+bwd time of one plan block (batch 4096, interleaved, noise rule)"
    resample_ignore = (r"^attempts$",)

    def cells(self, task, key):
        out = []
        for r in task.runs():
            for m in modes(task):
                th, pr = m.split(":")
                for bi, b in enumerate(plan_inputs(task, r)["blocks"]):
                    tgt = "t12c:cells" if b["kind"] == "cell" else "t12c:curves"
                    out.append(Cell(key, tgt, (("run", r), ("threads", int(th)), ("prec", pr), ("block", bi))))
        return out

    def run_step(self, task, cell, seed):
        f = dict(cell.factors)
        plan = plan_inputs(task, f["run"])
        blk = plan["blocks"][int(f["block"])]
        rows = TM.measure_block(blk, int(f["block"]), int(f["threads"]), f["prec"], task)
        return {"metrics": {"layers": _layers(rows), "attempts": rows, "plan_sha256": P.plan_digest(plan)}}

    def stored(self, task, key, run, raw):
        plan = plan_inputs(task, run)
        blocks, digest = plan["blocks"], P.plan_digest(plan)
        by: Dict[tuple, List[Dict[str, Any]]] = {}
        for i, r in enumerate(raw):
            P.attempt_block(blocks, r, run)
            by.setdefault((r["threads"], r["prec"], r["block"]), []).append(dict(r, line=i))
        out = []
        for (th, pr, bi), rows in sorted(by.items(), key=lambda kv: kv[1][0]["line"]):
            tgt = "t12c:cells" if blocks[bi]["kind"] == "cell" else "t12c:curves"
            out.append((Cell(key, tgt, (("run", run), ("threads", th), ("prec", pr), ("block", bi))),
                        {"layers": _layers(rows), "attempts": rows, "plan_sha256": digest}, {}))
        return out


for _b in (Plan(), Time()):
    add_block(_b)
