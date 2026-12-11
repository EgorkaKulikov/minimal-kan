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

def plan_paths(task: TimingTask) -> tuple[str, str]:
    pe = task.p("param_efficiency") or {}
    return task.path(pe["analysis"]), task.path(pe["raw"])


def plan_inputs(task: TimingTask) -> Dict[str, Any]:
    """Derive the timing plan once per task, not across launches with mutable inputs."""
    if not hasattr(task, "_t12c_plan"):
        analysis, raw_path = plan_paths(task)
        with open(analysis, encoding="utf-8") as fh:
            an = json.load(fh)
        raw = legacy_raw(raw_path)
        fam = {f"{t}|{n}": P.modal_family(v)[0] for (t, n), v in sorted(P.families(raw).items())}
        task._t12c_plan = {"cells": P.cells(an), "fam_of": fam,
                          "blocks": P.plan_p3(an, raw, list(task.p("curve_K") or ()) or None)}
    return task._t12c_plan


def modes(task: TimingTask) -> List[str]:
    return [str(m) for m in task.p("modes", ["1:f64"])]


class Plan(Block):
    name = "t12c-plan"
    doc = "T-ML-12c timing plan: P_eps cells of param-efficiency, modal phi_hat families, cell/curve blocks"

    def cells(self, task, key):
        return [Cell(key, "t12c:plan", (("run", r),)) for r in task.runs()]

    def run_step(self, task, cell, seed):
        return {"metrics": jsonable(plan_inputs(task), default=None)}

    def stored(self, task, key, run, raw):
        return [(Cell(key, "t12c:plan", (("run", run),)), jsonable(plan_inputs(task), default=None), {})]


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
                for bi, b in enumerate(plan_inputs(task)["blocks"]):
                    tgt = "t12c:cells" if b["kind"] == "cell" else "t12c:curves"
                    out.append(Cell(key, tgt, (("run", r), ("threads", int(th)), ("prec", pr), ("block", bi))))
        return out

    def run_step(self, task, cell, seed):
        f = dict(cell.factors)
        blk = plan_inputs(task)["blocks"][int(f["block"])]
        rows = TM.measure_block(blk, int(f["block"]), int(f["threads"]), f["prec"], task)
        return {"metrics": {"layers": _layers(rows), "attempts": rows}}

    def stored(self, task, key, run, raw):
        by: Dict[tuple, List[Dict[str, Any]]] = {}
        for i, r in enumerate(raw):
            by.setdefault((r["threads"], r["prec"], r["block"]), []).append(dict(r, line=i))
        blocks = plan_inputs(task)["blocks"]
        out = []
        for (th, pr, bi), rows in sorted(by.items(), key=lambda kv: kv[1][0]["line"]):
            tgt = "t12c:cells" if blocks[bi]["kind"] == "cell" else "t12c:curves"
            out.append((Cell(key, tgt, (("run", run), ("threads", th), ("prec", pr), ("block", bi))),
                        {"layers": _layers(rows), "attempts": rows}, {}))
        return out


for _b in (Plan(), Time()):
    add_block(_b)
