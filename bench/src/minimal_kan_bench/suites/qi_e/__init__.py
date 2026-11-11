"""Suite qi_e: coefficient vs nodal (quasi-interpolation) parametrisation of one edge (former EQ1).

Task ``qi-nodal``: one cell = one stored run of parts a / a-rankdef / c (a sequential task with the single
step 0); the former raw files (``task_params.legacy_raw``: glob of EQ1-a-n*.json, EQ1-a-rankdef.json,
EQ1-c-n*.json) are read in place.  ``run_step`` re-runs the training of ``_run.run``.
Part b (direct regularised solves) is read for analysis only (``legacy_raw_b``).
"""
from __future__ import annotations

import glob
import json
import os
import time
from typing import Any, Dict, List

from ...registry import register
from ...tasks.base import Cell, Task
from ._run import run

KEYS = ("generator", "variant", "n", "K", "sigma", "optimizer", "init_mode", "init_seed", "eta_factor",
        "budget_doubled")
register("method", "qi-edge", doc="[qi_e] one edge, coef or nodal parametrisation (QI operator)")("qi-edge")


def _key(part: str, r: Dict[str, Any]) -> tuple:
    return (("part", part),) + tuple((k, r.get(k)) for k in KEYS)


@register("task", "qi-nodal", doc="EQ1: coef vs nodal parametrisation, GD / Adam to the LSQ solution")
class QiNodalTask(Task):
    name = "qi-nodal"
    needs_budget = False
    resample_ignore = (r"time_s$",)

    def _files(self, key: str) -> List[str]:
        root = self.config.root or os.getcwd()
        pats = self.config.task_params.get(key) or []
        return sorted(p for pat in pats for p in glob.glob(os.path.join(root, pat)))

    def stored_records(self) -> List[Dict[str, Any]]:
        out = []
        for p in self._files("legacy_raw"):
            part = "a-rankdef" if "rankdef" in p else os.path.basename(p).split("-")[1]
            for i, r in enumerate(json.load(open(p, encoding="utf-8"))["runs"]):
                cell = Cell("qi-edge", r["target"], _key(part, r) + (("i", i),))
                out.append({"experiment": self.config.name, "cell": cell.key, "factors": dict(cell.factors),
                            "seed": 0, "step": 0, "method": "qi-edge", "method_name": "qi-edge",
                            "target": r["target"], "status": "ok", "node": {}, "metrics": r, "timing": {}})
        return out

    def cells(self) -> List[Cell]:
        return [Cell(r["method"], r["target"], tuple(r["factors"].items())) for r in self.stored_records()]

    def steps(self, cell: Cell):
        return [0]

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        t0, fa = time.perf_counter(), dict(cell.factors)
        r = run(fa["generator"], cell.target, fa["variant"], fa["n"], fa["K"], fa["sigma"], fa["optimizer"],
                fa["init_mode"], fa["init_seed"], fa["eta_factor"],
                steps=40000 if fa["budget_doubled"] else 20000, doubled=bool(fa["budget_doubled"]))
        return {"node": {}, "metrics": r, "timing": {"seconds": time.perf_counter() - t0}}
