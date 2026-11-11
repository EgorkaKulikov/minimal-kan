"""Suite qi_e: coefficient vs nodal (quasi-interpolation) parametrisation of one edge (former EQ1).

Task ``qi-nodal``: one cell = one stored run of parts a / a-rankdef / c (a sequential task with the single
step 0); the former raw files (``task_params.legacy_raw``: glob of EQ1-a-n*.json, EQ1-a-rankdef.json,
EQ1-c-n*.json) are read in place.  ``run_step`` re-runs the training of ``_run.run``.
Part b (direct regularised solves, ``_partb``): one cell = one group (generator, target, n, K/N, sigma, noise
seed), ``metrics.runs`` = the former records of the group in their order.  Analysis kind ``qi-nodal``
(``analysis``): the former EQ1-summary.txt line by line.
"""
from __future__ import annotations

import glob
import json
import os
import time
from typing import Any, Dict, List

from ...registry import REGISTRY, register
from ...tasks.base import Cell, Task
from . import analysis as _analysis
from ...analysis import register_analysis
from ._partb import ST as _ST
from ._partb import group_b
from ._run import run

KEYS = ("generator", "variant", "n", "K", "sigma", "optimizer", "init_mode", "init_seed", "eta_factor",
        "budget_doubled")
for _t, _fm in (("f1", "sin 2t"), ("f2", "e^t sin 5t"), ("f3", "tanh 20(t - 0.3)")):
    REGISTRY.add("target", "eq1:" + _t, _t, doc=f"[qi_e] {_fm} on [-1, 1], sup = 1")
REGISTRY.add("metric", "qi-E", "E", doc="[qi_e] relative L2 error of the edge on 2000 points")
REGISTRY.add("metric", "qi-dist", "dist", doc="[qi_e] G-norm distance to the LSQ solution (c_R if rank < N)")
register_analysis("qi-nodal", _analysis.analyse, _analysis.render)
register("method", "qi-edge", doc="[qi_e] one edge, coef or nodal parametrisation (QI operator)")("qi-edge")


def _key(part: str, r: Dict[str, Any]) -> tuple:
    return (("part", part),) + tuple((k, r.get(k)) for k in KEYS)


@register("task", "qi-nodal", doc="EQ1: coef vs nodal parametrisation, GD / Adam to the LSQ solution")
class QiNodalTask(Task):
    name = "qi-nodal"
    needs_budget = False
    # rank_G / ref_kind: added to the runner by A-19 after parts a-n* were written (absent there)
    resample_ignore = (r"time_s$", r"rank_G$", r"ref_kind$")

    def _files(self, key: str) -> List[str]:
        root = self.config.root or os.getcwd()
        pats = self.config.task_params.get(key) or []
        return sorted(p for pat in pats for p in glob.glob(os.path.join(root, pat)))

    def _rec(self, cell: Cell, node, metrics) -> Dict[str, Any]:
        return {"experiment": self.config.name, "cell": cell.key, "factors": dict(cell.factors), "seed": 0,
                "step": 0, "method": "qi-edge", "method_name": "qi-edge", "target": cell.target, "status": "ok",
                "node": node, "metrics": metrics, "timing": {}}

    def stored_records(self) -> List[Dict[str, Any]]:
        if getattr(self, "_stored", None) is not None:
            return self._stored
        out = []
        for p in self._files("legacy_raw"):
            d = json.load(open(p, encoding="utf-8"))
            fn = os.path.basename(p)
            if fn == "EQ1-b.json":
                grp: Dict[tuple, List[Dict[str, Any]]] = {}
                for r in d["runs"]:
                    k = (r["generator"], r["target"], r["n"], r["K"], r["sigma"], r["noise_seed"])
                    grp.setdefault(k, []).append(r)
                for (g, t, n, K, sg, ns), rs in grp.items():
                    fac = (("part", "b"), ("file", fn), ("generator", g), ("n", n), ("K", K), ("Km", rs[0]["K"] / rs[0]["N"]),
                           ("sigma", sg), ("noise_seed", ns))
                    out.append(self._rec(Cell("qi-edge", "eq1:" + t, fac), {}, {"runs": rs}))
                continue
            part = "a-rankdef" if "rankdef" in fn else fn.split("-")[1]
            node = {"ranks": d["ranks"]} if d.get("ranks") else {}
            for i, r in enumerate(d["runs"]):
                cell = Cell("qi-edge", "eq1:" + r["target"], _key(part, r) + (("file", fn), ("i", i)))
                out.append(self._rec(cell, node if i == 0 else {}, r))
        self._stored = out
        return out

    def cells(self) -> List[Cell]:
        return [Cell(r["method"], r["target"], tuple(r["factors"].items())) for r in self.stored_records()]

    def steps(self, cell: Cell):
        return [0]

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        t0, fa = time.perf_counter(), dict(cell.factors)
        if fa["part"] == "b":
            ctl = bool(self.config.task_params.get("b_controls", True))
            Km = next(k for n_, k, s_ in ((n_, k, s_) for n_, k, s_ in _ST) if n_ == fa["n"] and s_ == fa["sigma"]
                      and abs(k - fa["Km"]) < 0.3)
            rs = group_b(fa["n"], Km, fa["sigma"], fa["generator"], cell.target[4:], fa["noise_seed"], controls=ctl)
            return {"node": {}, "metrics": {"runs": rs}, "timing": {"seconds": time.perf_counter() - t0}}
        r = run(fa["generator"], cell.target[4:], fa["variant"], fa["n"], fa["K"], fa["sigma"], fa["optimizer"],
                fa["init_mode"], fa["init_seed"], fa["eta_factor"],
                steps=40000 if fa["budget_doubled"] else 20000, doubled=bool(fa["budget_doubled"]))
        return {"node": {}, "metrics": r, "timing": {"seconds": time.perf_counter() - t0}}
