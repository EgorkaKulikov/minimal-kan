"""Model PDEs ES5 (former experiments/kan2): separable sums u = sum_r f_r(x) g_r(y) in [2, 2R, 1] networks.

Special network (first-layer edges on the generating spaces of the exact factors: Trig(k), TExp(k^2), ...)
vs the same network with B-edges (Poly), cubic B-spline KAN and an MLP of equal size; trained parts
(Adam 3000 + LBFGS 25 calls, 10 seeds; budget x2 on P1 k=1 and P2 m=1) and a deterministic part
(S6-a exact representation, A1 additive LSQ) -- hypotheses H-ES5.1-3 of the frozen plan ES5.
Task ``pde-separable``: one cell = (method pde:<variant>, target es5:<P>, param, budget); a sequential
task with the single step 0 so that stored records of the former format (``task_params.legacy_raw``,
read in place) take part in ``mkbench analyse`` / ``mkbench resample``.  Problems, nets and training
live in ``minimal_kan_bench.common`` (``pde_problems``, ``pde_models``, ``pde_train``), shared with EC2, EC3, EX2.
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List

from ...analysis import register_analysis
from ...common.archived_records import legacy_raw
from ...registry import REGISTRY, register
from ...tasks.base import Cell, Task
from . import analysis as _analysis

TRAINED = ("spec", "B", "cub", "mlp", "spec-i", "B-i", "A1")
DET = {"A3-spec": "spec-i0", "A3-B": "B-i0", "A1": "A1d"}
CFGS = ["P1_1", "P1_2", "P1_3", "P2_1", "P2_2", "P2_4", "P3_0.1", "P3_0.05", "P3_0.02", "P4_8"]
DET_CFGS = [("P1", 1), ("P1", 2), ("P1", 3), ("P2", 1), ("P2", 2), ("P2", 4),
            ("P3", 0.1), ("P3", 0.05), ("P3", 0.02), ("P4", 2), ("P4", 8), ("P4", 32)]
KEEP_OUT = ("status", "error")

for _v in TRAINED + tuple(DET.values()):
    register("method", f"pde:{_v}", doc=f"[pde_e] ES5 variant {_v}")(f"pde:{_v}")
for _p in ("P1", "P2", "P3", "P4"):
    REGISTRY.add("target", f"es5:{_p}", f"es5:{_p}", doc=f"[pde_e] ES5 model PDE {_p}")
REGISTRY.add("metric", "pde-E", lambda model, data: float("nan"),
             doc="[pde_e] relative L2 error on the 101x101 test grid (record field metrics.E)")
register_analysis("pde-separable", _analysis.analyse, _analysis.render)


def _par(s: str):
    return float(s) if "." in s else int(s)


def _cell(var: str, task: str, cfg: str, budget: str) -> Cell:
    return Cell(f"pde:{var}", f"es5:{task}", (("param", cfg), ("budget", budget)))


def _part(var: str, task: str, cfg: str, budget: str) -> str:
    if var in DET.values():
        return "deterministic"
    g = "det" if var in ("spec-i", "B-i", "A1") else var
    return f"{task}-{cfg}-{g}" + ("-x2" if budget == "x2" else "")


def _planned():
    out = []
    for c in CFGS:
        t, p = c.split("_")
        out += [(v, t, p, "x1") for v in TRAINED]
    for c in ("P1_1", "P2_1"):
        t, p = c.split("_")
        out += [(v, t, p, "x2") for v in ("spec", "B", "cub", "mlp")]
    out += [(DET[a], t, str(p), "none") for t, p in DET_CFGS for a in DET]
    return out


@register("task", "pde-separable", doc="ES5 model PDEs: separable sums in [2, 2R, 1] networks (special vs B edges)")
class PdeSeparableTask(Task):
    name = "pde-separable"
    needs_budget = False
    resample_ignore = (r"^t_sec$",)

    def cells(self) -> List[Cell]:
        return [_cell(*c) for c in _planned()]

    def jobs(self):
        seeds = list(self.config.seeds.init)
        for c in self.cells():
            v = c.method.split(":", 1)[1]
            for s in ([0] if v in ("spec-i", "B-i", "A1") or v in DET.values() else seeds):
                yield c, s

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def run_step(self, cell: Cell, seed: int, step: Any, scale: float = 1.0) -> Dict[str, Any]:
        from ...common import pde_models as M
        from ._det import run_det
        from ...common.pde_problems import Problem
        from ...common.pde_train import run_one
        t0 = time.perf_counter()
        fac = dict(cell.factors)
        var, task = cell.method.split(":", 1)[1], cell.target.split(":", 1)[1]
        cfg, budget = fac["param"], fac["budget"]
        if var in DET.values():
            arch = next(a for a, v in DET.items() if v == var)
            r = run_det(task, _par(cfg), arch)
        else:
            pb = Problem(task, _par(cfg))
            Xtr, Xte = pb.train_points(), pb.test_grid()
            lo2, hi2 = M.interval2(pb, Xtr)
            r = run_one(var, pb, Xtr, Xte, lo2, hi2, seed, 2 if budget == "x2" else 1, scale)
        node = {"status": r["status"]} if r["status"] == "ok" else {"status": r["status"], "error": r["error"]}
        m = {k: v for k, v in r.items() if k not in KEEP_OUT}
        m["part"] = _part(var, task, cfg, budget)
        return {"node": node, "metrics": m, "timing": {"seconds": time.perf_counter() - t0}}

    def stored_records(self) -> List[Dict[str, Any]]:
        paths = self.config.task_params.get("legacy_raw")
        if not paths:
            return []
        out = []
        root = self.config.root
        pats = [paths] if isinstance(paths, str) else list(paths)
        import glob as _g
        files = sorted(f for p in pats for f in _g.glob(p if os.path.isabs(p) else os.path.join(root, p))
                       if not f.endswith(".stamp.json"))
        for fpath in files:
            stem = os.path.basename(fpath)[len("ES5-"):-len(".json")]
            for r in legacy_raw(fpath)[0]["records"]:
                if stem == "deterministic":
                    var, budget, seed = DET[r["arch"]], "none", 0
                else:
                    var, budget = r["variant"], ("x2" if stem.endswith("-x2") else "x1")
                    seed = 0 if r["seed"] is None else int(r["seed"])
                cfg = stem.split("-")[1] if stem != "deterministic" else str(r["param"])
                c = _cell(var, r["task"], cfg, budget)
                node = {"status": r["status"]} if r["status"] == "ok" else {"status": r["status"],
                                                                             "error": r.get("error")}
                m = {k: v for k, v in r.items() if k not in KEEP_OUT}
                m["part"] = stem
                out.append({"experiment": self.config.name, "cell": c.key, "factors": dict(c.factors),
                            "seed": seed, "step": 0, "method": c.method, "method_name": c.method,
                            "target": c.target, "status": "ok", "node": node, "metrics": m, "timing": {}})
        return out
