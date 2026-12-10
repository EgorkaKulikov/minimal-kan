"""ODE collocation experiments ES1 + ES3 (former experiments/kan2): implements the task type ``ode``.

ES1: boundary layer -eps u'' + u' = f on [0, 1], collocation on TE(1/eps) / EP(1/eps, 2/eps) vs B, cubic
B-splines, Chebyshev on three grids; ES3: four linear ODEs with closed-form solutions (H, ET, T3, T1).
Task ``ode``: one cell = (method = generator, target = es1:<f> | es3:<problem>, eps, N, grid, scheme);
a sequential task with the single step 0 so that stored records of the former format
(``task_params.legacy_raw``, read in place) take part in ``mkbench analyse`` / ``mkbench resample``.
task_params: part (ES1 | ES3), legacy_raw (list of former raw json files).  The cells are the stored design of the
part restricted to config.methods / config.targets (``common.layout.select_cells``: a listed method or target
without a cell in the design is a ConfigError).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from ...common.layout import select_cells
from ...common.archived_records import legacy_raw
from ...registry import REGISTRY, register
from ...tasks.base import Cell, Task
from . import _cell
from . import analysis as _analysis
from ...analysis import register_analysis

KEEP_OUT = ("exp", "f", "problem", "eps", "N", "grid", "scheme", "gen", "status", "error", "t_sec")

for _g in ("B", "TE", "EP", "H", "ET", "T1", "T3", "CB3", "CHEB"):
    register("method", f"ode:{_g}", doc=f"[ode_e] collocation on generator {_g}")(f"ode:{_g}")
REGISTRY.add("metric", "ode-E", lambda model, data: float("nan"),
             doc="[ode_e] relative L2 error of the collocation solution (record field metrics.E)")
for _t in ("es1:f1", "es1:f2", "es3:a", "es3:b", "es3:c", "es3:d"):
    REGISTRY.add("target", _t, _t, doc=f"[ode_e] closed-form problem {_t}")

register_analysis("ode-collocation", _analysis.analyse, _analysis.render)


def _replaces_stub(name: str) -> bool:
    """True if ``name`` is registered only as the interface stub (tasks.stubs); this suite implements it."""
    if not REGISTRY.has("task", name):
        return False
    e = REGISTRY._items["task"].get(name)
    return e is not None and "[interface only]" in e.doc


def _cell_of(part, fid, eps, N, g, s, gen) -> Cell:
    tgt = f"{part.lower()}:{fid}"
    return Cell(f"ode:{gen}", tgt, (("eps", eps), ("N", int(N)), ("grid", g), ("scheme", s)))


@register("task", "ode", doc="ODE collocation on minimal splines (ES1 boundary layer, ES3 closed-form ODEs)",
          replace=_replaces_stub("ode"))
class OdeTask(Task):
    name = "ode"
    needs_budget = False
    resample_ignore = (r"^t_sec$",)

    def _part(self) -> str:
        return str(self.config.task_params.get("part", "ES1"))

    def cells(self) -> List[Cell]:
        part = self._part()
        combos = _cell.es1_combos() if part == "ES1" else _cell.es3_combos()
        return select_cells(self.config, [_cell_of(part, *c) for c in combos], f"part {part}")

    def jobs(self):
        for c in self.cells():
            yield c, 0

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        fac = dict(cell.factors)
        gen, pid = cell.method.split(":", 1)[1], cell.target.split(":", 1)[1]
        fn = _cell.es1_cell if self._part() == "ES1" else _cell.es3_cell
        try:
            m = fn(pid, fac["eps"], fac["N"], fac["grid"], fac["scheme"], gen)
            node = {"status": "ok"}
        except Exception as ex:  # recorded, never silently dropped (as the former scripts)
            m, node = {}, {"status": "error", "error": f"{type(ex).__name__}: {ex}"}
        return {"node": node, "metrics": m, "timing": {"seconds": time.perf_counter() - t0}}

    def stored_records(self) -> List[Dict[str, Any]]:
        paths = self.config.task_params.get("legacy_raw")
        if not paths:
            return []
        part, out = self._part(), []
        for d in legacy_raw(paths, root=self.config.root):
            for r in d["records"]:
                fid = r["f"] if part == "ES1" else r["problem"]
                c = _cell_of(part, fid, r["eps"], r["N"], r["grid"], r["scheme"], r["gen"])
                node = {"status": r["status"]} if r["status"] == "ok" else {"status": r["status"],
                                                                            "error": r.get("error")}
                out.append({"experiment": self.config.name, "cell": c.key, "factors": dict(c.factors),
                            "seed": 0, "step": 0, "method": c.method, "method_name": c.method,
                            "target": c.target, "status": "ok", "node": node,
                            "metrics": {k: v for k, v in r.items() if k not in KEEP_OUT}, "timing": {}})
        return out
