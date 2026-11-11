"""Task ``basis-stability`` (former E15: ``run_e15_stability.py`` and ``run_e15_scale.py``): conditioning,
closeness to degeneration, loss of accuracy and working range of the quadratic minimal-spline bases B, T_gamma,
H_{kappa,kappa} on [-1, 1] against classical B-splines, no fitting and no training.

Cells: one per row of a former block -- (method, target 'e15:<block>', row=i), each a sequential task with the
single step 0, so that the stored rows of the former raw files (``task_params.legacy_stability`` /
``legacy_scale``, read in place) take part in ``mkbench analyse`` and ``mkbench resample``.  The row is computed by
``_bs_blocks.compute(block, specs(block)[i], frame)`` on ``minimal_kan.basis``; method ``basis-stability``,
params ``frame``: local (LocalTrig / LocalHyp, library default) | classical (Trig / Hyp(k, k)).
Record: node = {block, row}; metrics = the row in the shape of the former raw file.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

from ...registry import REGISTRY, register
from ...tasks.base import Cell, Task
from . import _bs_blocks as BB

STABILITY_BLOCKS = ("families", "scale_scan", "scale_invariance", "shift", "substitution", "ranges", "mp_control")
SCALE_BLOCKS = ("scale", "thresholds", "repro_far", "pi_fine", "pi_exact", "dimensions")

for _b in BB.BLOCKS:
    REGISTRY.add("target", f"e15:{_b}", _b, doc=f"[approx_e, E15] rows of the former block '{_b}' (no target function)")
register("metric", "gram_cond", doc="[basis-stability] spectral condition number of the Gram matrix "
         "(8-point Gauss-Legendre per interval)")("gram_cond")
register("method", "basis-stability", doc="[basis-stability] stability indicators of the minimal-spline bases "
         "(frame local | classical)")("basis-stability")


def legacy_rows(stab: Dict[str, Any], scale: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Rows of the former raw files per block (the derived rows -- den_min_spread, window_all_ok -- excluded)."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    if stab:
        out.update(families=stab["families"]["rows"], scale_scan=stab["scale_scan"]["rows"],
                   scale_invariance=[r for r in stab["scale_invariance"]["rows"] if r["n"] != -1],
                   shift=stab["shift"]["rows"], substitution=stab["shift"]["substitution"],
                   ranges=[stab["ranges"][f] for f in ("T", "H", "B")], mp_control=stab["mp_control"]["rows"])
    if scale:
        out.update(scale=scale["scale"]["rows"], thresholds=scale["thresholds"]["rows"],
                   repro_far=scale["repro_far"]["rows"], pi_fine=scale["pi_window"]["fine"],
                   pi_exact=scale["pi_window"]["exact"], dimensions=scale["dimensions"]["rows"])
    return out


@register("task", "basis-stability", doc="stability indicators and working range of the minimal-spline bases "
          "(former E15)")
class BasisStabilityTask(Task):
    name = "basis-stability"
    needs_budget = False
    # former fields not recomputed: 'config' (core BasisConfig text), the gate path of the former core
    resample_ignore = (r"^config$", r"^gate_repro$", r"^gate_reasons$", r"^error$")

    def _spec(self, cell: Cell):
        return next(m for m in self.config.methods if m.key == cell.method)

    def cells(self) -> List[Cell]:
        out: List[Cell] = []
        for m in self.config.methods:
            for t in self.config.targets:
                for i in range(len(BB.specs(t.split(":", 1)[1]))):
                    out.append(Cell(m.key, t, (("row", i),)))
        return out

    def jobs(self):
        for c in self.cells():
            yield c, 0

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        block, i = cell.target.split(":", 1)[1], int(dict(cell.factors)["row"])
        frame = str(self._spec(cell).params.get("frame", "local"))
        row = BB.compute(block, BB.specs(block)[i], frame)
        return {"node": {"block": block, "row": i}, "metrics": row,
                "timing": {"seconds": time.perf_counter() - t0}}

    # -- stored records of the former format ---------------------------------------------------------
    def _load(self, key: str):
        p = self.config.task_params.get(key)
        if not p:
            return None
        path = p if os.path.isabs(p) else os.path.join(self.config.root or os.getcwd(), p)
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def stored_records(self) -> List[Dict[str, Any]]:
        rows = legacy_rows(self._load("legacy_stability"), self._load("legacy_scale"))
        if not rows:
            return []
        m = self.config.methods[0]
        out = []
        for t in self.config.targets:
            block = t.split(":", 1)[1]
            for i, r in enumerate(rows.get(block, [])):
                cell = Cell(m.key, t, (("row", i),))
                out.append({"experiment": self.config.name, "cell": cell.key, "factors": dict(cell.factors),
                            "seed": 0, "step": 0, "method": m.key, "method_name": m.name, "target": t,
                            "status": "ok", "node": {"block": block, "row": i}, "metrics": r, "timing": {}})
        return out
