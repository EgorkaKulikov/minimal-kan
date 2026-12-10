"""Least-squares parameter sweep: error against the number of parameters P, method by method.

One job = (method, target) cell; its steps are the budgets P of the declared grid (``lsq.sweep.p_grid``).
At each P the method's configuration is selected by the equal 10 + 6 scheme on selection data seeds and
refitted on the final data seeds (``lsq.sweep.select`` / ``final``); the sweep stops when eps = 1e-5 holds
at the last three computed P for every final seed (``lsq.sweep.holds_all``).  Fits are linear least squares
(no optimiser), so a step is a pure function of (config, cell, P): ``seeds.init`` is a single dummy seed.

Methods (config ``methods``, label = method id used in records and analysis):
  lsq-ms-select (phi_hat: minimal spline, family and shape selected), lsq-ms-B (quadratic B-splines as
  minimal splines of family B), lsq-bspline3 (cubic B-splines), lsq-chebyshev, lsq-fourier,
  lsq-fourier-periodic, lsq-rbf.
task_params: final_seeds (list; default 1..10 = ``seeds.data``), selection_seeds (default 101, 102, 103),
  region_errors (bool: errors away from a kink / peak, addendum T-ML-12L-p1), legacy_raw (path of node rows
  in the former format, relative to the experiment directory; read by ``stored_records``).
A record: ``step`` = P, ``node`` = the node row (former format: K, chosen, val, K_eff, sel_log, final, ...),
``metrics.rmse_test`` = median test RMSE over the final seeds.
"""
from __future__ import annotations

import json
import os
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

from ..config import ConfigError
from ..registry import register
from .base import Cell, Task

__all__ = ["LsqSweepTask", "LSQ_METHODS", "node_to_record", "record_to_node"]

LSQ_METHODS = {"lsq-ms-select": "phi_hat", "lsq-ms-B": "B", "lsq-bspline3": "bspl3",
               "lsq-chebyshev": "cheb", "lsq-fourier": "fourier", "lsq-fourier-periodic": "fourier_per",
               "lsq-rbf": "rbf"}
_DOC = {"phi_hat": "minimal-spline edge, family and shape selected (10 + 6)",
        "B": "quadratic B-spline edge (minimal splines of family B), margin axis",
        "bspl3": "cubic B-spline edge, margin axis", "cheb": "Chebyshev edge, domain half-width axis",
        "fourier": "Fourier edge, base frequency axis", "fourier_per": "periodic Fourier edge, period axis",
        "rbf": "Gaussian RBF edge, width-ratio axis"}
for _name, _mid in LSQ_METHODS.items():
    register("method", _name, doc=f"[lsq-sweep] {_DOC[_mid]}")(_mid)

NODE_KEYS = ("K", "chosen", "val", "K_eff", "n_admissible", "n_solves", "t_select", "sel_log", "final")


def _median_rmse(final: List[Dict[str, Any]]) -> Optional[float]:
    v = [f["rmse"] for f in final if f.get("status") == "ok"]
    return float(statistics.median(v)) if v else None


def node_to_record(row: Dict[str, Any], experiment: str) -> Dict[str, Any]:
    """A node row of the former format (target, method, P_budget, ...) -> a bench record."""
    node = {k: row[k] for k in ("target", "cls", "method", "P_budget", "status") + NODE_KEYS if k in row}
    for k in ("seconds", "commit", "dirty", "protocol", "ms_frames", "region_addendum"):
        if k in row:
            node[k] = row[k]
    rmse = _median_rmse(row.get("final", [])) if row.get("status") == "ok" else None
    return {"experiment": experiment, "cell": f"{row['method']}|{row['target']}", "factors": {},
            "seed": 0, "step": int(row["P_budget"]), "method": row["method"], "target": row["target"],
            "status": "ok", "node": node, "metrics": {"rmse_test": rmse},
            "timing": {"seconds": row.get("seconds")}}


def record_to_node(rec: Dict[str, Any]) -> Dict[str, Any]:
    return dict(rec["node"])


@register("task", "lsq-sweep", doc="error vs number of parameters by least squares (P grid, 10 + 6 selection)")
class LsqSweepTask(Task):
    name = "lsq-sweep"
    needs_budget = False
    # bookkeeping of the former driver (commit, flags, labels) is not recomputed by a resample
    resample_ignore = (r"^commit$", r"^dirty$", r"^protocol$", r"^ms_frames$", r"^region_addendum$")

    def __init__(self, config) -> None:
        super().__init__(config)
        from ..lsq import sweep as ML, targets as T
        self.ML, self.T = ML, T
        selection, final = self._selection_seeds(), self._final_seeds()
        for name, seeds in (("selection_seeds", selection), ("final_seeds", final)):
            if not seeds or len(set(seeds)) != len(seeds):
                raise ConfigError(f"task_params.{name}: must be nonempty and unique")
        if set(selection) & set(final):
            raise ConfigError("task_params.selection_seeds and final_seeds must be disjoint")

    def _mid(self, cell: Cell) -> str:
        spec = next(m for m in self.config.methods if m.key == cell.method)
        return LSQ_METHODS[spec.name]

    def jobs(self):
        for c in self.cells():
            yield c, int(self.config.seeds.init[0])

    def steps(self, cell: Cell) -> List[int]:
        return self.ML.p_grid(self.T.get(cell.target).dim)

    def _final_seeds(self) -> Tuple[int, ...]:
        tp = self.config.task_params
        return tuple(int(s) for s in tp.get("final_seeds", self.config.seeds.data))

    def _selection_seeds(self) -> Tuple[int, ...]:
        return tuple(int(s) for s in self.config.task_params.get("selection_seeds", self.ML.SEL_SEEDS))

    def _history(self, records: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        return [r["node"].get("final", []) if r["node"].get("status") == "ok" else [] for r in records]

    def stop(self, cell: Cell, seed: int, history: List[Dict[str, Any]]) -> bool:
        return self.ML.holds_all(self._history(history), 1e-5, final_seeds=self._final_seeds())

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        import torch
        torch.set_num_threads(int(self.config.task_params.get("threads", 1)))
        from ..lsq import region as RG
        tp = self.config.task_params
        name, P, method = cell.target, int(step), self._mid(cell)
        tgt = self.T.get(name)
        t0 = time.perf_counter()
        sel = self.ML.select(method, name, P, seeds=self._selection_seeds())
        node: Dict[str, Any] = {"target": name, "cls": tgt.cls, "method": cell.method, "P_budget": P}
        if sel is None:
            node["status"] = "no valid selection"
        else:
            extra = RG.extra_for(tgt) if tp.get("region_errors") else None
            fin = self.ML.final(name, P, sel, seeds=self._final_seeds(), extra=extra)
            node.update(status="ok", K=sel["K"], chosen=sel["chosen_desc"], val=sel["val"],
                        K_eff=sel["K_eff"], n_admissible=sel["n_admissible"], n_solves=sel["n_solves"],
                        t_select=sel["t_select"],
                        sel_log=[e for e in sel["log"] if e.get("admissible")], final=fin)
        sec = time.perf_counter() - t0
        node["seconds"] = sec
        rmse = _median_rmse(node.get("final", [])) if node["status"] == "ok" else None
        node = json.loads(json.dumps(node, default=float))   # JSON normal form, as written to raw
        return {"node": node, "metrics": {"rmse_test": rmse},
                "timing": {"seconds": sec}}

    def stored_records(self) -> List[Dict[str, Any]]:
        p = self.config.task_params.get("legacy_raw")
        if not p:
            return []
        from ..common.jsonl import read_records
        path = p if os.path.isabs(p) else os.path.join(self.config.root or os.getcwd(), p)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"task_params.legacy_raw: {path}")
        return [node_to_record(row, self.config.name) for row in read_records(path)]

    def resample_summary(self, pairs):
        """Same chosen configuration, same eps indicators (rmse <= 1e-3 / 1e-5 per final seed), max rel
        diff of the final test RMSE: the quantities the outcome rule uses."""
        same_choice = same_ind = n = 0
        max_rel_rmse = 0.0
        for old, new in pairs:
            o, f = old["node"], new["node"]
            n += 1
            same_choice += o.get("chosen") == f.get("chosen") and o.get("K") == f.get("K")
            ind = lambda nd: [(x.get("status"), x.get("rmse", 1.0) <= 1e-3, x.get("rmse", 1.0) <= 1e-5)  # noqa: E731
                              for x in nd.get("final", [])]
            same_ind += ind(o) == ind(f)
            for a, b in zip(o.get("final", []), f.get("final", [])):
                if a.get("status") == "ok" and b.get("status") == "ok":
                    d = abs(a["rmse"] - b["rmse"]) / max(abs(a["rmse"]), abs(b["rmse"]), 1e-300)
                    max_rel_rmse = max(max_rel_rmse, d)
        return {"steps": n, "same_chosen_configuration": same_choice, "same_eps_indicators": same_ind,
                "max_rel_diff_final_rmse": max_rel_rmse}
