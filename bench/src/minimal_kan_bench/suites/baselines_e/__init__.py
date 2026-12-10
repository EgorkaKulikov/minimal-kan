"""Equal-budget baselines (T-ML-10): selection of configurations of 8 methods at equal parameter count P.

Ported: the pilot of T-ML-10 (``experiments/equal-budget-baselines``) -- the ranking check 2000 vs 10000
epochs (T-ML-10-p3), the sequential epoch timings and check N5 (RBF-KAN with / without the FastKAN LayerNorm
on [2, 5, 1], README-p7).  The full run (stages select / refit / double / lr of the former run_full.py) has
no stored data and is not planned here.

Task ``equal-budget`` (sequential, one step 0 per job so that the former raw rows, read in place through
``task_params.legacy_raw``, take part in ``mkbench analyse`` / ``resample``).  A cell is
(method, target, part, P, cfg[, ln]); the seed of the record is the selection seed of the job.
  part=pilot   8 methods x 16 configurations x seeds 101-103 on a1 and comp2d_harm at P = 100, one
               training to 10000 epochs, RMSE of the state after 2000 / 10000 epochs (former run_pilot.py);
  part=n5      RBF-KAN on comp2d_harm, P = 100, LayerNorm on / off x 16 configurations x seeds 1-10, report
               point = minimal training loss, slices best-up-to 2000 / 10000 (former check_n5_rbf.py);
  part=timing  8 methods x 2 cells, configuration 0, seed 101, 300 epochs (former run_pilot.py --timings).
``metrics`` = the former record without the job keys (``job_status``: ok | infeasible_P | excluded_lam_h).
Methods ``t10-<method>``, targets ``t10:a1``, ``t10:comp2d_harm``; analysis kind ``equal-budget-pilot``.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple


from ...registry import register
from ...tasks.base import Cell, Task
from . import _models as M

PARTS = ("pilot", "n5", "timing")
JOB_KEYS = ("method", "cfg", "cfg_id", "target", "P", "seed", "epochs", "lr", "phase", "threads", "key",
            "rbf_layernorm", "status")
TARGET_PREFIX = "t10:"


class _Target:
    def __init__(self, name: str) -> None:
        self.name, self.d = name, M.target_dim(name)

    def __call__(self, x):
        return M.target_values(self.name, x)[:, 0]


for _t in M.ARCH:
    register("target", TARGET_PREFIX + _t, doc=f"T-ML-10 target {_t} (sup on the former grid)")(
        (lambda n=_t: _Target(n)))


def _factory(method: str):
    def factory(widths, size: int = 8, layernorm: bool = False, **cfg):
        return M.build(method, cfg, list(widths), int(size), layernorm=layernorm)
    return factory


for _m in M.METHODS:
    register("method", f"t10-{_m}", doc=f"[equal-budget] T-ML-10 method {_m} (size, cfg)")(_factory(_m))


def _cell(method: str, target: str, part: str, P: int, cfg_id: int, ln=None) -> Cell:
    fac: List[Tuple[str, Any]] = [("part", part), ("P", int(P)), ("cfg", int(cfg_id))]
    if ln is not None:
        fac.append(("ln", int(bool(ln))))
    return Cell(method, TARGET_PREFIX + target, tuple(fac))


@register("task", "equal-budget",
          doc="T-ML-10 pilot: configuration selection of 8 methods at equal P (pilot, N5, timings)")
class EqualBudgetTask(Task):
    """task_params: pilot {cells [[target, P]], seeds, epochs, lr}, n5 {target, P, seeds, epochs, lr},
    timing {epochs, seed}, legacy_raw {pilot, n5, timing}, parts (subset of PARTS), threads (default 1)."""
    name = "equal-budget"
    needs_budget = False
    resample_ignore = (r"^wall_s$", r"^s_per_epoch$")

    def __init__(self, config) -> None:
        super().__init__(config)
        self._nodes = None

    # -- plan --------------------------------------------------------------------------------------
    def nodes(self) -> List[Tuple[Cell, int, Dict[str, Any]]]:
        if self._nodes is not None:
            return self._nodes
        tp, out = self.config.task_params, []
        parts = tp.get("parts", list(PARTS))
        g = M.grids()
        if "pilot" in parts:
            p = tp["pilot"]
            for target, P in p["cells"]:
                for m in M.METHODS:
                    for ci, cfg in enumerate(g[m]):
                        for s in p["seeds"]:
                            job = {"part": "pilot", "method": m, "cfg": cfg, "cfg_id": ci, "target": target,
                                   "P": int(P), "seed": int(s), "epochs": list(p["epochs"]), "lr": p["lr"]}
                            out.append((_cell(m, target, "pilot", P, ci), int(s), job))
        if "n5" in parts:
            p = tp["n5"]
            for ln in (True, False):
                for ci, cfg in enumerate(g["rbf"]):
                    for s in p["seeds"]:
                        job = {"part": "n5", "method": "rbf", "cfg": cfg, "cfg_id": ci, "target": p["target"],
                               "P": int(p["P"]), "seed": int(s), "epochs": list(p["epochs"]), "lr": p["lr"],
                               "rbf_layernorm": ln}
                        out.append((_cell("rbf", p["target"], "n5", p["P"], ci, ln), int(s), job))
        if "timing" in parts:
            p = tp["timing"]
            for target, P in tp["pilot"]["cells"]:
                for m in M.METHODS:
                    job = {"part": "pilot", "method": m, "cfg": g[m][0], "cfg_id": 0, "target": target,
                           "P": int(P), "seed": int(p["seed"]), "epochs": [int(p["epochs"])],
                           "lr": tp["pilot"]["lr"]}
                    out.append((_cell(m, target, "timing", P, 0), int(p["seed"]), job))
        self._nodes = out
        return out

    def cells(self) -> List[Cell]:
        return [c for c, _, _ in self.nodes()]

    def jobs(self):
        for c, s, _ in self.nodes():
            yield c, s

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def job_of(self, cell: Cell, seed: int) -> Dict[str, Any]:
        if not hasattr(self, "_by_key"):
            self._by_key = {(c.key, s): j for c, s, j in self.nodes()}
        return self._by_key[(cell.key, int(seed))]

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        from ._jobs import run_job
        job = self.job_of(cell, seed)
        rec = run_job(job, int(self.config.seeds.data[0]), int(self.config.task_params.get("threads", 1)))
        rec["job_status"] = rec.pop("status")
        if dict(cell.factors)["part"] == "timing":
            rec = {k: rec.get(k) for k in ("size", "P_act", "s_per_epoch", "job_status")}
        return {"metrics": rec, "timing": {"seconds": rec.get("wall_s")}}

    # -- former raw rows, read in place -------------------------------------------------------------
    def _record(self, cell: Cell, seed: int, metrics: Dict[str, Any]) -> Dict[str, Any]:
        return {"experiment": self.config.name, "cell": cell.key, "factors": dict(cell.factors),
                "seed": int(seed), "step": 0, "method": cell.method, "target": cell.target, "status": "ok",
                "metrics": metrics, "timing": {"seconds": metrics.get("wall_s")}}

    @staticmethod
    def _metrics(row: Dict[str, Any]) -> Dict[str, Any]:
        m = {k: v for k, v in row.items() if k not in JOB_KEYS}
        m["job_status"] = row["status"]
        return m

    def stored_records(self) -> List[Dict[str, Any]]:
        from ...common.archived_records import legacy_raw
        tp, root = self.config.task_params, self.config.root or os.getcwd()
        raw, parts, out = tp.get("legacy_raw") or {}, tp.get("parts", list(PARTS)), []
        if "pilot" in raw and "pilot" in parts:
            for r in legacy_raw(raw["pilot"], root):
                out.append(self._record(_cell(r["method"], r["target"], "pilot", r["P"], r["cfg_id"]),
                                        r["seed"], self._metrics(r)))
        if "n5" in raw and "n5" in parts:
            for r in legacy_raw(raw["n5"], root):
                c = _cell("rbf", r["target"], "n5", r["P"], r["cfg_id"], r["rbf_layernorm"])
                out.append(self._record(c, r["seed"], self._metrics(r)))
        if "timing" in raw and "timing" in parts:
            seed = int(tp["timing"]["seed"])
            for r in legacy_raw(raw["timing"], root):
                c = _cell(r["method"], r["target"], "timing", r["P"], 0)
                out.append(self._record(c, seed, {"size": r.get("size"), "P_act": r.get("P_act"),
                                                  "s_per_epoch": r.get("s_per_epoch"), "job_status": r["status"]}))
        return out


from . import analysis as _analysis  # noqa: E402,F401  (registers the analysis kind equal-budget-pilot)
