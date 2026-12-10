"""Approximation experiments E0 / E5 / E5b / E16: least squares on minimal-spline edges, no training.

Ported so far: E0 (``experiments/lsq-accuracy-ceiling``), the least-squares ceiling of one edge, E5
(``experiments/multidim-ceiling``: task ``md-ceiling`` in ``_md_task``, analysis kind ``md-ceiling``) and E5b
(``experiments/identity-cost-depth``: task ``identity-depth`` in ``_id_task``, analysis kind ``identity-depth``) and
E16 (``experiments/structure-classes``: task ``structure-classes`` in ``_st_task``, analysis kind
``structure-classes``) and E15 (``experiments/basis-stability``: task ``basis-stability`` in ``_bs_task``,
analysis kind ``basis-stability``).

Task ``lsq-ceiling``: one cell = (method, target, n) or, for the shape-parameter scan, (method, target, n,
ratio); each cell is a sequential task with the single step 0, so that stored records of the former format
(``task_params.legacy_raw``, read in place) take part in ``mkbench analyse`` and ``mkbench resample``.
Methods (``params`` in the config):
  lsq-ms             minimal-spline edge, ``family`` B | T (``gamma``) | H (``kappa``);
  lsq-ms-scan        minimal-spline edge with gamma = ``gamma0`` x ratio (cells from ``task_params.scan``);
  lsq-bspline-cubic  cubic B-spline reference of equal budget (G = n - 1).
task_params: ns (grid sizes of the matrix), scan {target, ns, ratios}, legacy_raw (former E0-matrix.json).
Record: ``node.gate_reasons``; ``metrics`` = rmse_test, linf, cond, gate, n_basis (scan: rmse_test, gamma).
Targets ``e:<name>`` (``_targets``), analysis kind ``lsq-ceiling`` (``analysis``, ``tables``).
"""
from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Mapping
from typing import Any, Dict, List

from ...analysis import register_analysis
from ...config import ConfigError, ExperimentConfig
from ...registry import REGISTRY, get, register
from ...tasks.base import Cell, Task
from . import analysis as _analysis
from . import tables as _tables
from . import md_analysis as _md_analysis
from . import md_tables as _md_tables
from . import _md_task  # noqa: F401  (registers the task md-ceiling and its methods)
from . import _id_task  # noqa: F401  (registers the task identity-depth and the target e:identity)
from . import id_analysis as _id_analysis
from . import id_tables as _id_tables
from . import _st_task  # noqa: F401  (registers the task structure-classes and the E16 targets)
from . import st_analysis as _st_analysis
from . import st_tables as _st_tables
from . import _bs_task  # noqa: F401  (registers the task basis-stability, method and the e15:<block> targets)
from . import bs_analysis as _bs_analysis
from . import bs_tables as _bs_tables
from ._fit import cubic_reference, fit_design, fit_ms, gated_basis
from ._targets import make_targets

for _name, _t in make_targets().items():
    REGISTRY.add("target", _name, _t, doc=f"[approx_e] {_t.formula} on [0, 1], sup = 1 ({_t.norm})")

register("method", "lsq-ms", doc="[lsq-ceiling] least squares on a minimal-spline edge (family B | T | H)")("lsq-ms")
register("method", "lsq-ms-scan", doc="[lsq-ceiling] minimal-spline T edge, gamma = gamma0 x ratio")("lsq-ms-scan")
register("method", "lsq-bspline-cubic", doc="[lsq-ceiling] cubic B-spline edge, G = n - 1")("lsq-bspline-cubic")
register_analysis("lsq-ceiling", _analysis.analyse, _tables.render)
register_analysis("md-ceiling", _md_analysis.analyse, _md_tables.render)
register_analysis("identity-depth", _id_analysis.analyse, _id_tables.render)
register_analysis("structure-classes", _st_analysis.analyse, _st_tables.render)
register_analysis("basis-stability", _bs_analysis.analyse, _bs_tables.render)

NS_DEFAULT = (5, 10, 20, 40, 80)


@register("task", "lsq-ceiling", doc="least-squares ceiling of one edge: method x target x n (+ shape scan)")
class LsqCeilingTask(Task):
    name = "lsq-ceiling"
    needs_budget = False

    @staticmethod
    def validate_config(config: ExperimentConfig, registry) -> None:
        if not any(m.name == "lsq-ms-scan" for m in config.methods):
            return
        where = "task_params.scan"
        scan = config.task_params.get("scan")
        if not isinstance(scan, Mapping):
            raise ConfigError(f"{where}: a mapping is required for lsq-ms-scan")
        fields = ("target", "ns", "ratios")
        for field in scan:
            if field not in fields:
                raise ConfigError(f"{where}.{field}: unknown field")
        for field in fields:
            if field not in scan:
                raise ConfigError(f"{where}.{field}: required for lsq-ms-scan")

        target = scan["target"]
        if not isinstance(target, str) or not target.strip():
            raise ConfigError(f"{where}.target: expected a non-empty target name")
        registry.check("target", target, f"{where}.target")

        for field in ("ns", "ratios"):
            if not isinstance(scan[field], (list, tuple)) or not scan[field]:
                raise ConfigError(f"{where}.{field}: expected a non-empty list or tuple")

        for i, value in enumerate(scan["ns"]):
            message = f"{where}.ns[{i}]: expected an integer >= 2"
            try:
                n = int(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ConfigError(message) from exc
            if isinstance(value, bool) or n < 2 or (not isinstance(value, str) and value != n):
                raise ConfigError(message)

        for i, value in enumerate(scan["ratios"]):
            message = f"{where}.ratios[{i}]: expected a finite number > 0"
            try:
                ratio = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ConfigError(message) from exc
            if isinstance(value, bool) or not math.isfinite(ratio) or ratio <= 0:
                raise ConfigError(message)

    def _spec(self, cell: Cell):
        return next(m for m in self.config.methods if m.key == cell.method)

    def _ns(self) -> List[int]:
        return [int(n) for n in self.config.task_params.get("ns", NS_DEFAULT)]

    def cells(self) -> List[Cell]:
        scan = self.config.task_params.get("scan") or {}
        out: List[Cell] = []
        for m in self.config.methods:
            if m.name == "lsq-ms-scan":
                for n in scan.get("ns", []):
                    for r in scan.get("ratios", []):
                        out.append(Cell(m.key, str(scan["target"]), (("n", int(n)), ("ratio", float(r)))))
                continue
            for t in self.config.targets:
                for n in self._ns():
                    out.append(Cell(m.key, t, (("n", n),)))
        return out

    def jobs(self):
        for c in self.cells():
            yield c, int(self.config.seeds.init[0])

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        spec, fac = self._spec(cell), dict(cell.factors)
        n, f = int(fac["n"]), get("target", cell.target).edge
        reasons: List[str] = []
        if spec.name == "lsq-bspline-cubic":
            cb = cubic_reference(n)
            metrics = fit_design(lambda t, _b=cb: _b(t), f)
        else:
            params = dict(spec.params)
            if spec.name == "lsq-ms-scan":
                params["gamma"] = float(params.pop("gamma0")) * float(fac["ratio"])
            basis, reasons = gated_basis(params, n)
            if basis is None:
                metrics = {"rmse_test": float("nan"), "gate": False}
            else:
                metrics = fit_ms(basis, f)
            if spec.name == "lsq-ms-scan":
                metrics = {"rmse_test": metrics["rmse_test"], "gamma": params["gamma"]}
        return {"node": {"gate_reasons": reasons}, "metrics": metrics,
                "timing": {"seconds": time.perf_counter() - t0}}

    # -- stored records of the former format ---------------------------------------------------------
    def _record(self, cell: Cell, node: Dict[str, Any], metrics: Dict[str, Any]) -> Dict[str, Any]:
        return {"experiment": self.config.name, "cell": cell.key, "factors": dict(cell.factors), "seed": 0,
                "step": 0, "method": cell.method, "method_name": self._spec(cell).name, "target": cell.target,
                "status": "ok", "node": node, "metrics": metrics, "timing": {}}

    def stored_records(self) -> List[Dict[str, Any]]:
        p = self.config.task_params.get("legacy_raw")
        if not p:
            return []
        path = p if os.path.isabs(p) else os.path.join(self.config.root or os.getcwd(), p)
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        keys = {m.key for m in self.config.methods}
        reasons = {(g["target"], g["label"], int(g["n"])): list(g["reasons"]) for g in d.get("gate_log", [])}
        out = []
        for k, v in d["matrix"].items():
            tgt, lab, n = k.split("|")
            if lab not in keys:
                continue
            m = {"rmse_test": v["rmse"], "gate": v["gate"]}
            if v["gate"]:
                m.update(linf=v["linf"], cond=v["cond"], n_basis=v["n_basis"])
            node = {"gate_reasons": reasons.get((tgt, lab, int(n)), [])}
            out.append(self._record(Cell(lab, f"e:{tgt}", (("n", int(n)),)), node, m))
        scan = self.config.task_params.get("scan") or {}
        skey = next((m.key for m in self.config.methods if m.name == "lsq-ms-scan"), None)
        if skey is not None:
            for k, v in d.get("gamma_scan", {}).items():
                n, r = k.split("|")
                cell = Cell(skey, str(scan["target"]), (("n", int(n)), ("ratio", float(r))))
                out.append(self._record(cell, {"gate_reasons": []}, {"rmse_test": v["rmse"], "gamma": v["gamma"]}))
        return out
