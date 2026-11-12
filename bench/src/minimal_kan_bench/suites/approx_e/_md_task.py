"""Task ``md-ceiling`` (former E5, ``run_e5_multidim.py``): multivariate targets, the L = 1 least-squares
ceiling without training and Adam training of the same variants at L = 1 (and L = 2 on chosen targets).

Cells (each a sequential task with the single step 0, so that stored records of the former format take part in
``mkbench analyse`` and ``mkbench resample``):
  ceiling  (method, target, n, part='ceiling')        seed 0      -- ``joint_lsq_L1``;
  training (method, target, n, part='train', L)       seeds.init  -- ``train_best`` (former protocol).
Methods: ``md-ms`` (minimal-spline edges, ``family`` B | T (``gamma``) | H (``kappa``), gated as in E0) and
``md-bspline-cubic`` (cubic B-splines, G = n - 1).
task_params: n, depths {L: [targets] | 'all'}, n_train, n_test, sigma_c, legacy_raw (former E5-multidim.json).
budget: steps (epochs), lr, check_every.  seeds.data[0] = data seed of every training run.
Record: node = {structure, amplitude, matched, kind (ceiling)}; metrics = rmse_test (+ linf, cond, n_params,
best_epoch of fresh runs; not in the stored file, therefore not compared by resample).
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

from ...registry import get, register
from ...tasks.base import Cell, Task
from ._fit import cubic_reference, gated_basis
from ._md_fit import joint_lsq_L1, make_kan, train_best

register("method", "md-ms", doc="[md-ceiling] minimal-spline KAN edges (family B | T | H), L=1 LSQ ceiling "
         "and training")("md-ms")
register("method", "md-bspline-cubic", doc="[md-ceiling] cubic B-spline KAN edges, G = n - 1")("md-bspline-cubic")


def _node(t) -> Dict[str, Any]:
    return {"structure": t.structure, "amplitude": t.scale, "matched": dict(t.matched)}


@register("task", "md-ceiling", doc="multivariate targets: L=1 least-squares ceiling and training (former E5)")
class MdCeilingTask(Task):
    name = "md-ceiling"
    needs_budget = True
    resample_ignore = (r"^linf$", r"^cond$", r"^n_params$", r"^best_epoch$")

    def _spec(self, cell: Cell):
        return next(m for m in self.config.methods if m.key == cell.method)

    def _n(self) -> int:
        return int(self.config.task_params.get("n", 10))

    def _depths(self) -> Dict[int, List[str]]:
        dep = self.config.task_params.get("depths") or {1: "all"}
        return {int(L): (list(self.config.targets) if ts == "all" else [str(t) for t in ts])
                for L, ts in dep.items()}

    def cells(self) -> List[Cell]:
        n, out = self._n(), []
        for t in self.config.targets:
            for m in self.config.methods:
                out.append(Cell(m.key, t, (("n", n), ("part", "ceiling"))))
        for L, ts in sorted(self._depths().items()):
            for t in ts:
                for m in self.config.methods:
                    out.append(Cell(m.key, t, (("n", n), ("part", "train"), ("L", L))))
        return out

    def jobs(self):
        for c in self.cells():
            if dict(c.factors)["part"] == "ceiling":
                yield c, 0
            else:
                for s in self.config.seeds.init:
                    yield c, int(s)

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        spec, fac = self._spec(cell), dict(cell.factors)
        n, tgt = int(fac["n"]), get("target", cell.target)
        cubic = spec.name == "md-bspline-cubic"
        node = _node(tgt)
        if fac["part"] == "ceiling":
            if cubic:
                cb = cubic_reference(n)
                design = (lambda x, _b=cb: _b(x))
            else:
                basis, reasons = gated_basis(dict(spec.params), n)
                if basis is None:
                    return {"node": {**node, "gate_reasons": reasons}, "metrics": {"rmse_test": float("nan")},
                            "timing": {"seconds": time.perf_counter() - t0}}
                design = (lambda x, _b=basis: _b.dense(x))
            c = joint_lsq_L1(design, tgt)
            node["kind"] = c.pop("kind")
            metrics = {"rmse_test": c["rmse"], "linf": c["linf"], "cond": c["cond"], "n_params": c["n_params"]}
        else:
            L = int(fac["L"])
            widths = [tgt.d] + [2] * (L - 1) + [1]
            params = {"family": "cubic"} if cubic else dict(spec.params)
            if not cubic and gated_basis(params, n)[0] is None:
                raise ValueError(f"{cell.key}: basis rejected by the gate")
            b, tp = self.config.budget, self.config.task_params
            model = make_kan(params, widths, n, sigma_c=float(tp.get("sigma_c", 0.1)))
            r = train_best(model, tgt, seed, data_seed=int(self.config.seeds.data[0]),
                           n_train=int(tp.get("n_train", 1200)), n_test=int(tp.get("n_test", 3000)),
                           epochs=int(b.steps), lr=float(b.lr), check_every=int(b.check_every),
                           legacy_stop_on_test=bool(tp.get("legacy_stop_on_test", False)))
            metrics = {"rmse_test": r["rmse"], "linf": r["linf"], "best_epoch": r["best_epoch"],
                       "n_params": r["n_params"]}
        return {"node": node, "metrics": metrics, "timing": {"seconds": time.perf_counter() - t0}}

    # -- stored records of the former format ---------------------------------------------------------
    def _record(self, cell: Cell, seed: int, node: Dict[str, Any], rmse: float) -> Dict[str, Any]:
        return {"experiment": self.config.name, "cell": cell.key, "factors": dict(cell.factors), "seed": seed,
                "step": 0, "method": cell.method, "method_name": self._spec(cell).name, "target": cell.target,
                "status": "ok", "node": node, "metrics": {"rmse_test": rmse}, "timing": {}}

    def stored_records(self) -> List[Dict[str, Any]]:
        p = self.config.task_params.get("legacy_raw")
        if not p:
            return []
        path = p if os.path.isabs(p) else os.path.join(self.config.root or os.getcwd(), p)
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        keys, n, seeds = {m.key for m in self.config.methods}, self._n(), list(self.config.seeds.init)
        out = []
        for nm, s in d.items():
            tname = f"e:{nm}"
            node = {"structure": s["structure"], "amplitude": s["amplitude"], "matched": s["matched"]}
            for lab, v in s["ceiling"].items():
                if lab in keys:
                    out.append(self._record(Cell(lab, tname, (("n", n), ("part", "ceiling"))), 0,
                                            {**node, "kind": s["kind"]}, v))
            for k, tr in s.items():
                if not k.startswith("train_L="):
                    continue
                L = int(k.split("=")[1])
                for lab, vals in tr.items():
                    if lab not in keys:
                        continue
                    cell = Cell(lab, tname, (("n", n), ("part", "train"), ("L", L)))
                    for sd, v in zip(seeds, vals):
                        out.append(self._record(cell, int(sd), dict(node), v))
        return out
