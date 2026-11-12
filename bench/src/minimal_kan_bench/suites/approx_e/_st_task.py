"""Task ``structure-classes`` (former E16: ``run_e16_structure.py`` and ``run_e16_l2_seeds.py``): structural
classes of targets -- polynomial, harmonic, exponential and mixed components; additive, separable and
compositional structure -- under the protocol of E5 (n = 10, Adam, lr 1e-2, 1200 epochs, best test RMSE).

Cells (each a sequential task with the single step 0):
  ceiling  (method, target, n, part='ceiling')            seed 0           -- ``joint_lsq_L1`` (as in E5);
  training (method, target, n, part='train', L)           seeds.init       -- ``train_best``, widths [d, 1] (L = 1)
                                                                              or [d, 2, 1] (L = 2), no base term;
  seeds10  (method, target, n, part='seeds10', L=2)       seed 0           -- the same L = 2 training on every
            seed of ``task_params.seeds10`` (former D-16-1 re-run); the former file keeps only the SORTED values,
            so the record carries ``values`` (sorted) and, for fresh runs, ``rmse_seeds`` in seed order.
Methods: ``md-ms`` and ``md-bspline-cubic`` of the task ``md-ceiling``.  Targets: ``e:<name>`` of E5 and three
E16 targets registered here (``e:mixed1d_md`` -- mixed1d normalised on the 'e56' probe with the former structure
'mixed'; ``e:mix2d_three``; ``e:comp2d_poly``), all with their former structure, formula and match level.
task_params: n, depths {L: [targets] | 'all'}, seeds10, n_train, n_test, sigma_c, legacy_structure (former
E16-structure.json), legacy_l2 (former E16-l2-seeds.json); both read in place.
Record: node = {name, d, formula, structure, amplitude, matched, kind (ceiling)}; metrics = rmse_test (+ linf and
cond of the ceiling; fresh training runs also linf_test, best_epoch, n_params -- not stored, not compared).
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

from ...registry import REGISTRY, get, register
from ...tasks.base import Cell
from . import _targets as T
from ._md_fit import make_kan, train_best
from ._md_task import MdCeilingTask

_E16_TARGETS = {
    "e:mixed1d_md": ("mixed1d", T._Spec(1, T._mixed, "0.4u^2 + sin(8x) + 0.3sh(3u)"), "mixed",
                     {"B": "none", "T": "none", "H": "none"}),
    "e:mix2d_three": ("mix2d_three", T._Spec(2, T._mix2d_three, f"0.4u_1^2 + sin({T.GAMMA_X:g}x_1) + "
                                             f"0.3sh({T.KAPPA_X:g}u_2)"), "mixed",
                      {"B": "none", "T": "none", "H": "none"}),
    "e:comp2d_poly": ("comp2d_poly", T._Spec(2, T._comp2d_poly, "((u_1+u_2)/2)^2"), "compositional",
                      {"B": "approx", "T": "none", "H": "none"}),
}
for _key, (_nm, _sp, _st, _m) in _E16_TARGETS.items():
    _t = T.ETarget(_nm, _sp, norm="e56", structure=_st, matched=_m)
    REGISTRY.add("target", _key, _t, doc=f"[approx_e, E16] {_t.formula}, {_st}, sup = 1 (e56)")

# former target name of the E16 files -> registered name
LEGACY_NAME = {"mixed1d": "e:mixed1d_md"}


def target_key(name: str) -> str:
    return LEGACY_NAME.get(name, f"e:{name}")


def _node(t) -> Dict[str, Any]:
    return {"name": t.name, "d": t.d, "formula": t.formula, "structure": t.structure, "amplitude": t.scale,
            "matched": dict(t.matched)}


@register("task", "structure-classes", doc="structural classes of targets: L=1 ceiling, training at L=1/L=2 and "
          "the L=2 re-run on more seeds (former E16)")
class StructureClassesTask(MdCeilingTask):
    name = "structure-classes"
    needs_budget = True
    resample_ignore = (r"^cond$", r"^n_params$", r"^best_epoch$", r"^linf_test$", r"^rmse_seeds$",
                       r"^best_epochs$")

    def _seeds10(self) -> List[int]:
        return [int(s) for s in self.config.task_params.get("seeds10", [])]

    def cells(self) -> List[Cell]:
        out, n = super().cells(), self._n()
        if self._seeds10():
            for t in self._depths().get(2, []):
                for m in self.config.methods:
                    out.append(Cell(m.key, t, (("n", n), ("part", "seeds10"), ("L", 2))))
        return out

    def jobs(self):
        for c in self.cells():
            if dict(c.factors)["part"] == "train":
                for s in self.config.seeds.init:
                    yield c, int(s)
            else:
                yield c, 0

    def _train(self, cell: Cell, seed: int, L: int) -> Dict[str, Any]:
        spec, tgt, n = self._spec(cell), get("target", cell.target), self._n()
        widths = [tgt.d] + [2] * (L - 1) + [1]
        cubic = spec.name == "md-bspline-cubic"
        params = {"family": "cubic"} if cubic else dict(spec.params)
        if not cubic:
            from ._fit import gated_basis
            if gated_basis(params, n)[0] is None:
                raise ValueError(f"{cell.key}: basis rejected by the gate")
        b, tp = self.config.budget, self.config.task_params
        model = make_kan(params, widths, n, sigma_c=float(tp.get("sigma_c", 0.1)))
        return train_best(model, tgt, seed, data_seed=int(self.config.seeds.data[0]),
                          n_train=int(tp.get("n_train", 1200)), n_test=int(tp.get("n_test", 3000)),
                          epochs=int(b.steps), lr=float(b.lr), check_every=int(b.check_every),
                          legacy_stop_on_test=bool(tp.get("legacy_stop_on_test", False)))

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        fac, tgt = dict(cell.factors), get("target", cell.target)
        if fac["part"] == "ceiling":
            r = super().run_step(cell, seed, step)
            r["node"] = {**_node(tgt), **{k: v for k, v in r["node"].items() if k in ("kind", "gate_reasons")}}
            return r
        if fac["part"] == "train":
            r = self._train(cell, seed, int(fac["L"]))
            metrics = {"rmse_test": r["rmse"], "linf_test": r["linf"], "best_epoch": r["best_epoch"],
                       "n_params": r["n_params"]}
        else:
            runs = [self._train(cell, s, int(fac["L"])) for s in self._seeds10()]
            vals = [x["rmse"] for x in runs]
            metrics = {"values": sorted(vals), "rmse_seeds": vals, "best_epochs": [x["best_epoch"] for x in runs]}
        return {"node": _node(tgt), "metrics": metrics, "timing": {"seconds": time.perf_counter() - t0}}

    # -- stored records of the former format ---------------------------------------------------------
    def _rec(self, cell: Cell, seed: int, node: Dict[str, Any], metrics: Dict[str, Any]) -> Dict[str, Any]:
        return {"experiment": self.config.name, "cell": cell.key, "factors": dict(cell.factors), "seed": seed,
                "step": 0, "method": cell.method, "method_name": self._spec(cell).name, "target": cell.target,
                "status": "ok", "node": node, "metrics": metrics, "timing": {}}

    def _load(self, key: str):
        p = self.config.task_params.get(key)
        if not p:
            return None
        path = p if os.path.isabs(p) else os.path.join(self.config.root or os.getcwd(), p)
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def stored_records(self) -> List[Dict[str, Any]]:
        st, l2 = self._load("legacy_structure"), self._load("legacy_l2")
        keys, n, seeds = {m.key for m in self.config.methods}, self._n(), list(self.config.seeds.init)
        out: List[Dict[str, Any]] = []
        for nm, s in ((st or {}).get("data") or {}).items():
            if nm.startswith("_"):
                continue
            tk = target_key(nm)
            node = {"name": nm, "d": s["d"], "formula": s["formula"], "structure": s["structure"],
                    "amplitude": s["amplitude"], "matched": s["matched"]}
            for lab, v in s["ceiling"].items():
                if lab in keys:
                    m = {"rmse_test": v, "linf": s["ceiling_linf"][lab], "cond": s["cond"][lab]}
                    out.append(self._rec(Cell(lab, tk, (("n", n), ("part", "ceiling"))), 0,
                                         {**node, "kind": s["kind"]}, m))
            for k, tr in s.items():
                if not (k.startswith("train_L=") and not k.endswith("_median")):
                    continue
                L = int(k.split("=")[1])
                for lab, vals in tr.items():
                    if lab in keys:
                        cell = Cell(lab, tk, (("n", n), ("part", "train"), ("L", L)))
                        for sd, v in zip(seeds, vals):
                            out.append(self._rec(cell, int(sd), dict(node), {"rmse_test": v}))
        nodes = {target_key(nm): r["node"] for r in out for nm in [r["node"]["name"]]}
        for nm, s in ((l2 or {}).get("data") or {}).items():
            tk = target_key(nm)
            node = {k: v for k, v in nodes.get(tk, {}).items() if k != "kind"}
            for lab, v in s.items():
                if lab in keys:
                    cell = Cell(lab, tk, (("n", n), ("part", "seeds10"), ("L", 2)))
                    out.append(self._rec(cell, 0, node, {"values": list(v["values"])}))
        return out
