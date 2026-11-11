"""Task ``shape-tolerance`` (former E4: ``run_e4_shape.py``, ``run_e4_tolerance.py``, ``run_e4_tolerance_lower.py``,
``run_e4_two_regimes.py``, ``run_e4b_init.py``): sensitivity of one minimal-spline edge to its shape parameter.

E0 = least-squares error of one edge (no training); E1 = TEST RMSE after 2000 epochs of full-batch Adam
(lr 1e-2, coefficients N(0, 0.1^2), final state), median over the init seeds of ``task_params.train.seeds``;
data x ~ U[0, 1] from ``seeds.data`` (1000 train, then 2000 test), inputs 2x - 1.

Cells (each a sequential job with the single step 0, seed 0; factors ``part, n, x, value``; x = the design
coordinate -- multiplier of the matched parameter or gamma h; value = the shape parameter, None for B):
  scan   T on harm1d, H on exp1d, n in scan_ns, x in detune             E0, E1, gate     (e4-shape scan)
  bound  T on harm1d, n = boundary_n, x = gamma h in boundary_gh        E0, E1, gate     (e4-shape boundary)
  l8     T on harm1d, x = gamma h in l8_gh, n in l8_ns                  E0, E1           (e4-shape l8)
  tol    T / H and the baseline B, n in tol_ns, x in tol_mults          E0, E1           (e4-tolerance)
  lower  T on harm1d and B, n = lower_n, x in lower_mults               E0               (e4-tolerance-lower)
  reg    B and matched T / H (E0, E1), detuned x = regime_detune (E0), n in regime_ns    (e4-two-regimes)
  init   B / T / H, n = init.n, (block, scheme, g0) of E4b              err, resid, spread (e4b-init)
Methods ``e4-edge``: params family (B | T | H) and ``matched`` (gamma* = 4 of T, kappa* = 3 of H).
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Optional

from ...registry import get, register
from ...tasks.base import Cell, Task
from ._e4_fit import EPS_FLOOR, dataset, e0, gated, make_model, median3, train_final
from ._e4_init import build_model

register("metric", "e0", doc="[shape-tolerance] least-squares RMSE of one edge, no training (computed by the "
         "task)")("e0")
register("metric", "e1", doc="[shape-tolerance] test RMSE after the training budget, median over the init seeds "
         "(computed by the task)")("e1")
register("method", "e4-edge", doc="[shape-tolerance] one minimal-spline edge, family B | T | H; "
         "params.matched = matched shape parameter")("e4-edge")

FAM_TARGET = {"T": "e347:harm1d", "H": "e347:exp1d"}


@register("task", "shape-tolerance", doc="E0 / E1 of one edge versus the shape parameter, tolerance, "
          "two-regime law in n, initialisation ablation (former E4 / E4b)")
class ShapeToleranceTask(Task):
    name = "shape-tolerance"
    needs_budget = True
    resample_ignore = (r"^reasons$", r"^e1_seeds$", r"^errs$", r"^resids$")

    # -- design ------------------------------------------------------------------------------------
    def _tp(self) -> Dict[str, Any]:
        return self.config.task_params

    def _m(self, fam: str):
        return next(m for m in self.config.methods if m.params.get("family") == fam)

    def _cell(self, fam: str, target: str, part: str, n: int, x, value, **extra) -> Cell:
        fac = (("part", part), ("n", int(n)), ("x", x), ("value", value)) + tuple(extra.items())
        return Cell(self._m(fam).key, target, fac)

    def cells(self) -> List[Cell]:
        tp, out = self._tp(), []
        for fam in ("T", "H"):
            mt = float(self._m(fam).params["matched"])
            for n in tp["scan_ns"]:
                for x in tp["detune"]:
                    out.append(self._cell(fam, FAM_TARGET[fam], "scan", n, float(x), mt * float(x)))
        nb = int(tp["boundary_n"])
        for gh in tp["boundary_gh"]:
            out.append(self._cell("T", "e347:harm1d", "bound", nb, float(gh), float(gh) / (2.0 / nb)))
        for gh in tp["l8_gh"]:
            for n in tp["l8_ns"]:
                out.append(self._cell("T", "e347:harm1d", "l8", n, float(gh), float(gh) / (2.0 / int(n))))
        for fam in ("T", "H"):
            mt = float(self._m(fam).params["matched"])
            for n in tp["tol_ns"]:
                out.append(self._cell("B", FAM_TARGET[fam], "tol", n, None, None))
                for x in tp["tol_mults"]:
                    out.append(self._cell(fam, FAM_TARGET[fam], "tol", n, float(x), mt * float(x)))
        nl, mt = int(tp["lower_n"]), float(self._m("T").params["matched"])
        out.append(self._cell("B", "e347:harm1d", "lower", nl, None, None))
        for x in tp["lower_mults"]:
            out.append(self._cell("T", "e347:harm1d", "lower", nl, float(x), mt * float(x)))
        dx = float(tp["regime_detune"])
        for fam in ("T", "H"):
            mt = float(self._m(fam).params["matched"])
            for n in tp["regime_ns"]:
                out.append(self._cell("B", FAM_TARGET[fam], "reg", n, None, None))
                out.append(self._cell(fam, FAM_TARGET[fam], "reg", n, 1.0, mt))
                out.append(self._cell(fam, FAM_TARGET[fam], "reg", n, dx, mt * dx))
        ini = tp["init"]
        blocks = [(1, s, "trig") for s in ini["schemes"]] + [(3, "function", g) for g in ini["g0"]]
        for blk, sch, g0 in blocks:
            for t in ini["targets"]:
                for fam in ("B", "T", "H"):
                    v = None if fam == "B" else float(self._m(fam).params["matched"])
                    out.append(self._cell(fam, f"e347:{t}", "init", ini["n"], None, v, block=blk, scheme=sch,
                                          g0=g0))
        return out

    def jobs(self):
        for c in self.cells():
            yield c, 0

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    # -- one cell ----------------------------------------------------------------------------------
    def _e1(self, fam: str, value, n: int, target) -> float:
        tp, b = self._tp()["train"], self.config.budget
        data = dataset(target, int(self.config.seeds.data[0]), int(tp["n_train"]), int(tp["n_test"]))
        errs = [train_final(make_model(fam, value, n), data, int(s), int(b.steps), float(b.lr))
                for s in tp["seeds"]]
        return median3(errs), errs

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        fac = dict(cell.factors)
        part, n, value = fac["part"], int(fac["n"]), fac["value"]
        fam = self._spec(cell).params["family"]
        tgt = get("target", cell.target)
        basis, reasons = gated(fam, value, n)
        ok = basis is not None
        nan = float("nan")
        if part == "init":
            metrics = self._init_cell(fam, value, n, tgt, fac) if ok else {"err": nan, "gate": False,
                                                                           "resid": nan}
        else:
            m0 = e0(basis, tgt.edge) if ok else nan
            metrics: Dict[str, Any] = {"e0": m0}
            want_e1 = part in ("scan", "bound", "l8", "tol") or (part == "reg" and fac["x"] in (None, 1.0))
            if want_e1:
                if ok:
                    metrics["e1"], metrics["e1_seeds"] = self._e1(fam, value, n, tgt)
                else:
                    metrics["e1"] = nan
            if part in ("scan", "bound"):
                metrics["gate"] = ok
        return {"node": {"reasons": reasons}, "metrics": metrics,
                "timing": {"seconds": time.perf_counter() - t0}}

    def _init_cell(self, fam, value, n, tgt, fac) -> Dict[str, Any]:
        tp, b = self._tp()["train"], self.config.budget
        data = dataset(tgt, int(self.config.seeds.data[0]), int(tp["n_train"]), int(tp["n_test"]))
        errs, resids = [], []
        for s in tp["seeds"]:
            m = build_model(fam, value, n, fac["scheme"], fac["g0"], int(s))
            r = m.layers[0].init_projection_resid
            errs.append(train_final(m, data, None, int(b.steps), float(b.lr)))
            resids.append(r if r is not None else float("nan"))
        return {"err": median3(errs), "gate": True, "resid": median3(resids),
                "spread": max(errs) / max(min(errs), EPS_FLOOR), "errs": errs}

    def _spec(self, cell: Cell):
        return next(m for m in self.config.methods if m.key == cell.method)

    # -- stored records of the former format -------------------------------------------------------
    def _rec(self, cell: Cell, metrics: Dict[str, Any], reasons: Optional[List[str]] = None) -> Dict[str, Any]:
        return {"experiment": self.config.name, "cell": cell.key, "factors": dict(cell.factors), "seed": 0,
                "step": 0, "method": cell.method, "method_name": self._spec(cell).name, "target": cell.target,
                "status": "ok", "node": {"reasons": list(reasons or [])}, "metrics": metrics, "timing": {}}

    def _load(self, key: str):
        p = (self._tp().get("legacy_raw") or {}).get(key)
        if not p:
            return None
        path = p if os.path.isabs(p) else os.path.join(self.config.root or os.getcwd(), p)
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def stored_records(self) -> List[Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}

        def put(c: Cell, m: Dict[str, Any], reasons: str = "") -> None:
            old = out.get(c.key)
            if old is None:
                out[c.key] = self._rec(c, dict(m), [s for s in reasons.split("; ") if s])
            else:
                old["metrics"].update(m)

        mt = {f: float(self._m(f).params["matched"]) for f in ("T", "H")}
        sh = self._load("shape")
        if sh:
            for r in sh["scan"]:
                c = self._cell(r["family"], FAM_TARGET[r["family"]], "scan", r["n"], r["mult"],
                               mt[r["family"]] * r["mult"])
                put(c, {"e0": r["e0"], "e1": r["e1"], "gate": r["gate_ok"]}, r["reasons"])
            nb = int(self._tp()["boundary_n"])
            for r in sh["boundary"]:
                c = self._cell("T", "e347:harm1d", "bound", nb, r["gh"], r["gh"] / (2.0 / nb))
                put(c, {"e0": r["e0"], "e1": r["e1"], "gate": r["gate_ok"]}, r["reasons"])
            for r in sh["l8"]:
                c = self._cell("T", "e347:harm1d", "l8", r["n"], r["gh"], r["gh"] / (2.0 / int(r["n"])))
                put(c, {"e0": r["e0"], "e1": r["e1"]})
        tol = self._load("tolerance")
        if tol:
            for r in tol["rows"]:
                tg = FAM_TARGET[r["family"]]
                put(self._cell("B", tg, "tol", r["n"], None, None), {"e0": r["base_e0"], "e1": r["base_e1"]})
                put(self._cell(r["family"], tg, "tol", r["n"], r["mult"], mt[r["family"]] * r["mult"]),
                    {"e0": r["e0"], "e1": r["e1"]})
        lo = self._load("tolerance_lower")
        if lo:
            for r in lo:
                put(self._cell("B", "e347:harm1d", "lower", r["n"], None, None), {"e0": r["base"]})
                put(self._cell("T", "e347:harm1d", "lower", r["n"], r["mult"], mt["T"] * r["mult"]), {"e0": r["e0"]})
        reg = self._load("two_regimes")
        if reg:
            dx = float(self._tp()["regime_detune"])
            for g in reg["regimes"]:
                fam, tg = g["family"], FAM_TARGET[g["family"]]
                for r in g["rows"]:
                    if g["regime"] == "N1":
                        put(self._cell("B", tg, "reg", r["n"], None, None), {"e0": r["e0_base"], "e1": r["e1_base"]})
                        put(self._cell(fam, tg, "reg", r["n"], 1.0, mt[fam]), {"e0": r["e0_match"], "e1": r["e1_match"]})
                    else:
                        put(self._cell("B", tg, "reg", r["n"], None, None), {"e0": r["e0_base"]})
                        put(self._cell(fam, tg, "reg", r["n"], dx, mt[fam] * dx), {"e0": r["e0_match"]})
        ini = self._load("init")
        if ini:
            n0 = int(self._tp()["init"]["n"])
            for i, r in enumerate(ini):
                blk = 1 if i < 2 * 4 * 3 else 3
                v = None if r["family"] == "B" else mt[r["family"]]
                c = self._cell(r["family"], f"e347:{r['target']}", "init", n0, None, v, block=blk,
                               scheme=r["scheme"], g0=r["g0"])
                m = {"err": r["err"], "gate": r["gate_ok"], "resid": r["resid"]}
                if "spread" in r:
                    m["spread"] = r["spread"]
                put(c, m)
        return list(out.values())
