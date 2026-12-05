"""Task ``shape-estimation`` (former E8: ``run_e8_shape.py`` and the parts A-E of ``run_e810_fixups.py``):
estimation of the shape parameter gamma / kappa from data.

Cells (each a sequential job with the single step 0, seed 0; factor ``part`` first):
  grad   T (gamma = 4) / H (kappa = 3), n = 20: gradient path dF/dtheta vs central difference      (grad_path)
  q1     Q1 cases x n x seed: two-stage estimate, choice by validation                             (q1_two_stage)
  q2     Q2 cases x n x start x seed: joint Adam training of coefficients and shape                (q2_joint)
  prac   Q2 cases x n: estimate (median of the Q1 seeds) vs B and vs the true parameter            (practicality)
  cost   one least-squares solve (time only)                                                       (cost.t_lsq_ms)
  fail   targets without a true shape: estimate at the range edge?                                 (failure_modes)
  cgrid  kink |u - 0.2|, n = 20: ceilings of B, T(4), cubic, Fourier, Chebyshev vs n_eval          (C_eval_grid)
  decay  d(lambda h)/d(theta) of the bounded reparametrisation                                     (E_grad_decay)
  e10h1  H1 of E10 with several seeds: stored rows only (the former generating script
         run_e10_anomaly.py is missing; criterion 1 only), not run                                 (B_H1_multiseed)
Part D (boundary-layer scan) is empty in the stored run (GRANT_Y1_ONLY); task_params.layer_ks = [].
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

from ...registry import get, register
from ...tasks.base import Cell, Task
from . import _e8_fit as F
from ._e8_joint import grad_decay, grad_path, joint
from ._e8_targets import FAIL_CASES, Q1_CASES, Q2_CASES

register("method", "e8-shape", doc="[shape-estimation] minimal-spline edge of family params.family (B | T | H) "
         "with the shape parameter estimated from data")("e8-shape")
for _m, _d in (("q1", "two-stage estimate (Q1)"), ("q2", "joint training (Q2)"), ("prac", "practicality"),
               ("fail", "failure modes"), ("aux", "gradient path, eval grid, reparametrisation decay, cost")):
    register("metric", f"e8-{_m}", doc=f"[shape-estimation] fields of the {_d} rows (computed by the task)")(_m)

SEED0 = 20240201                      # former split seed; Q1 uses SEED0 + seed, the failure modes SEED0


def _tname(kind, sh) -> str:
    return "e8:" + (kind if sh is None else f"{kind}({sh:g})")


@register("task", "shape-estimation", doc="estimation of the shape parameter from data: two-stage scan, joint "
          "training, practicality, failure modes (former E8 and E810 fixups)")
class ShapeEstimationTask(Task):
    name = "shape-estimation"
    needs_budget = True
    resample_ignore = (r"^reasons$", r"^t_lsq_ms$")

    def _tp(self) -> Dict[str, Any]:
        return self.config.task_params

    def _m(self, fam: str) -> str:
        return next(m.key for m in self.config.methods if m.params.get("family") == fam)

    def _cell(self, fam: str, target: str, part: str, **fac) -> Cell:
        return Cell(self._m(fam), target, (("part", part),) + tuple(fac.items()))

    def cells(self) -> List[Cell]:
        tp, out = self._tp(), []
        for fam in ("T", "H"):
            out.append(self._cell(fam, "e8:none", "grad", n=int(tp["grad_n"])))
        seeds = [int(s) for s in tp["seeds"]]
        for kind, sh, fam in Q1_CASES:
            for n in tp["ns"]:
                for s in seeds:
                    out.append(self._cell(fam, _tname(kind, sh), "q1", n=int(n), seed=s))
        for kind, sh, fam in Q2_CASES:
            for n in tp["ns"]:
                for st in tp["starts"]:
                    for s in seeds:
                        out.append(self._cell(fam, _tname(kind, sh), "q2", n=int(n), start=float(st), seed=s))
        for kind, sh, fam in Q2_CASES:
            for n in tp["ns"]:
                out.append(self._cell(fam, _tname(kind, sh), "prac", n=int(n)))
        out.append(self._cell("B", "e8:sin(4)", "cost", n=10))
        for kind, sh, fam in FAIL_CASES:
            for n in tp["ns"]:
                out.append(self._cell(fam, _tname(kind, sh), "fail", n=int(n)))
        for ne in tp["eval_grid"]:
            out.append(self._cell("B", "e8:kink", "cgrid", n=20, n_eval=int(ne)))
        for th in tp["decay_thetas"]:
            out.append(self._cell("T", "e8:none", "decay", theta=float(th)))
        for d in (2, 4):
            for ep in tp["e10_epochs"]:
                out.append(self._cell("T", f"e8:add{d}d_harm", "e10h1", d=d, epochs=int(ep)))
        return out

    def jobs(self):
        for c in self.cells():
            if dict(c.factors)["part"] != "e10h1":
                yield c, 0

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    # -- one cell ----------------------------------------------------------------------------------
    def _fam(self, cell: Cell) -> str:
        return next(m for m in self.config.methods if m.key == cell.method).params["family"]

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        fac, fam = dict(cell.factors), self._fam(cell)
        part, tgt = fac["part"], get("target", cell.target)
        node: Dict[str, Any] = {}
        if part == "grad":
            m = grad_path(fam, fac["n"], 4.0 if fam == "T" else 3.0)        # former gamma = 4 / kappa = 3
        elif part == "q1":
            r = F.two_stage(tgt, fam, fac["n"], SEED0 + fac["seed"])
            node["reasons"] = r["rejected"]
            m = {"est": r["physical"], "rel_dev": abs(r["physical"] - tgt.true_shape) / tgt.true_shape,
                 "e_val": r["e_val"], "e_test": r["e_test"], "n_evals": r["n_evals"], "n_rejected": r["n_rejected"]}
        elif part == "q2":
            b = self.config.budget
            r = joint(tgt, fam, fac["n"], fac["start"], fac["seed"], epochs=int(b.steps), lr=float(b.lr),
                      data_seed=int(self.config.seeds.data[0]))
            m = dict(r, rel_dev=abs(r["physical"] - tgt.true_shape) / tgt.true_shape)
        elif part == "prac":
            m = self._prac(tgt, fam, fac["n"])
        elif part == "cost":
            m = self._cost(tgt, fac["n"])
        elif part == "fail":
            m = self._fail(tgt, fam, fac["n"])
        elif part == "cgrid":
            m = {}
            for lab, f, v in (("B", "B", None), ("T(g=4)", "T", 4.0)):
                m[lab] = F.ceiling(F.gated8(f, v, fac["n"])[0], tgt, fac["n_eval"])
            for lab in ("cubic", "fourier", "chebyshev"):
                m[lab] = F.ceiling(F.rival_basis(lab, fac["n"]), tgt, fac["n_eval"])
        elif part == "decay":
            m = grad_decay(fac["theta"])
        else:
            raise NotImplementedError("e10h1: stored rows only (run_e10_anomaly.py is missing)")
        return {"node": node, "metrics": m, "timing": {"seconds": time.perf_counter() - t0}}

    def _plain(self, fam: str, value, n: int):
        return F.MB.MinimalSplineBasis.uniform(int(n), F.A, F.B, F.generating8(fam, value), check=False)

    def _prac(self, tgt, fam: str, n: int) -> Dict[str, Any]:
        ests = sorted(F.two_stage(tgt, fam, n, SEED0 + int(s))["physical"] for s in self._tp()["seeds"])
        g_hat = ests[len(ests) // 2]
        e_b = F.ceiling(self._plain("B", None, n), tgt)
        e_est = F.ceiling(self._plain(fam, g_hat, n), tgt)
        e_true = F.ceiling(self._plain(fam, tgt.true_shape, n), tgt)
        return {"gamma_hat": g_hat, "e_baseline": e_b, "e_est": e_est, "e_true": e_true,
                "gain_vs_baseline": F.safe_ratio(e_b, e_est), "loss_vs_oracle": F.safe_ratio(e_est, e_true)}

    def _cost(self, tgt, n: int) -> Dict[str, Any]:
        b = self._plain("B", None, n)
        t0 = time.perf_counter()
        for _ in range(5):
            F.ceiling(b, tgt)
        return {"t_lsq_ms": 1e3 * (time.perf_counter() - t0) / 5}

    def _fail(self, tgt, fam: str, n: int) -> Dict[str, Any]:
        try:
            r = F.two_stage(tgt, fam, n, SEED0)
        except Exception as exc:                       # a failed estimate is a result too
            return {"est": None, "error": str(exc)[:80]}
        e_b = F.ceiling(self._plain("B", None, n), tgt)
        gh = r["value"]
        edge = "\u043d\u0438\u0437" if gh < 1.05 * F.RNG.lo else ("\u0432\u0435\u0440\u0445" if gh > 0.95 * F.RNG.hi else "\u0432\u043d\u0443\u0442\u0440\u0438")
        return {"est": r["physical"], "gh": gh, "e_test": r["e_test"], "e_baseline": e_b,
                "gain": F.safe_ratio(e_b, r["e_test"]), "edge": edge}

    # -- stored records of the former format -------------------------------------------------------
    def _load(self, key: str):
        p = (self._tp().get("legacy_raw") or {}).get(key)
        if not p:
            return None
        path = p if os.path.isabs(p) else os.path.join(self.config.root or os.getcwd(), p)
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def _rec(self, cell: Cell, metrics: Dict[str, Any]) -> Dict[str, Any]:
        return {"experiment": self.config.name, "cell": cell.key, "factors": dict(cell.factors), "seed": 0,
                "step": 0, "method": cell.method, "target": cell.target, "status": "ok", "node": {},
                "metrics": metrics, "timing": {}}

    def stored_records(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        d = self._load("shape")
        if d:
            gn = int(self._tp()["grad_n"])
            for fam, r in d["grad_path"].items():
                out.append(self._rec(self._cell(fam, "e8:none", "grad", n=gn), dict(r)))
            drop = ("target", "family", "n", "seed", "true")
            for r in d["q1_two_stage"]:
                c = self._cell(r["family"], "e8:" + r["target"], "q1", n=r["n"], seed=r["seed"])
                out.append(self._rec(c, {k: v for k, v in r.items() if k not in drop}))
            for r in d["q2_joint"]:
                c = self._cell(r["family"], "e8:" + r["target"], "q2", n=r["n"], start=float(r["start_gh"]),
                               seed=r["seed"])
                out.append(self._rec(c, {k: v for k, v in r.items() if k not in drop}))
            fam_t = {f"{k}({s:g})": f for k, s, f in Q2_CASES}
            for r in d["practicality"]:
                c = self._cell(fam_t[r["target"]], "e8:" + r["target"], "prac", n=r["n"])
                out.append(self._rec(c, {k: v for k, v in r.items() if k not in ("target", "n")}))
            out.append(self._rec(self._cell("B", "e8:sin(4)", "cost", n=10), {"t_lsq_ms": d["cost"]["t_lsq_ms"]}))
            for r in d["failure_modes"]:
                c = self._cell(r["family"], "e8:" + r["target"], "fail", n=r["n"])
                out.append(self._rec(c, {k: v for k, v in r.items() if k not in ("target", "family", "n")}))
        f = self._load("fixups")
        if f:
            for r in f["C_eval_grid"]:
                c = self._cell("B", "e8:kink", "cgrid", n=20, n_eval=int(r["n_eval"]))
                out.append(self._rec(c, {k: v for k, v in r.items() if k != "n_eval"}))
            for r in f["E_grad_decay"]:
                out.append(self._rec(self._cell("T", "e8:none", "decay", theta=float(r["theta"])), dict(r)))
            for r in f["B_H1_multiseed"]:
                c = self._cell("T", f"e8:add{r['d']}d_harm", "e10h1", d=int(r["d"]), epochs=int(r["epochs"]))
                out.append(self._rec(c, {k: v for k, v in r.items() if k not in ("d", "epochs")}))
            if f.get("D_layer_scan"):
                raise ValueError("shape-estimation: stored D_layer_scan is not empty; port part D first")
        return out

