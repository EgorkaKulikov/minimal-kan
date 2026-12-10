"""EX1 + EX2 (= EC5) + EC4 classification (former experiments/kan2: run_ex1.py, ex1_cells.py, ex1_rbfw.py, run_ex2.py,
ex2_common.py, ex2_interp.py, ex2_io.py, summarize_ex.py, ex_sum_lib.py, ex_sum_ex1.py): task ``kan2-ex``.

Cells: ``ex1:RBFw|ex1:<target>`` (seed 0; metrics records = RBF-w scan, records_n = RBF-w_n scan over data seeds 1-5
on the theta-hat_n targets, censor = cells against the frozen EC1 pairs, control = RBF c=1 vs EC1);
``ex2:lsq|ex2:ET15`` (seed 0; run-level fields + LSQ records at 12 coefficients); ``ex2:<variant>|ex2:ET15``
(seeds 1-10; one training record). EX2 timing (EX2t) is NOT run here (suite timing_e); the analysis only reads
the stored EX2-timing.json for the t_tol column. Stored raw is read in place until phase 5.
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List

from ....analysis import register_analysis
from ....common.archived_records import legacy_raw
from ....registry import REGISTRY, register
from ....tasks.base import Cell, Task
from . import analysis as _analysis

EX1_TARGETS = ["f2:0.01", "f2:0.001", "ET:0.5,3", "ET:1,5", "EP:2,7", "TE:20", "es3b", "es3a:0.01", "es3c", "es3d"]
HATN = ("ET:1,5", "EP:2,7", "TE:20")
EX2_VARS = ["B", "CB3", "CHEB", "RBF", "RBFw", "spec+0.05", "spec-0.05", "spec_hat_n", "FOURIER", "mlp", "spec"]
SEEDS = list(range(1, 11))

register("method", "ex1:RBFw", doc="[kan2_compare_e/ex] EX1 Gaussian RBF, width c chosen on validation")("ex1:RBFw")
register("method", "ex2:lsq", doc="[kan2_compare_e/ex] EX2 direct LSQ at 12 coefficients, all variants")("ex2:lsq")
for _v in EX2_VARS:
    register("method", f"ex2:{_v}", doc=f"[kan2_compare_e/ex] EX2 (EC5) edge variant {_v}")(f"ex2:{_v}")
for _t in EX1_TARGETS:
    REGISTRY.add("target", f"ex1:{_t}", f"ex1:{_t}", doc=f"[kan2_compare_e/ex] EX1 target {_t}")
REGISTRY.add("target", "ex2:ET15", "ex2:ET15", doc="[kan2_compare_e/ex] EX2 damped harmonic ET(1,5) on [0, 4]")
REGISTRY.add("metric", "ex-E", lambda model, data: float("nan"),
             doc="[kan2_compare_e/ex] N_tol of RBF-w (EX1), E / N_tol / t_tol / e_theta (EX2); analysis kan2-ex")
register_analysis("kan2-ex", _analysis.analyse, _analysis.render)

_S: Dict[str, Any] = {}


def _rec(cfg, c, seed, metrics, node=None):
    return {"experiment": cfg.name, "cell": c.key, "factors": {}, "seed": seed, "step": 0, "method": c.method,
            "method_name": c.method, "target": c.target, "status": "ok", "node": node or {"status": "ok"},
            "metrics": metrics, "timing": {}}


@register("task", "kan2-ex", doc="EX1 (RBF with fitted width vs EC1) + EX2 = EC5 (damped harmonic, four quantities)")
class ExTask(Task):
    name = "kan2-ex"
    needs_budget = False
    resample_ignore = (r"^t$", r"^t_train$", r"^t_wall$")

    def cells(self) -> List[Cell]:
        return ([Cell("ex1:RBFw", f"ex1:{t}") for t in EX1_TARGETS] + [Cell("ex2:lsq", "ex2:ET15")] +
                [Cell(f"ex2:{v}", "ex2:ET15") for v in EX2_VARS])

    def jobs(self):
        from ....common.layout import filter_seeds
        plan = [(c, s) for c in self.cells() for s in (SEEDS if c.method not in ("ex1:RBFw", "ex2:lsq") else [0])]
        yield from filter_seeds(self.config, plan)

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def _p(self, key):
        return self._abs(self.config.task_params[key])

    def _abs(self, p):
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(self.config.root, p))

    def input_paths(self, cell: Cell) -> tuple[str, ...]:
        if cell.method == "ex1:RBFw" and "ec1_legacy" in self.config.task_params:
            return (self._p("ec1_legacy"),)
        return ()

    def ec1_pairs(self):
        d = legacy_raw(self._p("ec1_legacy"))[0]
        return {(p["target"], p["par"]): p for p in d["pairs"]}

    def run_step(self, cell: Cell, seed: int, step: Any, scale: float = 1.0) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if cell.method == "ex1:RBFw":
            m = self._ex1(cell.target.split(":", 1)[1])
        else:
            from . import _ex2 as X2
            if "S2" not in _S:
                _S["S2"] = X2.setup()
            S, v = _S["S2"], cell.method.split(":", 1)[1]
            m = (dict(doc=X2.doc_fields(S), lsq=X2.lsq_records(S)) if v == "lsq" else X2.train_record(S, v, seed, scale))
        node = {"status": "ok"} if m.get("status", "ok") == "ok" else {"status": m["status"], "error": m.get("error")}
        return {"node": node, "metrics": m, "timing": {"seconds": time.perf_counter() - t0}}

    def _ex1(self, ts):
        from . import _ex1 as X1
        P1, S = self.ec1_pairs(), X1.setup(ts)
        recs = X1.scan(ts, S=S)
        Sx, Sxn, rn = X1.summarize(recs, S[0]), None, None
        ctl = X1.control(ts, P1[(ts, "RBF")], S=S)
        if (ts, "spec_hat_n") in P1:
            rn = [dict(r, seed=q) for q in X1.PR.SEEDS for r in X1.scan(ts, q, S=S)]
            Sxn = X1.summarize_n(rn, S[0])
        return dict(records=recs, records_n=rn, control=ctl, censor=X1.cells(ts, Sx, P1, Sxn, S=S))

    def stored_records(self) -> List[Dict[str, Any]]:
        tp, cfg, out = self.config.task_params, self.config, []
        if tp.get("legacy_ex1"):
            d = legacy_raw(self._p("legacy_ex1"))[0]
            by = {(p["target"], p["par"]): p for p in d["pairs"]}
            ctl = {c["target"]: c for c in d["control_rbf_c1"]}
            for ts in EX1_TARGETS:
                if (ts, "RBFw") not in by:
                    continue
                pn = by.get((ts, "RBFw_n"))
                m = dict(records=by[(ts, "RBFw")]["records"], records_n=pn["records"] if pn else None,
                         control=ctl[ts], censor=[e for e in d["censor"] if e["target"] == ts])
                out.append(_rec(cfg, Cell("ex1:RBFw", f"ex1:{ts}"), 0, m))
        if tp.get("legacy_lsq"):
            d = legacy_raw(self._p("legacy_lsq"))[0]
            doc = {k: d[k] for k in ("e_fit_exact", "tau_t", "tau_src", "tau_pre", "c12", "theta_n")}
            out.append(_rec(cfg, Cell("ex2:lsq", "ex2:ET15"), 0, dict(doc=doc, lsq=d["lsq"])))
        for f in [self._abs(p) for p in tp.get("legacy_ex2", [])]:
            for r in legacy_raw(f)[0]["records"]:
                node = {"status": r["status"]} if r["status"] == "ok" else {"status": r["status"], "error": r.get("error")}
                out.append(_rec(cfg, Cell(f"ex2:{r['variant']}", "ex2:ET15"), int(r["seed"]), r, node))
        return out
