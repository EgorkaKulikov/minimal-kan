"""EC1 -- coefficients per edge to reach a tolerance, direct LSQ (former experiments/kan2 EC1: run_ec1.py,
ec1_common.py, ec1_util.py, ec1_rules.py, ec1_dense.py, summarize_ec1.py): task ``kan2-ec1``.

One cell per (target, parametrization): method ``ec1:<par>`` (B, spec, spec+-0.05, spec_hat, spec_hat_n, CB3,
CHEB, RBF, FOURIER), target ``ec1:<target>`` (f2:EPS, ET:a,b, EP:p,q, TE:lam, es3a..d). Sequential task with
the single step 0: metrics = {"records": level records (16 scan + 2 aux levels; spec_hat_n: x 5 data seeds),
"dense_n": dense-n records of A-29 (d)}. Deterministic (seed 0; the data seeds of spec_hat_n are internal).
Stored former raw (task_params.legacy, EC1-all.json) is read in place until phase 5.

Registration: imported by the suite package ``kan2_compare_e`` (``from . import ec1``).
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, List

from ....analysis import register_analysis
from ....common.archived_records import legacy_raw
from ....registry import REGISTRY, register
from ....tasks.base import Cell, Task
from . import _cell as G
from . import _classify as D
from . import _pair as PR
from . import analysis as _analysis

TARGETS = ["f2:0.01", "f2:0.001", "ET:0.5,3", "ET:1,5", "EP:2,7", "TE:20", "es3b", "es3a:0.01", "es3c", "es3d"]
HATN = ("ET:1,5", "EP:2,7", "TE:20")              # A-29 (a): targets of the spec_hat_n branch
FAMS_HAT = ("ET", "EP", "TE")                      # families with an A-21 grid (A-28 (b))

for _p, _k, _ in G.PARS:
    register("method", f"ec1:{_p}", doc=f"[kan2_compare_e/ec1] EC1 parametrization {_p} (kind {_k})")(f"ec1:{_p}")
for _t in TARGETS:
    REGISTRY.add("target", f"ec1:{_t}", f"ec1:{_t}", doc=f"[kan2_compare_e/ec1] EC1 target {_t}")
REGISTRY.add("metric", "ec1-ntol", lambda model, data: float("nan"),
             doc="[kan2_compare_e/ec1] N_tol(tau) of E, E_d1, E_d2 (analysis kind ec1-param-count)")


def pairs_plan():
    """(target, par) in the order of the former run (targets x PARS, skips of A-28 (b), A-29 (a))."""
    out = []
    for ts in TARGETS:
        fam = G.target(ts)["fam"]
        for par, kind, _ in G.PARS:
            if (kind.startswith("spec_hat") and fam not in FAMS_HAT) or (kind == "spec_hat_n" and ts not in HATN):
                continue
            out.append((ts, par))
    return out


def ec1_cell(ts, par):
    return Cell(f"ec1:{par}", f"ec1:{ts}")


def _rec(cfg, c, metrics):
    return {"experiment": cfg.name, "cell": c.key, "factors": {}, "seed": 0, "step": 0, "method": c.method,
            "method_name": c.method, "target": c.target, "status": "ok", "node": {"status": "ok"},
            "metrics": metrics, "timing": {}}


def dense_keys(stored_pair):
    return sorted(stored_pair.get("dense_n", {}))


def compute_pair(ts, par, dkeys=()):
    """Level records of the pair and its dense-n records at the keys 'M:seed' (A-29 (d))."""
    recs = PR.pair_records(ts, par)
    T = G.target(ts)
    tf, tt = G.grids_for(T)
    kind, dl = G.KIND[par], G.DLT.get(par, 0.)
    dn = {}
    for k in dkeys:
        M, z = k.split(":")
        dn[k] = D.dense_record(T, tf, tt, kind, dl, recs, int(M), None if z == "None" else int(z))
    return recs, dn


@register("task", "kan2-ec1", doc="EC1: N_tol(tau) by direct LSQ, special generators vs competitors")
class EC1Task(Task):
    name = "kan2-ec1"
    needs_budget = False
    resample_ignore = (r"^t$", r"^former_run$")

    def cells(self) -> List[Cell]:
        return [ec1_cell(ts, par) for ts, par in pairs_plan()]

    def jobs(self):
        for c in self.cells():
            yield c, 0

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def input_paths(self, cell: Cell) -> tuple[str, ...]:
        legacy = self.config.task_params.get("legacy")
        patterns = [legacy] if isinstance(legacy, str) else (legacy or [])
        return tuple(os.path.join(self.config.root or os.getcwd(), p) for p in patterns)

    def _stored_pairs(self):
        tp = self.config.task_params
        if not tp.get("legacy"):
            return {}
        d = legacy_raw(tp["legacy"], root=self.config.root)[0]
        return {(p["target"], p["par"]): p for p in d["pairs"]}

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ts, par = cell.target.split(":", 1)[1], cell.method.split(":", 1)[1]
        sp = self._stored_pairs().get((ts, par), {})
        recs, dn = compute_pair(ts, par, dense_keys(sp))
        return {"node": {"status": "ok"}, "metrics": {"records": recs, "dense_n": dn},
                "timing": {"seconds": time.perf_counter() - t0}}

    def stored_records(self) -> List[Dict[str, Any]]:
        tp = self.config.task_params
        if not tp.get("legacy"):
            return []
        d = legacy_raw(tp["legacy"], root=self.config.root)[0]
        meta = {"partial": d["stamp"]["partial"], "censor": d["censor"], "levels": d["params"]["levels"]}
        out = []
        for i, p in enumerate(d["pairs"]):
            m = {"records": p["records"], "dense_n": p.get("dense_n", {})}
            if i == 0:
                m["former_run"] = meta          # stored censor / partial flag, for the integrity lines
            out.append(_rec(self.config, ec1_cell(p["target"], p["par"]), m))
        return out


register_analysis("ec1-param-count", _analysis.analyse, _analysis.render)
