"""Shape parameter from data (former experiments/kan2 ES2 + ES4 + A-37 xcheck): task ``shape-recovery``.

ES2: recovery of the analytic form f = zeta . phi(t; theta) and of theta from noisy samples (7 targets,
K in {50,200,1000}, sigma in {0,1,2,5}%, n in {4,8,16}, data seeds 1..5; 1260 runs), theta by the A-21
search of the validation error, zeta by spline coefficients (S2-b) or direct LSQ; own STLSQ baseline
(grid + oracle dictionaries, A-22 threshold) at n=4. ES4: shape-parameter regimes in collocation
(detuned, estimated from data, estimated from the collocation residual; 9 configurations).
xcheck (A-37): identifiability of lambda from the collocation residual only (72 scans).

Cells: method ``shape:recover`` (target es2:<fam>:<th1>/<th2>, factors n, K, sigma; seed = data seed),
``shape:regimes`` (target es4:<prob>, factors eps, grid), ``shape:xcheck`` (target xcheck:A|B|sanity,
factors n, sch, norm, lr). Sequential task with the single step 0 so that the stored records of the former
format (task_params legacy_es2 / legacy_es4 / legacy_xcheck, read in place) take part in
``mkbench analyse`` / ``mkbench resample``.  The cells are the stored design restricted to config.methods /
config.targets (``common.layout.select_cells``); ES2 data seeds = config ``seeds.data``.
"""
from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List

from ...analysis import register_analysis
from ...common.layout import config_seeds, select_cells
from ...common.archived_records import legacy_raw
from ...registry import REGISTRY, register
from ...tasks.base import Cell, Task
from . import _es2, _es4, _xcheck
from . import analysis as _analysis

ES2_OUT = ("exp", "fam", "th_true", "n", "K", "sigma", "seed", "status", "error", "t_sec")
ES4_OUT = ("exp", "prob", "eps", "grid", "t_sec")
XLINE = re.compile(r"^(A|B) n=\s*(\d+) sch=(\S+)\s+norm=(\S+)\s+rows=.*? lam\*=(\S+) ")

for _m, _d in (("recover", "ES2 form recovery (+ STLSQ baseline at n=4)"), ("regimes", "ES4 shape regimes"),
               ("xcheck", "A-37 residual-only identifiability scan")):
    register("method", f"shape:{_m}", doc=f"[shape_e] {_d}")(f"shape:{_m}")
REGISTRY.add("metric", "shape-rec", lambda model, data: float("nan"),
             doc="[shape_e] recovery outcome (record fields s2b.recovered / dir.recovered)")


def es2_target(fam, th):
    return f"es2:{fam}:" + "/".join(repr(float(v)) for v in th)


def parse_es2_target(t):
    _, fam, th = t.split(":")
    return fam, tuple(float(v) for v in th.split("/"))


_TARGETS = [es2_target(f, th) for f, ths in _es2.TH.items() for th in ths] + [
    "es4:f1", "es4:f2", "es4:ET", "xcheck:A", "xcheck:B", "xcheck:sanity"]
for _t in _TARGETS:
    REGISTRY.add("target", _t, _t, doc=f"[shape_e] {_t}")


def _cell_es2(fam, th, n, K, s):
    return Cell("shape:recover", es2_target(fam, th), (("n", int(n)), ("K", int(K)), ("sigma", float(s))))


def _cell_es4(prob, eps, g):
    return Cell("shape:regimes", f"es4:{prob}", (("eps", eps), ("grid", g)))


def _cell_x(part, n, sch, norm, lr):
    return Cell("shape:xcheck", f"xcheck:{part}", (("n", int(n)), ("sch", sch), ("norm", norm), ("lr", float(lr))))


SANITY = _cell_x("sanity", 32, "q2", "unit", 100.0)


def _rec(cfg, c, seed, node, metrics):
    return {"experiment": cfg.name, "cell": c.key, "factors": dict(c.factors), "seed": int(seed), "step": 0,
            "method": c.method, "method_name": c.method, "target": c.target, "status": "ok", "node": node,
            "metrics": metrics, "timing": {}}


@register("task", "shape-recovery", doc="shape parameter from data: ES2 form recovery + STLSQ, ES4 regimes, xcheck")
class ShapeRecoveryTask(Task):
    name = "shape-recovery"
    needs_budget = False
    resample_ignore = (r"^t_sec$",)

    def _parts(self):
        return list(self.config.task_params.get("parts", ["ES2", "ES4", "xcheck"]))

    def cells(self) -> List[Cell]:
        out: List[Cell] = []
        if "ES2" in self._parts():
            out += [_cell_es2(*c) for c in _es2.combos()]
        if "ES4" in self._parts():
            out += [_cell_es4(p, e, g) for p in ("f1", "f2", "ET") for e, g in _es4.configs(p)]
        if "xcheck" in self._parts():
            out += [SANITY] + [_cell_x(*c) for c in _xcheck.combos()]
        return select_cells(self.config, out, f"parts {self._parts()}")

    def jobs(self):
        for c in self.cells():
            for s in (config_seeds(self.config, "data") if c.method == "shape:recover" else [0]):
                yield c, s

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        fac = dict(cell.factors)
        if cell.method == "shape:recover":
            fam, th = parse_es2_target(cell.target)
            r = _es2.cell(fam, th, fac["n"], fac["K"], fac["sigma"], seed, fac["n"] == _es2.NS[0])
            node = {"status": r["status"]} if r["status"] == "ok" else {"status": r["status"], "error": r["error"]}
            m = {k: v for k, v in r.items() if k not in ES2_OUT}
        elif cell.method == "shape:regimes":
            r = _es4.run_config(cell.target.split(":")[1], fac["eps"], fac["grid"])
            node, m = {"status": "ok"}, {k: v for k, v in r.items() if k not in ES4_OUT}
        else:
            part = cell.target.split(":")[1]
            line = _xcheck.sanity() if part == "sanity" else _xcheck.run(
                part, fac["n"], fac["sch"], fac["norm"], fac["lr"])[0]
            node, m = {"status": "ok"}, {"line": line}
        return {"node": node, "metrics": m, "timing": {"seconds": time.perf_counter() - t0}}

    def stored_records(self) -> List[Dict[str, Any]]:
        tp, root, out = self.config.task_params, self.config.root, []
        if tp.get("legacy_es2"):
            for d in legacy_raw(tp["legacy_es2"], root=root):
                for r in d["records"]:
                    c = _cell_es2(r["fam"], r["th_true"], r["n"], r["K"], r["sigma"])
                    node = {"status": r["status"]} if r["status"] == "ok" else {"status": r["status"],
                                                                                "error": r.get("error")}
                    out.append(_rec(self.config, c, r["seed"], node, {k: v for k, v in r.items() if k not in ES2_OUT}))
        if tp.get("legacy_es4"):
            for d in legacy_raw(tp["legacy_es4"], root=root):
                for r in d["records"]:
                    c = _cell_es4(r["prob"], r["eps"], r["grid"])
                    out.append(_rec(self.config, c, 0, {"status": "ok"},
                                    {k: v for k, v in r.items() if k not in ES4_OUT}))
        if tp.get("legacy_xcheck"):
            p = tp["legacy_xcheck"]
            p = p if os.path.isabs(p) or root is None else os.path.join(root, p)
            with open(p, encoding="utf-8") as fh:
                for ln in fh.read().splitlines():
                    ln = re.sub(r" t=[0-9.]+s$", "", ln)
                    mt = XLINE.match(ln)
                    c = (SANITY if ln.startswith("# sanity") else
                         _cell_x(mt.group(1), mt.group(2), mt.group(3), mt.group(4), mt.group(5)) if mt else None)
                    if c is not None:
                        out.append(_rec(self.config, c, 0, {"status": "ok"}, {"line": ln}))
        return out




register_analysis("shape-recovery", _analysis.analyse, _analysis.render)
