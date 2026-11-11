"""Structure of the target in trained edges: former EC3 + EC3x + EX3 (= EC3y) of experiments/kan2.

Trained [2,2,1] / [2,4,1] KANs on sep = f g, sepE = e^{-(f+g)}, comp = sin(f+g) (f = sin 2x, g = e^{-4t});
first layer spec theta*, detuned +-5 %, B, controls CB3 / CHEB / RBF / oracle; 10 seeds; distance of each
first-layer edge to the decomposition spaces {A, Q, P} (EC3, H-EC3a / H-EC3b), sep extended structures on
reruns with stored edges (EC3x, A-32) and the extended exact-representation measure D^ext on the sepE / comp
reruns (EX3, H-EC3y).  Task ``edge-structure``: one cell = (method ec3:<variant>, target ec3:<target>,
arch, run in {EC3, EC3x, EX3}); sequential with the single step 0 so that stored records of the former
format (``task_params.legacy_raw``, read in place; edge arrays from the former .npz) take part in
``mkbench analyse`` / ``mkbench resample``.  Nets and training: ``minimal_kan_bench.common`` (``pde_models``, ``pde_train``).
"""
from __future__ import annotations

import glob as _g
import os
import time
from typing import Any, Dict, List

from ...analysis import register_analysis
from ...migration import legacy_raw
from ...registry import REGISTRY, register
from ...tasks.base import Cell, Task
from . import analysis as _analysis

VARS = ("spec", "spec+0.05", "spec-0.05", "B", "CB3", "CHEB", "RBF", "oracle", "spec-i")
TARGETS = ("add", "sep", "sepE", "comp")
MAIN4 = ("spec", "spec+0.05", "spec-0.05", "B")

for _v in VARS:
    register("method", f"ec3:{_v}", doc=f"[edge_structure_e] EC3 first-layer variant {_v}")(f"ec3:{_v}")
for _t in TARGETS:
    REGISTRY.add("target", f"ec3:{_t}", f"ec3:{_t}", doc=f"[edge_structure_e] EC3 target {_t}")
REGISTRY.add("metric", "ec3-E", lambda model, data: float("nan"),
             doc="[edge_structure_e] relative L2 error on the 101x101 test grid (record field metrics.E)")
register_analysis("edge-structure", _analysis.analyse, _analysis.render)


def _cell(var, tg, arch, run) -> Cell:
    return Cell(f"ec3:{var}", f"ec3:{tg}", (("arch", arch), ("run", run)))


def _planned():
    """(var, target, arch, run, part) of the former batches rerun_ec.sh ec3 / ec3x, rerun_ex.sh ex3."""
    out = []
    for tg in ("sep", "sepE", "comp"):
        for a in ("221", "241"):
            out += [(v, tg, a, "EC3", f"{tg}_{a}_{v}") for v in MAIN4]
    for tg in ("sep", "sepE", "comp"):
        out += [(v, tg, "221", "EC3", f"{tg}_221_{v}") for v in ("CB3", "CHEB", "RBF")]
    out += [("oracle", tg, "221", "EC3", f"{tg}_221_oracle") for tg in ("sepE", "comp")]
    out += [(v, tg, "21", "EC3", "lsq21") for tg in TARGETS for v in MAIN4]
    out += [("spec-i", tg, a, "EC3", "init") for tg in ("sep", "sepE", "comp") for a in ("221", "241")]
    out += [(v, "sep", "221", "EC3x", f"sep_221_{v}") for v in MAIN4]
    out += [(v, tg, a, "EX3", f"EX3_{tg}_{a}_{v}") for tg in ("sepE", "comp") for a in ("221", "241") for v in MAIN4]
    return out


PARTS = {_cell(v, t, a, r).key: p for v, t, a, r, p in _planned()}
_CACHE: Dict[Any, Any] = {}


def _data():
    from . import _common as C
    if "data" not in _CACHE:
        _CACHE["data"] = C.data()
    return _CACHE["data"]


def _lohi(tg, arch):
    from . import _nets as N
    from ._run import ARCH
    if ARCH[arch] == 1:
        return None
    if (tg, arch) not in _CACHE:
        _CACHE[(tg, arch)] = N.interval(tg, ARCH[arch], _data()[0])
    return _CACHE[(tg, arch)]


def _npz_name(run, part):
    return f"EC3x-{part}.npz" if run != "EC3" else None


@register("task", "edge-structure", doc="EC3/EC3x/EX3: structure of the target in trained first-layer edges")
class EdgeStructureTask(Task):
    name = "edge-structure"
    needs_budget = False
    resample_ignore = (r"^t_sec$",)

    def cells(self) -> List[Cell]:
        return [_cell(v, t, a, r) for v, t, a, r, _ in _planned()]

    def jobs(self):
        seeds = list(self.config.seeds.init)
        for c in self.cells():
            f = dict(c.factors)
            det = c.method == "ec3:spec-i" or f["arch"] == "21"
            for s in ([0] if det else seeds):
                yield c, s

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def run_step(self, cell: Cell, seed: int, step: Any, scale: float = 1.0) -> Dict[str, Any]:
        from ._run import one
        t0 = time.perf_counter()
        f = dict(cell.factors)
        var, tg = cell.method.split(":", 1)[1], cell.target.split(":", 1)[1]
        arch, run, part = f["arch"], f["run"], PARTS[cell.key]
        Xtr, Xte = _data()
        lohi = _lohi(tg, arch)
        r = one(tg, arch, var, seed, Xtr, Xte, lohi, edges=run != "EC3", scale=scale)
        arr = r.pop("_edges", None)
        r.update(arch_key=arch, seed_key=seed, interval2=None if lohi is None else list(lohi))
        if arr is not None:
            r.update(edges_npz=f"experiments/raw/{_npz_name(run, part)}", edges_key=f"{tg}_{arch}_{var}_s{seed}")
            r["edges"] = arr.tolist()
        return self._record(cell, seed, r, part)

    def _record(self, c: Cell, seed: int, r: Dict[str, Any], part: str) -> Dict[str, Any]:
        node = {"status": r["status"]} if r["status"] == "ok" else {"status": r["status"], "error": r.get("error")}
        m = {k: v for k, v in r.items() if k not in ("status", "error")}
        m["part"] = part
        return {"node": node, "metrics": m, "timing": {"seconds": r.get("t_sec")}}

    def stored_records(self) -> List[Dict[str, Any]]:
        import numpy as np
        pats = self.config.task_params.get("legacy_raw")
        if not pats:
            return []
        root = self.config.root
        pats = [pats] if isinstance(pats, str) else list(pats)
        files = sorted({f for p in pats for f in _g.glob(p if os.path.isabs(p) else os.path.join(root, p))
                        if not f.endswith(".stamp.json")})
        out = []
        for fpath in files:
            base = os.path.basename(fpath)[:-len(".json")]
            run = "EC3" if base.startswith("EC3-") else ("EX3" if base.startswith("EC3x-EX3_") else "EC3x")
            doc = legacy_raw(fpath)[0]
            npz = None
            if run != "EC3":
                p = os.path.join(os.path.dirname(fpath), base + ".npz")
                npz = np.load(p) if os.path.exists(p) else None
            for r in doc["records"]:
                r = dict(r)
                if npz is not None and r.get("edges_key") in npz.files:
                    r["edges"] = npz[r["edges_key"]].tolist()
                c = _cell(r["variant"], r["target"], r["arch_key"], run)
                rec = self._record(c, int(r["seed_key"]), r, doc["part"])
                out.append({"experiment": self.config.name, "cell": c.key, "factors": dict(c.factors),
                            "seed": int(r["seed_key"]), "step": 0, "method": c.method, "method_name": c.method,
                            "target": c.target, "status": "ok", **rec, "timing": {}})
        return out
