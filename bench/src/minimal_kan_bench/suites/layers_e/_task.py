"""Task ``layer-lsq``: the blocks of a layer study as cells (one sequential step 0 per cell, so that stored
records of the former format take part in ``mkbench analyse`` and ``mkbench resample``).

Methods (one per block; the config label is the block's method key):
  he-edges      target x configuration x n -> rel_l2, cond, n_coef, gate_ok (node: specs of the edges)
  he-stability  target x configuration x fit variant (n fixed) -> rel_l2
  he-select     target (d = 2) -> exhaustive choice of the edge spaces from data
  he-pilot      depth L x scheme -> median / min / max of a trained deep network (training: pilot)
  he-extension  n -> hetero and uniform errors, best uniform, gap in orders, cond of the hetero design
  he-repro      n -> reproduction residual of T and H
  he-scan       n -> best of the uniform scan (T_g, H_k on a grid, B), gap, uniform values below 1e-12
  he-spread     configuration -> min / max / spread over 3 fit seeds x 3 fit sizes (n fixed)
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

from ...registry import get, register
from ...tasks.base import Cell, Task
from . import _blocks as BL

BLOCKS = ("he-edges", "he-stability", "he-select", "he-pilot", "he-extension", "he-repro", "he-scan",
          "he-spread")
for _b in BLOCKS:
    register("method", _b, doc=f"[layer-lsq] block {_b[3:]} of the heterogeneous-edges study")(_b)


def _tgt(name: str) -> str:
    return name if name.startswith("he:") else f"he:{name}"


def grid_of(spec: Dict[str, Any]) -> List[float]:
    return [float(spec.get("step", 0.25)) * k for k in range(1, int(spec.get("count", 24)) + 1)]


@register("task", "layer-lsq", doc="layer studies by direct least squares (+ a training pilot): blocks as cells")
class LayerLsqTask(Task):
    name = "layer-lsq"
    needs_budget = False

    def _p(self, key: str) -> Dict[str, Any]:
        return dict(self.config.task_params.get(key) or {})

    def _spec(self, cell: Cell):
        return next(m for m in self.config.methods if m.key == cell.method)

    def cells(self) -> List[Cell]:
        tp, out = self.config.task_params, []
        for m in self.config.methods:
            k, nm = m.key, m.name
            if nm == "he-edges":
                out += [Cell(k, t, (("config", c), ("n", int(n)))) for t in self.config.targets
                        for c in tp.get("configs", []) for n in tp.get("ns", [])]
            elif nm == "he-stability":
                p = self._p("stability")
                out += [Cell(k, _tgt(t), (("config", c), ("variant", v))) for t in p["targets"]
                        for c in p["configs"] for v in p["variants"]]
            elif nm == "he-select":
                out += [Cell(k, _tgt(t), (("n", int(self._p("select")["n"])),)) for t in self._p("select")["targets"]]
            elif nm == "he-pilot":
                p = self._p("pilot")
                out += [Cell(k, _tgt(p["target"]), (("L", int(L)), ("scheme", s))) for L in p["Ls"]
                        for s in p["schemes"] if not (int(L) == 1 and s == "hetero")]
            elif nm in ("he-extension", "he-repro", "he-scan"):
                p = self._p(nm[3:])
                out += [Cell(k, _tgt(p.get("target", "mix2")), (("n", int(n)),)) for n in p["ns"]]
            elif nm == "he-spread":
                p = self._p("spread")
                out += [Cell(k, _tgt(p["target"]), (("config", c),)) for c in p["configs"]]
        return out

    def jobs(self):
        for c in self.cells():
            yield c, int(self.config.seeds.init[0])

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        nm, f = self._spec(cell).name, dict(cell.factors)
        tgt = get("target", cell.target)
        node: Dict[str, Any] = {}
        if nm == "he-edges":
            from ._edges import edge_specs
            node = {"specs": [list(s) for s in edge_specs(f["config"], tgt)]}
            m = BL.edges_cell(tgt, f["config"], int(f["n"]))
        elif nm == "he-stability":
            m = BL.stability_cell(tgt, f["config"], f["variant"], int(self._p("stability")["n"]))
        elif nm == "he-select":
            p = self._p("select")
            m = BL.select_cell(tgt, int(f["n"]), p["t_shapes"], p["h_shapes"])
        elif nm == "he-pilot":
            p = self._p("pilot")
            m = BL.pilot_cell(tgt, int(f["L"]), f["scheme"], n=int(p["n"]), epochs=int(p["epochs"]),
                              lr=float(p["lr"]), seeds=[int(s) for s in p["seeds"]])
        elif nm == "he-extension":
            m = BL.extension_cell(tgt, int(f["n"]))
        elif nm == "he-repro":
            p = self._p("repro")
            m = BL.repro_cell(int(f["n"]), float(p["gamma"]), float(p["kappa"]))
        elif nm == "he-scan":
            p = self._p("scan")
            m = BL.scan_cell(tgt, int(f["n"]), grid_of(p["grid"]), int(f["n"]) in [int(x) for x in p["second_ns"]])
        elif nm == "he-spread":
            m = BL.spread_cell(tgt, f["config"], int(self._p("spread")["n"]))
        else:
            raise ValueError(f"layer-lsq: unknown block {nm!r}")
        return {"node": node, "metrics": m, "timing": {"seconds": time.perf_counter() - t0}}

    # -- stored records of the former format (E12-hetero.json, E12-revision.json, E12-scan-all-n.json) -----
    def _load(self, key: str):
        p = (self.config.task_params.get("legacy_raw") or {}).get(key)
        if not p:
            return None
        path = p if os.path.isabs(p) else os.path.join(self.config.root or os.getcwd(), p)
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def stored_records(self) -> List[Dict[str, Any]]:
        by_key = {c.key: c for c in self.cells()}
        out: List[Dict[str, Any]] = []

        def add(cell_key: str, metrics: Dict[str, Any], node: Dict[str, Any] = None) -> None:
            c = by_key.get(cell_key)
            if c is None:
                return
            out.append({"experiment": self.config.name, "cell": c.key, "factors": dict(c.factors), "seed": 0,
                        "step": 0, "method": c.method, "method_name": self._spec(c).name, "target": c.target,
                        "status": "ok", "node": node or {}, "metrics": metrics, "timing": {}})

        lab = {m.name: m.key for m in self.config.methods}
        h, r, s = self._load("hetero"), self._load("revision"), self._load("scan")
        if h is not None:
            self._stored_hetero(h, lab, add)
        if r is not None:
            self._stored_revision(r, lab, add)
        if s is not None:
            self._stored_scan(s, r, lab, add)
        return out

    def _stored_hetero(self, h, lab, add) -> None:
        for t, blk in h.get("H_A", {}).items():
            for c, row in blk["rows"].items():
                for n, v in row["by_n"].items():
                    add(f"{lab.get('he-edges')}|he:{t}|config={c},n={n}", dict(v), {"specs": row["specs"]})
        for t, blk in h.get("stability", {}).items():
            for c, vs in blk.items():
                for v, x in vs.items():
                    add(f"{lab.get('he-stability')}|he:{t}|config={c},variant={v}", {"rel_l2": x})
        n_sel = int(self._p("select").get("n", 20))
        for t, x in h.get("H_C", {}).items():
            add(f"{lab.get('he-select')}|he:{t}|n={n_sel}", dict(x))
        pt = _tgt(self._p("pilot").get("target", "add_harm"))
        for L, row in h.get("H_B_pilot", {}).items():
            for sc, x in row.items():
                if isinstance(x, dict):
                    add(f"{lab.get('he-pilot')}|{pt}|L={int(L[1:])},scheme={sc}", dict(x))

    def _stored_revision(self, r, lab, add) -> None:
        et = _tgt(self._p("extension").get("target", "mix2"))
        for n, x in r.get("B1_n_extension", {}).items():
            add(f"{lab.get('he-extension')}|{et}|n={n}", dict(x))
        for n, x in r.get("B1_cause", {}).items():
            add(f"{lab.get('he-repro')}|{_tgt(self._p('repro').get('target', 'mix2'))}|n={n}",
                {"repro_T": x["repro_T"], "repro_H": x["repro_H"]})
        st = _tgt(self._p("spread").get("target", "mix2"))
        for c, x in r.get("M3_stability", {}).items():
            if c != "cross_implementation_note":
                add(f"{lab.get('he-spread')}|{st}|config={c}", dict(x))

    def _stored_scan(self, s, r, lab, add) -> None:
        m2 = (r or {}).get("M2_dense_scan", {})
        sc_t = _tgt(self._p("scan").get("target", "mix2"))
        for n, x in s.items():
            x = dict(x)
            if n in m2:
                x["second"] = m2[n]["second"]
            add(f"{lab.get('he-scan')}|{sc_t}|n={n}", x)
