"""Task ``direct-vs-grad`` (former E13): every procedure run of the study is one cell with one sequential step
0, so that the stored records of the former format take part in ``mkbench analyse`` and ``mkbench resample``.

Methods (config label -> registry name):
  e13-direct     run x target x edge x n -> rmse, sec_median, sec_spread, n_coef (+ cond in the main run)
  e13-grad       run x target x edge x n x opt x epochs -> rmse, sec, n_coef
  e13-linearity  L (widths [2, 1] or [2, 3, 1]) -> scale_ratio, scale_dev (H-C)
  e13-residual   n -> rmse_with_base (H-D, base term in the direct solve)
Runs: 'main' (former run_e13_direct.py: five target/edge combinations) and 'matched' (former
run_e13_matched.py: the truly matched edge T_8).  Edges are named in ``task_params.edges``.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List

from ...registry import REGISTRY, register
from ...tasks.base import Cell, Task
from . import _e13 as E

METHODS = ("e13-direct", "e13-grad", "e13-linearity", "e13-residual")
for _m in METHODS:
    register("method", _m, doc=f"[direct-vs-grad] {_m[4:]} block of the direct-vs-gradient study (E13)")(_m)
for _t, _f in E.TARGETS.items():
    REGISTRY.add("target", f"e13:{_t}", _f, doc=f"[layers_e] E13 target: {(_f.__doc__ or '').strip()}")


def _tg(name: str) -> str:
    return name if name.startswith("e13:") else f"e13:{name}"


@register("task", "direct-vs-grad", doc="one layer: direct least squares vs gradient training (former E13)")
class DirectVsGradTask(Task):
    name = "direct-vs-grad"
    needs_budget = False
    resample_ignore = (r"^sec", r"^cond$")     # timings are not compared; cond: rank-deficient designs

    def _p(self, key: str) -> Any:
        return self.config.task_params.get(key)

    def _spec(self, cell: Cell):
        return next(m for m in self.config.methods if m.key == cell.method)

    def runs(self) -> List[Dict[str, Any]]:
        """[(run, target, edge, label, ns, adam, lbfgs, cond)] in the order of the former scripts."""
        out = []
        mb = self._p("main") or {}
        for t, e, lab in mb.get("combos", []):
            out.append(dict(run="main", target=_tg(t), edge=e, label=lab, ns=mb["ns"], adam=mb["adam"],
                            lbfgs=mb["lbfgs"], cond=True))
        mt = self._p("matched") or {}
        if mt:
            out.append(dict(run="matched", target=_tg(mt["target"]), edge=mt["edge"], label="matched-true",
                            ns=mt["ns"], adam=mt["adam"], lbfgs=mt["lbfgs"], cond=False))
        return out

    def cells(self) -> List[Cell]:
        out: List[Cell] = []
        for m in self.config.methods:
            k = m.key
            if m.name == "e13-direct":
                out += [Cell(k, r["target"], (("run", r["run"]), ("edge", r["edge"]), ("n", int(n))))
                        for r in self.runs() for n in r["ns"]]
            elif m.name == "e13-grad":
                for r in self.runs():
                    for n in r["ns"]:
                        out += [Cell(k, r["target"], (("run", r["run"]), ("edge", r["edge"]), ("n", int(n)),
                                                      ("opt", o), ("epochs", int(ep))))
                                for o in ("adam", "lbfgs") for ep in r[o]]
            elif m.name == "e13-linearity":
                p = self._p("linearity")
                out += [Cell(k, _tg(p.get("target", "harm")), (("L", int(L)),)) for L in p["Ls"]]
            elif m.name == "e13-residual":
                p = self._p("residual")
                out += [Cell(k, _tg(p["target"]), (("n", int(n)),)) for n in p["ns"]]
        return out

    def jobs(self):
        for c in self.cells():
            yield c, int(self.config.seeds.init[0])

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    # -- one unit of work -----------------------------------------------------------------------------
    def _edge(self, name: str):
        fam, shape = (self._p("edges") or {})[name]
        return fam, (None if shape is None else float(shape))

    def _data(self, target: str):
        d = self._p("data") or {}
        return E.make_data(target[4:], int(d.get("seed", 20240101)), int(d.get("n_train", 1000)),
                           int(d.get("n_test", 2000)))

    def _skip_sizes(self) -> List[int]:
        """Sizes of the initial draws of the main-run models built before the probe points (former order)."""
        return [2 * (int(n) + 2) for r in self.runs() if r["run"] == "main" for n in r["ns"]
                for o in ("adam", "lbfgs") for _ in r[o]]

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        nm, f = self._spec(cell).name, dict(cell.factors)
        lr = self._p("lr") or {"adam": 1e-2, "lbfgs": 1.0}
        node: Dict[str, Any] = {}
        if nm in ("e13-direct", "e13-grad"):
            node = self._node(f["run"], cell.target, f["edge"])
        if nm == "e13-direct":
            fam, sh = self._edge(f["edge"])
            m = E.direct_solve(fam, sh, int(f["n"]), self._data(cell.target), int(self._p("repeats") or 5),
                               with_cond=f["run"] == "main")
        elif nm == "e13-grad":
            fam, sh = self._edge(f["edge"])
            lb = self._p("lbfgs") or {}
            m = E.grad_train(fam, sh, int(f["n"]), self._data(cell.target), int(f["epochs"]), f["opt"],
                             float(lr[f["opt"]]), seed=int(self._p("train_seed") or 1),
                             max_iter=int(lb.get("max_iter", 20)), history_size=int(lb.get("history_size", 50)))
            if f["run"] == "matched":             # the former matched run did not store n_coef of training
                m.pop("n_coef")
        elif nm == "e13-linearity":
            p = self._p("linearity")
            fam, sh = self._edge(p["edge"])
            x = E.stream_points(int(p["stream_seed"]), self._skip_sizes(), int(p.get("n_points", 64)))
            m = E.linearity(p["widths"][int(f["L"])], fam, sh, int(p["n"]), int(p["seed"]), x)
        elif nm == "e13-residual":
            fam, sh = self._edge(self._p("residual")["edge"])
            m = E.residual_term(fam, sh, int(f["n"]), self._data(cell.target))
        else:
            raise ValueError(f"direct-vs-grad: unknown block {nm!r}")
        return {"node": node, "metrics": m, "timing": {"seconds": time.perf_counter() - t0}}

    def _node(self, run: str, target: str, edge: str) -> Dict[str, Any]:
        """Family and former label of a procedure run (used by the analysis to rebuild the former files)."""
        r = next(x for x in self.runs() if x["run"] == run and x["target"] == target and x["edge"] == edge)
        return {"family": self._edge(edge)[0], "label": r["label"]}

    # -- stored records of the former format (E13-direct.json, E13-matched.json) -------------------------
    def _load(self, key: str):
        p = (self._p("legacy_raw") or {}).get(key)
        if not p:
            return None
        path = p if os.path.isabs(p) else os.path.join(self.config.root or os.getcwd(), p)
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def stored_records(self) -> List[Dict[str, Any]]:
        by_key = {c.key: c for c in self.cells()}
        lab = {m.name: m.key for m in self.config.methods}
        out: List[Dict[str, Any]] = []

        def add(key: str, metrics: Dict[str, Any]) -> None:
            c = by_key.get(key)
            if c is None:
                return
            f = dict(c.factors)
            node = self._node(f["run"], c.target, f["edge"]) if "edge" in f else {}
            out.append({"experiment": self.config.name, "cell": c.key, "factors": dict(c.factors), "seed":
                        int(self.config.seeds.init[0]), "step": 0, "method": c.method,
                        "method_name": self._spec(c).name, "target": c.target, "status": "ok", "node": node,
                        "metrics": metrics, "timing": {}})

        edge_of = {(r["target"], r["label"]): r["edge"] for r in self.runs() if r["run"] == "main"}
        d, mt = self._load("direct"), self._load("matched")
        keep_d = ("n_coef", "rmse", "sec_median", "sec_spread", "cond")
        keep_g = ("n_coef", "rmse", "sec")
        if d is not None:
            for x in d.get("direct", []):
                e = edge_of.get((_tg(x["target"]), x["label"]))
                add(f"{lab.get('e13-direct')}|e13:{x['target']}|run=main,edge={e},n={x['n']}",
                    {k: x[k] for k in keep_d})
            for x in d.get("grad", []):
                e = edge_of.get((_tg(x["target"]), x["label"]))
                add(f"{lab.get('e13-grad')}|e13:{x['target']}|run=main,edge={e},n={x['n']},opt={x['opt']},"
                    f"epochs={x['epochs']}", {k: x[k] for k in keep_g})
            ch = d.get("checks", {})
            lt = _tg((self._p("linearity") or {}).get("target", "harm"))
            for L in (1, 2):
                if f"L{L}_scale_ratio" in ch:
                    add(f"{lab.get('e13-linearity')}|{lt}|L={L}",
                        {"scale_ratio": ch[f"L{L}_scale_ratio"], "scale_dev": ch[f"L{L}_scale_dev"]})
            rt = _tg((self._p("residual") or {}).get("target", "harm"))
            for k, v in ch.items():
                if k.startswith("resid_n"):
                    add(f"{lab.get('e13-residual')}|{rt}|n={k[7:]}", {"rmse_with_base": v["rmse_with_base"]})
        mp = self._p("matched") or {}
        if mt is not None and mp:
            t, e = _tg(mp["target"]), mp["edge"]
            for x in mt.get("direct", []):
                add(f"{lab.get('e13-direct')}|{t}|run=matched,edge={e},n={x['n']}",
                    {k: x[k] for k in ("n_coef", "rmse", "sec_median", "sec_spread")})
            for x in mt.get("grad", []):
                add(f"{lab.get('e13-grad')}|{t}|run=matched,edge={e},n={x['n']},opt={x['opt']},"
                    f"epochs={x['epochs']}", {"rmse": x["rmse"], "sec": x["sec"]})
        return out
