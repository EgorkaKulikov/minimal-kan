"""Task ``identity-depth`` (former E5b: ``run_e5b_identity.py`` and ``run_e5b_depth.py``): the cost of the
identity g(t) = t, which a non-polynomial generating space represents only approximately.

Cells (each a sequential task with the single step 0 and the single job seed 0):
  identity  (method, 'e:identity', part='identity', n)   -- relative L2 error of the least-squares projection of
            g(t) = t on [-1, 1] (gelsd on 8001 points, error on 20011 points, divided by ||t||_2); no training;
  depth     (method, target, part='depth', n, mode, L)   -- KAN of widths [d, 2, ..., 2, 1] (L layers), trained by
            the former E5 loop (``train_best``) once per seed of ``task_params.depth.seeds``; the reported value
            is the median over these seeds (the stored file keeps only the medians).
            mode 'nobase' = no residual term (w^b = 0, condition of L5b), 'base' = SiLU term w^b silu(x)
            (clamped to [-1, 1], xavier init) as in the former ``MinimalSplineKAN(use_base=True)``.
Methods: ``md-ms`` (family B | T | H, gated as in E0) and ``md-bspline-cubic`` (identity part only, G = n - 1).
task_params: identity {labels, ns}, depth {labels, targets, depths, modes, seeds, n, n_train, n_test, sigma_c},
legacy_identity (identity values of the former code, JSON), legacy_depth (former E5b-depth.json).
Record: node = {gate_reasons}; metrics = eps_rel (identity) or rmse_test (depth; fresh runs also rmse_seeds,
best_epochs, not compared by resample).
"""
from __future__ import annotations

import json
import os
import statistics
import time
from typing import Any, Dict, List

import torch

from minimal_kan import nn as N

from ...registry import REGISTRY, get, register
from ...tasks.base import Cell, Task
from ._fit import F64, cubic_reference, gated_basis, generating
from ._md_fit import train_best


class IdentityTarget:
    """g(t) = t on [-1, 1]: the function every inner KAN edge must represent to pass a value on unchanged."""
    name, d, formula, structure, norm = "identity", 1, "t on [-1, 1]", "identity", "none"

    def __call__(self, t):
        return t

    edge = __call__


REGISTRY.add("target", "e:identity", IdentityTarget(), doc="[approx_e] identity g(t) = t on [-1, 1] (E5b)")
register("metric", "eps_rel", doc="[identity-depth] ||t - P t||_2 / ||t||_2 of the LSQ projection of the identity "
         "(computed by the task)")("eps_rel")


def identity_cost(design, a: float = -1.0, b: float = 1.0, n_fit: int = 8001, n_eval: int = 20011) -> float:
    """||t - P t||_2 / ||t||_2 on [a, b], P the least-squares projector on the span of ``design``."""
    with torch.no_grad():
        t = torch.linspace(a, b, n_fit, dtype=F64)
        c = torch.linalg.lstsq(design(t), t.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
        te = torch.linspace(a, b, n_eval, dtype=F64)
        resid = design(te) @ c - te
        return float(torch.sqrt((resid ** 2).mean()) / torch.sqrt((te ** 2).mean()))


def make_kan_depth(params: Dict[str, Any], widths, n: int, use_base: bool, sigma_c: float = 0.1):
    """Minimal-spline KAN with or without the SiLU residual term (former ``common_e56.make_model``)."""
    spec = N.EdgeSpec(generating(params), n=int(n), a=-1.0, b=1.0, param="coef")
    return N.KAN(list(widths), spec, base="silu" if use_base else None, base_clamp=True, base_init="xavier",
                 init=N.InitConfig("coef", sigma_c), share_basis=True)


def node_of(params: Dict[str, Any], cubic: bool) -> Dict[str, Any]:
    fam = "cubic" if cubic else params["family"]
    shape = params.get("gamma") if fam == "T" else params.get("kappa") if fam == "H" else None
    return {"family": fam, "shape": None if shape is None else float(shape)}


def legacy_key(params: Dict[str, Any], cubic: bool, n: int) -> str:
    if cubic:
        return f"cubic|{n}"
    fam = params["family"]
    if fam == "B":
        return f"B|{n}"
    return f"{fam}|{float(params['gamma' if fam == 'T' else 'kappa']):g}|{n}"


@register("task", "identity-depth", doc="cost of the identity: LSQ projection of g(t) = t and depth as a factor "
          "(former E5b)")
class IdentityDepthTask(Task):
    name = "identity-depth"
    needs_budget = True
    resample_ignore = (r"^rmse_seeds$", r"^best_epochs$")

    def _spec(self, cell: Cell):
        return next(m for m in self.config.methods if m.key == cell.method)

    def _tp(self, part: str) -> Dict[str, Any]:
        return dict(self.config.task_params.get(part) or {})

    def cells(self) -> List[Cell]:
        out: List[Cell] = []
        ip, dp = self._tp("identity"), self._tp("depth")
        for lab in ip.get("labels", []):
            for n in ip.get("ns", []):
                out.append(Cell(lab, "e:identity", (("part", "identity"), ("n", int(n)))))
        for t in dp.get("targets", []):
            for mode in dp.get("modes", ["nobase", "base"]):
                for lab in dp.get("labels", []):
                    for L in dp.get("depths", []):
                        out.append(Cell(lab, str(t), (("part", "depth"), ("n", int(dp.get("n", 10))),
                                                      ("mode", str(mode)), ("L", int(L)))))
        return out

    def jobs(self):
        for c in self.cells():
            yield c, 0

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        t0 = time.perf_counter()
        spec, fac = self._spec(cell), dict(cell.factors)
        n, cubic = int(fac["n"]), spec.name == "md-bspline-cubic"
        if fac["part"] == "identity":
            if cubic:
                cb = cubic_reference(n)
                eps, reasons = identity_cost(lambda t, _b=cb: _b(t)), []
            else:
                basis, reasons = gated_basis(dict(spec.params), n)
                eps = float("nan") if basis is None else identity_cost(lambda t, _b=basis: _b.dense(t))
            return {"node": {"gate_reasons": reasons, **node_of(dict(spec.params), cubic)}, "metrics": {"eps_rel": eps},
                    "timing": {"seconds": time.perf_counter() - t0}}
        if cubic:
            raise ValueError(f"{cell.key}: the depth part has minimal-spline methods only")
        params, dp = dict(spec.params), self._tp("depth")
        basis, reasons = gated_basis(params, n)
        if basis is None:
            raise ValueError(f"{cell.key}: basis rejected by the gate: {reasons}")
        tgt, L = get("target", cell.target), int(fac["L"])
        widths = [tgt.d] + [2] * (L - 1) + [1]
        b = self.config.budget
        vals, eps_best = [], []
        for s in dp.get("seeds", [1, 2]):
            model = make_kan_depth(params, widths, n, fac["mode"] == "base", float(dp.get("sigma_c", 0.1)))
            r = train_best(model, tgt, int(s), data_seed=int(self.config.seeds.data[0]),
                           n_train=int(dp.get("n_train", 1200)), n_test=int(dp.get("n_test", 3000)),
                           epochs=int(b.steps), lr=float(b.lr), check_every=int(b.check_every),
                           legacy_stop_on_test=bool(self.config.task_params.get("legacy_stop_on_test", False)))
            vals.append(r["rmse"])
            eps_best.append(r["best_epoch"])
        return {"node": {"gate_reasons": []},
                "metrics": {"rmse_test": statistics.median(vals), "rmse_seeds": vals, "best_epochs": eps_best},
                "timing": {"seconds": time.perf_counter() - t0}}

    # -- stored records of the former format ---------------------------------------------------------
    def _record(self, cell: Cell, metrics: Dict[str, Any]) -> Dict[str, Any]:
        spec, part = self._spec(cell), dict(cell.factors)["part"]
        node: Dict[str, Any] = {"gate_reasons": []}
        if part == "identity":
            node.update(node_of(dict(spec.params), spec.name == "md-bspline-cubic"))
        return {"experiment": self.config.name, "cell": cell.key, "factors": dict(cell.factors), "seed": 0,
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
        out: List[Dict[str, Any]] = []
        ident, depth = self._load("legacy_identity"), self._load("legacy_depth")
        for c in self.cells():
            fac, spec = dict(c.factors), self._spec(c)
            if fac["part"] == "identity" and ident is not None:
                k = legacy_key(dict(spec.params), spec.name == "md-bspline-cubic", int(fac["n"]))
                if k in ident["values"]:
                    out.append(self._record(c, {"eps_rel": ident["values"][k]}))
            elif fac["part"] == "depth" and depth is not None:
                tm = depth.get(f"{c.target[2:]}|{fac['mode']}", {}).get(c.method)
                L_list = [int(x) for x in self._tp("depth").get("depths", [])]
                if tm is not None and int(fac["L"]) in L_list:
                    out.append(self._record(c, {"rmse_test": tm[L_list.index(int(fac["L"]))]}))
        return out
