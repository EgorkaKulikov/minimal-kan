"""Blocks of the training-time study (former E14): M1 time per epoch, M2 time and epochs to a tolerance,
M3 basis build time.  Procedures as in the former ``run_e14_timing.py`` (``m1_replicate``, ``m2_run``,
``m3``); constants from ``task_params`` (defaults = the former constants)."""
from __future__ import annotations

from typing import Any, Dict, List

import torch

from ...registry import REGISTRY
from ...tasks.base import Cell
from . import _e14_models as M
from ._task import Block, TimingTask, add_block

FAMILIES = ("B", "T", "H", "cheb", "B_ctrl")
BUILD_FAMILIES = ("B", "T", "H", "B_ctrl")
for _t in ("harm1d", "poly1d"):
    REGISTRY.add("target", f"e14:{_t}", _t, doc=f"[timing_e] E14 target {M.FORMULAS[_t]}")
REGISTRY.add("target", "e14:build", "build", doc="[timing_e] no target: basis construction only (E14 M3)")


def _shape(task: TimingTask):
    return float(task.p("gamma", 4.0)), float(task.p("kappa", 3.0))


def _runs(task: TimingTask) -> List[str]:
    return list(task.runs())


def _eps(task: TimingTask) -> List[float]:
    return [float(e) for e in task.p("eps_levels", [1e-3, 1e-5, 1e-7])]


class M1(Block):
    name = "e14-m1"
    doc = "time of one training epoch (fwd + bwd + Adam step), replicates with rotating family order"
    resample_ignore = (r"^per_epoch$", r"^warmup$", r"^warmup_summary$")

    def cells(self, task, key):
        return [Cell(key, "e14:harm1d", (("run", r), ("n", int(n)))) for r in _runs(task)
                for n in task.p("n_values", [10, 20, 40])]

    def run_step(self, task, cell, seed):
        n, (g, k) = int(dict(cell.factors)["n"]), _shape(task)
        x, y, _, _ = M.make_data(cell.target[4:])
        reps, block, warm_ep = int(task.p("replicates", 40)), int(task.p("epoch_block", 100)), \
            int(task.p("warmup_epochs", 20))
        lr = float(task.p("lr", 1e-2))
        per, warm = [], []
        for rep in range(reps):
            order = FAMILIES[rep % len(FAMILIES):] + FAMILIES[:rep % len(FAMILIES)]
            models = {f: M.make_model(f, n, g, k) for f in order}
            opts = {f: torch.optim.Adam(models[f].parameters(), lr=lr) for f in order}
            w = {f: M.timed(lambda f=f: M.run_epochs(models[f], opts[f], x, y, warm_ep)) / warm_ep for f in order}
            p = {f: M.timed(lambda f=f: M.run_epochs(models[f], opts[f], x, y, block)) / block for f in order}
            per.append({f: p[f] for f in FAMILIES})
            warm.append({f: w[f] for f in FAMILIES})
        coefs = {f: M.n_coef(M.make_model(f, n, g, k)) for f in FAMILIES}
        return {"metrics": {"n_coef": coefs, "per_epoch": per, "warmup": warm}}

    def stored(self, task, key, run, raw):
        out = []
        for c in raw.get("m1", []):           # the former files keep only the warm-up summaries
            out.append((Cell(key, "e14:harm1d", (("run", run), ("n", int(c["n"])))),
                        {"n_coef": c["n_coef"], "per_epoch": c["raw"], "warmup_summary": c["warm"]}, {}))
        return out


class M2(Block):
    name = "e14-m2"
    doc = "time and epochs to the tolerances eps (test RMSE checked every check_every epochs) + LSQ ceiling"
    resample_ignore = (r"^seconds_run$",)

    def cells(self, task, key):
        return [Cell(key, t, (("run", r), ("family", f), ("n", int(task.p("n_tol", 20)))))
                for r in _runs(task) for t in task.config.targets if t != "e14:build" for f in FAMILIES]

    def run_step(self, task, cell, seed):
        f = dict(cell.factors)
        fam, n, (g, k) = f["family"], int(f["n"]), _shape(task)
        x_tr, y_tr, x_te, y_te = M.make_data(cell.target[4:])
        m = M.make_model(fam, n, g, k)
        opt = torch.optim.Adam(m.parameters(), lr=float(task.p("lr", 1e-2)))
        eps, check, cap = _eps(task), int(task.p("check_every", 50)), int(task.p("max_epochs", 60000))
        hit: Dict[str, Any] = {f"{e:g}": None for e in eps}
        best, elapsed, ep = float("inf"), 0.0, 0
        while ep < cap:
            elapsed += M.timed(lambda: M.run_epochs(m, opt, x_tr, y_tr, check))
            ep += check
            with torch.no_grad():
                rmse = float(torch.sqrt(((m(x_te).squeeze(-1) - y_te) ** 2).mean()))
            best = min(best, rmse)
            for e in eps:
                if hit[f"{e:g}"] is None and rmse <= e:
                    hit[f"{e:g}"] = dict(epochs=ep, seconds=elapsed, rmse=rmse)
            if all(v is not None for v in hit.values()):
                break
        e0 = M.ceiling_e0(fam, n, cell.target[4:], g, k)
        return {"metrics": dict(best_rmse=best, epochs_run=ep, seconds_run=elapsed, hit=hit, n_coef=M.n_coef(m),
                                ceiling_e0=e0, best_over_ceiling=best / e0,
                                unreachable_at_n={f"{e:g}": (hit[f"{e:g}"] is None and e < e0) for e in eps})}

    def stored(self, task, key, run, raw):
        keep = ("best_rmse", "epochs_run", "seconds_run", "hit", "n_coef", "ceiling_e0", "best_over_ceiling",
                "unreachable_at_n")
        return [(Cell(key, f"e14:{r['target']}", (("run", run), ("family", r["family"]), ("n", int(r["n"])))),
                 {k: r[k] for k in keep if k in r}, {}) for r in raw.get("m2", [])]


class M3(Block):
    name = "e14-m3"
    doc = "construction time of the minimal-spline basis object (one-off cost), repeats after 3 warm-up builds"
    resample_ignore = (r"^build$", r"^build_summary$")

    def cells(self, task, key):
        return [Cell(key, "e14:build", (("run", r), ("n", int(n)))) for r in _runs(task)
                for n in task.p("n_values", [10, 20, 40])]

    def run_step(self, task, cell, seed):
        n, (g, k) = int(dict(cell.factors)["n"]), _shape(task)
        out = {}
        for f in BUILD_FAMILIES:
            for _ in range(3):
                M.build_basis(f, n, g, k)
            out[f] = [M.timed(lambda f=f: M.build_basis(f, n, g, k)) for _ in range(int(task.p("build_repeats", 30)))]
        return {"metrics": {"build": out}}

    def stored(self, task, key, run, raw):
        return [(Cell(key, "e14:build", (("run", run), ("n", int(r["n"])))),
                 {"build_summary": {f: r[f] for f in BUILD_FAMILIES}}, {}) for r in raw.get("m3", [])]


for _b in (M1(), M2(), M3()):
    add_block(_b)
