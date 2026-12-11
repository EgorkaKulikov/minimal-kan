"""Continual learning on drifting inputs (former experiments/paper-ml/T-ML-13; protocol T-ML-13-p2 + -p3).

Task ``continual`` (implements the interface stub of ``tasks.stubs``).  The job plan of the former driver
``t13run.py`` is enumerated job by job; every job is a sequential task with a single step (0), so that
stored records of the former format (``task_params.legacy_raw``: glob of ``full_<cell>.jsonl``;
``task_params.legacy_state``: glob of ``full_<cell>_state.json``, read in place) take part in
``mkbench analyse`` and in resampling.

Cells (``task_params.cells``, default all 19 of the former ``CELLS``): target name = former cell name
(``s_mid-edge``, ``a1-21``, ...).  Per cell:
  * ``state|<cell>|stage=select`` (seed 0): space / lr / buffer / lambda selection (validation data only;
    former cmd_A + the selection part of cmd_B); the record's ``metrics`` is the former state file;
  * stage ``main``: 19 variants (former cmd_B list) x seeds 1-10;
  * stage ``buffer10``: [1,1] cells only, replay with B = 10, 7 methods x seeds 1-3;
  * stage ``double``: hypothesis cells only, 15 variants x seeds 1-3, 2 x 1500 Adam steps (rule 12).
A training job uses the selection of its cell (stored state, or a ``select`` record in results/raw).
Record ``metrics`` = the former raw row (R, Rval, diverged, n_params, metrics, B, lam), timing = sec.

Edge models: minimal splines on ``minimal_kan.basis`` (stable T/H frames), the other kinds and the MLP
on ``minimal_kan.baselines`` (see ``_core``).  Analysis kind ``continual-t13`` (``analysis``).
"""
from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from ...common.jsonl import read_records
from ...registry import REGISTRY, register
from ...targets import Target
from ...tasks.base import Cell, Task
from . import _core as T
from . import _select as S

CELLS: Dict[str, Dict[str, Any]] = {
    "s_mid-edge": {"target": "s_mid", "widths": [1, 1], "K": 25, "hyp": True},
    "a1-21": {"target": "a1", "widths": [2, 1], "K": 25, "hyp": True},
    "a1-251": {"target": "a1", "widths": [2, 5, 1], "K": 12, "hyp": True},
}
for _nm in ("s_low", "s_high", "d_low", "d_mid", "d_high"):
    CELLS[f"{_nm}-edge"] = {"target": _nm, "widths": [1, 1], "K": 25, "hyp": True}
for _nm in ("a2", "a3"):
    CELLS[f"{_nm}-21"] = {"target": _nm, "widths": [2, 1], "K": 25, "hyp": True}
    CELLS[f"{_nm}-251"] = {"target": _nm, "widths": [2, 5, 1], "K": 12, "hyp": True}
for _nm in ("R", "k"):
    CELLS[f"{_nm}-edge"] = {"target": _nm, "widths": [1, 1], "K": 25, "hyp": False}
CELLS["a4-21"] = {"target": "a4", "widths": [2, 1], "K": 25, "hyp": False}
CELLS["a4-251"] = {"target": "a4", "widths": [2, 5, 1], "K": 12, "hyp": False}
for _nm in ("a1", "a2", "a3"):   # p2 M5: drift along one coordinate, [2,1], descriptive
    CELLS[f"{_nm}-21-one"] = {"target": _nm, "widths": [2, 1], "K": 25, "hyp": False, "drift": "one"}
LR_GRID = (3e-3, 1e-2)
LR_SPACE = 1e-2
MAIN_VARIANTS = ([("phi_hat", "naive"), ("phi_hat", "replay"), ("ms_oracle", "naive"),
                  ("B", "naive"), ("B", "replay"), ("bspl3", "naive"), ("bspl3", "replay")]
                 + [(m, v) for m in S.GLOBAL for v in ("naive", "replay", "ewc")])
BUFFER10_METHODS = ("phi_hat", "B", "bspl3") + S.GLOBAL
DOUBLE_VARIANTS = ([("phi_hat", "naive"), ("B", "naive"), ("bspl3", "naive")]
                   + [(m, "naive") for m in S.GLOBAL]
                   + [(m, v) for m in S.GLOBAL for v in ("replay", "ewc")])
assert len(MAIN_VARIANTS) == 19 and len(DOUBLE_VARIANTS) == 15


def cell_obj(name: str) -> Dict[str, Any]:
    c = dict(CELLS[name])
    c["tasks"] = lambda s, t=c["target"], d=c.get("drift", "diag"): T.make_tasks(t, s, drift=d)
    return c


def jdump(x):
    """JSON form of a row (numpy arrays -> lists, non-finite floats -> strings)."""
    if isinstance(x, dict):
        return {str(k): jdump(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jdump(v) for v in x]
    if isinstance(x, np.ndarray):
        return [jdump(v) for v in x.tolist()]
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    return x


# -- targets: the former cell names (input dim and normalised f of the cell's target) ------------------
def _cell_target(name: str) -> Target:
    dim, f = T.target(CELLS[name]["target"])
    g = (lambda x: torch.as_tensor(f(x.numpy()))) if dim == 1 else \
        (lambda a, b: torch.as_tensor(f(a.numpy(), b.numpy())))
    return Target(name, dim, g, formula=f"T-ML-13 cell {name} (target {CELLS[name]['target']})")


REGISTRY.add_pattern("target", lambda n: n in CELLS, _cell_target,
                     doc="T-ML-13 cell names (s_mid-edge, a1-21, ...): drifting-input continual tasks")


@register("method", "t13-model", doc="[continual] model of a former T-ML-13 arm; the edge space is "
          "selected per cell (label = arm: phi_hat, ms_oracle, B, bspl3, cheb, fourier_per, rbf, mlp)")
def _t13_model(widths: Sequence[int], **_: Any) -> torch.nn.Module:
    raise ValueError("t13-model: the model of a T-ML-13 arm is built by the task from the cell's selection")


# -- the job plan ----------------------------------------------------------------------------------------
STAGES = ("select", "main", "buffer10", "double")
LOG_STAGES = ("space", "lr", "buffer", "lambda")        # former selection rows (kept in the select record)
_TIMING = ("time", "sec")


def plan_cell(name: str) -> List[Tuple[str, str, str, int]]:
    """(arm, stage, variant, seed) of one former cell, in the order of the former driver."""
    c = CELLS[name]
    out = [("select", "select", "-", 0)]
    out += [(m, "main", v, s) for s in range(1, 11) for m, v in MAIN_VARIANTS]
    if c["widths"] == [1, 1]:
        out += [(m, "buffer10", "replay", s) for s in (1, 2, 3) for m in BUFFER10_METHODS]
    if c["hyp"]:
        out += [(m, "double", v, s) for s in (1, 2, 3) for m, v in DOUBLE_VARIANTS]
    return out


def run_select(name: str, lr: float) -> Dict[str, Any]:
    """Training and model selection on validation data only: state and selection rows."""
    c = cell_obj(name)
    rows: List[Dict[str, Any]] = []
    log = rows.append
    state: Dict[str, Any] = {"cell": name, "spaces": {}}
    for m in S.KAN_METHODS + ("mlp",):
        r = S.select_space(m, c, LR_SPACE, 1, log)
        state["spaces"][m] = {"cfg": r["cfg"], "crit": r["crit"], "K_eff": r["K_eff"]}
    r = S.select_space("phi_hat", c, LR_SPACE, 4, log)
    state["spaces"]["ms_oracle"] = {"cfg": r["cfg"], "crit": r["crit"], "K_eff": r["K_eff"]}
    lrv = {}
    for lr_ in LR_GRID:
        vals = []
        for m in S.KAN_METHODS + ("mlp",):
            crit, _ = S._median_crit(m, state["spaces"][m]["cfg"], c, lr_, 1, seeds=(1, 2))
            vals.append(crit)
            log({"stage": "lr", "method": m, "lr": lr_, "crit": crit})
        lrv[str(lr_)] = vals
    state["lr_eval"] = lrv
    sp = {m: v["cfg"] for m, v in state["spaces"].items()}
    if lr != LR_SPACE:   # p3 minor 5: space selection repeated at the chosen lr
        for m in S.KAN_METHODS + ("mlp",):
            sp[m] = S.select_space(m, c, lr, 1, log)["cfg"]
        sp["ms_oracle"] = S.select_space("phi_hat", c, lr, 4, log)["cfg"]
    Bsel, Lsel = {}, {}
    for m in S.GLOBAL + ("phi_hat",) + S.LOCAL:
        Bsel[m] = S.select_buffer(m, sp[m], c, lr, log)
    for m in S.GLOBAL:
        Lsel[m] = S.select_lambda(m, sp[m], c, lr, log)
    state.update({"lr": lr, "spaces_used": sp, "buffer": Bsel, "lambda": Lsel})
    return {"state": jdump(state), "log": [jdump(r) for r in rows]}


def run_training(name: str, state: Dict[str, Any], arm: str, stage: str, variant: str, seed: int
                 ) -> Dict[str, Any]:
    """One former training row (stage main / buffer10 / double) from the cell's selection state."""
    c = cell_obj(name)
    lr, sp, Bsel, Lsel = state["lr"], state["spaces_used"], state["buffer"], state["lambda"]
    meth = "phi_hat" if arm == "ms_oracle" else arm
    fac = S.model_factory(meth, sp[arm], c["widths"], c["K"])
    if stage == "buffer10":
        B, lam = 10, 0.0
    else:
        B = Bsel[meth]["B"] if variant == "replay" else 0
        lam = Lsel[meth]["lam"] if variant == "ewc" else 0.0
    steps = 2 * T.STEPS if stage == "double" else T.STEPS
    seq = T.run_sequence(fac, c["tasks"](seed), lr, variant, B=B, lam=lam, seed=seed, steps=steps)
    return jdump({"B": B, "lam": lam, "R": seq["R"], "Rval": seq["Rval"], "diverged": seq["diverged"],
                  "n_params": seq["n_params"], "metrics": T.metrics(seq["R"])})


def _path(root: str, p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(root, p)


def _cell_name(path: str, suffix: str) -> str:
    base = os.path.basename(path)
    return base[base.index("_") + 1:-len(suffix)]


def _replaces_stub(name: str) -> bool:
    """Importing ``tasks.base`` loads ``tasks.stubs`` first, which registers the interface stub of
    ``name``; this suite implements it, so the stub (and only the stub) is replaced."""
    if not REGISTRY.has("task", name):
        return False
    if not getattr(REGISTRY.get("task", name), "__name__", "").endswith("Task") or \
            "[interface only]" not in next(e.doc for e in REGISTRY.entries("task") if e.name == name):
        raise ValueError(f"task {name!r} is already implemented elsewhere")
    return True


@register("task", "continual", doc="Continual learning on drifting inputs (former T-ML-13): selection, "
          "naive / replay / EWC sequences, forgetting (BWT); one record per former raw row",
          replace=_replaces_stub("continual"))
class ContinualTask(Task):
    """task_params: cells (subset of CELLS, default all), stages (subset of STAGES, default all), lr
    (learning rate chosen in the pilot, 1e-2), legacy_raw / legacy_state (globs of the former files),
    threads (default 1)."""
    name = "continual"
    needs_budget = False
    resample_ignore = (r"^t_(space|A|sel_BL|main|double)$", r"^n_main_seeds$", r"^time$", r"^sec$")

    def __init__(self, config) -> None:
        super().__init__(config)
        tp = config.task_params
        self.cell_names = [c for c in (tp.get("cells") or list(CELLS))]
        bad = [c for c in self.cell_names if c not in CELLS]
        if bad:
            raise ValueError(f"task_params.cells: unknown cells {bad}")
        self.stages = tuple(tp.get("stages") or STAGES)
        self.lr = float(tp.get("lr", 1e-2))
        self._states: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def make_cell(arm: str, name: str, stage: str, variant: str) -> Cell:
        fac = (("stage", stage),) if stage == "select" else (("stage", stage), ("variant", variant))
        return Cell(arm, name, fac)

    def _plan(self) -> List[Tuple[Cell, int]]:
        out = []
        for name in self.cell_names:
            for arm, stage, variant, seed in plan_cell(name):
                if stage in self.stages:
                    out.append((self.make_cell(arm, name, stage, variant), seed))
        return out

    def cells(self) -> List[Cell]:
        seen, out = set(), []
        for c, _ in self._plan():
            if c.key not in seen:
                seen.add(c.key)
                out.append(c)
        return out

    def jobs(self):
        from ...common.layout import filter_seeds
        yield from filter_seeds(self.config, self._plan())

    def steps(self, cell: Cell) -> List[int]:
        return [0]

    # -- selection state of a cell: results/raw select record, else the former state file ----------------
    def state(self, name: str) -> Dict[str, Any]:
        if name in self._states:
            return self._states[name]
        key = self.make_cell("select", name, "select", "-").key
        for r in read_records(self.config.raw_path) if os.path.exists(self.config.raw_path) else []:
            if r.get("cell") == key and r.get("status") == "ok":
                self._states[name] = r["metrics"]["state"]
        if name not in self._states:
            st = self._legacy_states().get(name)
            if st is None:
                raise ValueError(f"cell {name!r}: no selection state (run the select job first)")
            self._states[name] = st
        return self._states[name]

    def _legacy_states(self) -> Dict[str, Dict[str, Any]]:
        pat = self.config.task_params.get("legacy_state")
        if not pat:
            return {}
        root = self.config.root or os.getcwd()
        out = {}
        for f in sorted(glob.glob(_path(root, pat))):
            with open(f, encoding="utf-8") as fh:
                out[_cell_name(f, "_state.json")] = json.load(fh)
        return out

    def input_value(self, cell: Cell) -> Any:
        # Hash only the selection state consumed by this cell, not the output journal.
        if dict(cell.factors)["stage"] != "select":
            try:
                return self.state(cell.target)
            except ValueError:
                return None  # The worker will report a missing selection state as before.
        return None

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        torch.set_num_threads(int(self.config.task_params.get("threads", 1)))
        fac = dict(cell.factors)
        if fac["stage"] == "select":
            res = run_select(cell.target, self.lr)
            return {"metrics": res, "timing": {}}
        import time
        t0 = time.time()
        res = run_training(cell.target, self.state(cell.target), cell.method, fac["stage"], fac["variant"], seed)
        return {"metrics": res, "timing": {"seconds": time.time() - t0}}

    def stored_records(self) -> List[Dict[str, Any]]:
        """Stored rows (``legacy_raw``) and state files (``legacy_state``) as records of this task."""
        tp = self.config.task_params
        root = self.config.root or os.getcwd()
        states = self._legacy_states()
        out: List[Dict[str, Any]] = []

        def rec(c: Cell, seed: int, metrics: Dict[str, Any], seconds=None) -> Dict[str, Any]:
            return {"experiment": self.config.name, "cell": c.key, "factors": dict(c.factors), "seed": int(seed),
                    "step": 0, "method": c.method, "target": c.target, "status": "ok", "metrics": metrics,
                    "timing": {"seconds": seconds}}
        pat = tp.get("legacy_raw")
        for f in (sorted(glob.glob(_path(root, pat))) if pat else []):
            name = _cell_name(f, ".jsonl")
            if name not in self.cell_names:
                continue
            log = []
            for r in read_records(f):
                if r["stage"] in LOG_STAGES:
                    log.append({k: v for k, v in r.items() if k not in _TIMING})
                elif r["stage"] in self.stages:
                    m = {k: v for k, v in r.items()
                         if k not in _TIMING + ("stage", "method", "variant", "seed")}
                    c = self.make_cell(r["method"], name, r["stage"], r["variant"])
                    out.append(rec(c, r["seed"], m, r.get("sec")))
            if "select" in self.stages and name in states:
                out.append(rec(self.make_cell("select", name, "select", "-"), 0,
                               {"state": states[name], "log": log}))
        return out


def cells_from_records(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Records of the task -> former cells {name: {rows, state}} (rows = former raw rows, file order)."""
    cells: Dict[str, Dict[str, Any]] = {}
    for r in records:
        if r.get("status") != "ok":
            continue
        name = r["target"]
        fac = r.get("factors") or {}
        cell = cells.setdefault(name, {"rows": [], "state": {}})
        if fac.get("stage") == "select":
            cell["state"] = r["metrics"]["state"]
            continue
        row = {"stage": fac["stage"], "method": r["method"], "variant": fac["variant"], "seed": r["seed"]}
        row.update(r["metrics"])
        cell["rows"].append(row)
    return cells


from . import analysis as _analysis  # noqa: E402,F401  (registers the analysis kind continual-t13)
