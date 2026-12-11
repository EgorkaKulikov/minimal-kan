"""Long-term forecasting on ETTh1 / ETTm1 with calendar edges (former experiments/paper-ml/T-ML-11).

Task ``forecasting`` (implements the interface stub of ``tasks.stubs``).  One job = one former run of
``run_tml11.py``: (method, dataset, horizon, schedule, seed) through the pinned TSLib ``run.py`` (TimeKAN:
its own pinned ``run.py``), with the same seed patch, split, test windows (drop_last=False) and metrics.
TSLib / TimeKAN are an external dependency (``tools/setup_tslib.sh``, extra ``tslib``), never copied here.

Cells: method = former method (arms A-D: method ``calendar-kan``; DLinear, iTransformer, TimeKAN: method
``tslib-model``), target = dataset (ETTh1, ETTm1), factors horizon, lradj, epochs.  The plan is the former
full run as analysed (``plan``): 8 cells x {A, B, C, D, DLinear} x seeds 1-10 (type1, 10 epochs);
iTransformer and TimeKAN on ETTh1 x H96, seeds 1-10 (p8d supplementary rerun); supp block ETTh1 x 4 H x A-D,
seeds 1-10 (cosine, 20 epochs).  PatchTST and the transformers of the main table are "as reported" (p8 /
p8d): they are not in the plan.  Every job is a sequential task with one step (0) so that the stored former
rows (``task_params.legacy_raw``, read in place) take part in ``mkbench analyse`` and in resampling.

Record ``metrics`` = the former raw row without its key fields (n_test, mse, mae, params, vali_last,
vali_min, epochs_run, nan, returncode, tslib_commit); timing = wall_s.  Arms run the bench model
(``model.CalendarKAN`` on ``minimal_kan.nn``) through a scratch TSLib tree (``_external``); recomputing
iTransformer / TimeKAN / DLinear needs ``task_params.recompute_baselines: true`` (not done by the migration).
Analysis kind ``forecasting-t11`` (``analysis``).
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

from ...registry import REGISTRY, register
from ...tasks.base import Cell, Task
from . import _external as X

DATASETS = ("ETTh1", "ETTm1")
HORIZONS = (96, 192, 336, 720)
SEEDS = tuple(range(1, 11))
ARMS = X.ARMS
OUR_BASES = ("DLinear",)
RERUN_H96 = ("iTransformer", "TimeKAN")
AS_REPORTED = ("PatchTST", "iTransformer", "TimeKAN")      # p8 / p8d: main table "as reported"
MAIN = ("type1", 10)
SUPP = ("cosine", 20)
_KEYS = ("tag", "dataset", "horizon", "method", "seed", "lradj", "epochs", "wall_s")


def plan() -> List[Tuple[str, str, int, str, int, int]]:
    """(method, dataset, H, lradj, epochs, seed) of the former full run (p6, p7, p8d), as analysed."""
    out = [(m, d, h) + MAIN + (s,) for d in DATASETS for h in HORIZONS for m in ARMS + OUR_BASES
           for s in SEEDS]
    out += [(m, "ETTh1", 96) + MAIN + (s,) for m in RERUN_H96 for s in SEEDS]
    out += [(m, "ETTh1", h) + SUPP + (s,) for h in HORIZONS for m in ARMS for s in SEEDS]
    return out


class _Dataset:
    """Target entry of a forecasting dataset (ETT, read by TSLib from third_party/.../ETT-small)."""

    def __init__(self, name: str) -> None:
        self.name, self.d, self.formula = name, 7, f"{name} (ETT-small, 7 channels; TSLib split)"

    def __call__(self, *_: Any) -> Any:
        raise ValueError(f"{self.name}: a forecasting dataset, not a function target")


REGISTRY.add_pattern("target", lambda n: n in X.DATA, _Dataset,
                     doc="ETT forecasting datasets (ETTh1, ETTm1) for the task 'forecasting'")


@register("method", "calendar-kan", doc="[forecasting] one-layer minimal-spline KAN with calendar edges "
          "(former T-ML-11 arms; label = arm A | B | C | D)")
def _calendar_kan(widths=None, *, seq_len: int = 96, pred_len: int = 96, freq: str = "h", arm: str = "A",
                  label_len: int = 48, **kw: Any):
    from .model import CalendarKAN
    return CalendarKAN(seq_len, pred_len, freq, arm, label_len, **kw)


@register("method", "tslib-model", doc="[forecasting] a TSLib / TimeKAN model run by its pinned external "
          "code (label = model name: DLinear, iTransformer, TimeKAN)")
def _tslib_model(widths=None, **_: Any):
    raise ValueError("tslib-model: the model lives in the external TSLib / TimeKAN checkout")


def _replaces_stub(name: str) -> bool:
    """Importing ``tasks.base`` loads ``tasks.stubs`` first, which registers the interface stub of
    ``name``; this suite implements it, so the stub (and only the stub) is replaced."""
    if not REGISTRY.has("task", name):
        return False
    if "[interface only]" not in next(e.doc for e in REGISTRY.entries("task") if e.name == name):
        raise ValueError(f"task {name!r} is already implemented elsewhere")
    return True


@register("task", "forecasting", doc="Long-term forecasting through the pinned TSLib (former T-ML-11): "
          "calendar-edge KAN arms A-D and TSLib baselines on ETTh1 / ETTm1; one record per former run",
          replace=_replaces_stub("forecasting"))
class ForecastingTask(Task):
    """task_params: legacy_raw (former full.jsonl, read in place), repo_root (directory with third_party/,
    default ``../..`` of the experiment), threads (per run, default 2 as in the full run),
    recompute_baselines (default false: DLinear / iTransformer / TimeKAN rows are stored only),
    log_dir (optional: TSLib logs of fresh runs)."""
    name = "forecasting"
    needs_budget = False
    resample_ignore = (r"^wall_s$",)

    @staticmethod
    def make_cell(method: str, dataset: str, horizon: int, lradj: str, epochs: int) -> Cell:
        return Cell(method, dataset, (("horizon", int(horizon)), ("lradj", lradj), ("epochs", int(epochs))))

    def _plan(self):
        labels = {m.key for m in self.config.methods}
        for m, d, h, lr, ep, s in plan():
            if m in labels and d in self.config.targets:
                yield self.make_cell(m, d, h, lr, ep), s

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

    def _root(self) -> str:
        base = self.config.root or os.getcwd()
        r = self.config.task_params.get("repo_root", os.path.join("..", ".."))
        return r if os.path.isabs(r) else os.path.normpath(os.path.join(base, r))

    def execution_blocker(self, cell: Cell) -> str | None:
        if cell.method not in ARMS and not self.config.task_params.get("recompute_baselines", False):
            return (f"{cell.key}: baseline rows are stored only (set task_params.recompute_baselines "
                    "to rerun DLinear / iTransformer / TimeKAN through their external code)")
        return None

    def input_paths(self, cell: Cell) -> tuple[str, ...]:
        return X.input_paths(self._root(), cell.target, cell.method)

    def run_step(self, cell: Cell, seed: int, step: Any) -> Dict[str, Any]:
        tp = self.config.task_params
        fac = dict(cell.factors)
        if blocker := self.execution_blocker(cell):
            raise ValueError(blocker)
        row = X.run_one(self._root(), cell.target, fac["horizon"], cell.method, seed, fac["lradj"],
                        fac["epochs"], threads=int(tp.get("threads", 2)), log_dir=tp.get("log_dir"))
        return {"metrics": {k: v for k, v in row.items() if k not in _KEYS},
                "timing": {"seconds": row["wall_s"]}}

    def stored_records(self) -> List[Dict[str, Any]]:
        """Stored rows (``legacy_raw``, tag ``full``) as records of this task (rows outside the plan,
        e.g. failed attempts, are not records; the analysis takes only rc-0 rows of tag 'full')."""
        from ...common.archived_records import legacy_raw
        pat = self.config.task_params.get("legacy_raw")
        if not pat:
            return []
        planned = {c.key for c in self.cells()}
        out = []
        for r in legacy_raw(pat, root=self.config.root or os.getcwd()):
            if r.get("tag", "full") != "full":
                continue
            c = self.make_cell(r["method"], r["dataset"], r["horizon"], r["lradj"], r["epochs"])
            if c.key not in planned:
                continue
            out.append({"experiment": self.config.name, "cell": c.key, "factors": dict(c.factors),
                        "seed": int(r["seed"]), "step": 0, "method": c.method, "target": c.target,
                        "status": "ok", "metrics": {k: v for k, v in r.items() if k not in _KEYS},
                        "timing": {"seconds": r.get("wall_s")}})
        return out


def rows_from_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Records of the task -> former raw rows (tag 'full'), in record order."""
    rows = []
    for r in records:
        if r.get("status") != "ok":
            continue
        f = r.get("factors") or {}
        row = {"tag": "full", "dataset": r["target"], "horizon": int(f["horizon"]), "method": r["method"],
               "seed": int(r["seed"]), "lradj": f["lradj"], "epochs": int(f["epochs"])}
        row.update(r["metrics"])
        rows.append(row)
    return rows


from . import analysis as _analysis  # noqa: E402,F401  (registers the analysis kind forecasting-t11)
