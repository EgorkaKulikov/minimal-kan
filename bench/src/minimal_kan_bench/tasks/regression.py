"""Regression task: fit a target function on [-1, 1]^d (synthetic protocols).

task_params (all optional):
  widths      : network widths, a list (input width must equal the target dimension), or a mapping
                target -> list; default [d, 1].
  n_train, n_test, n_val : sample sizes (default 1000, 2000, 0).
  layout      : "separate" -- x_tr, then x_te, then x_val drawn in turn from one generator
                (former gk_harness.make_data; identical data when n_val = 0);
                "split"    -- one draw of n_train + n_val + n_test points split in that order
                (former grant_bench.train.make_data).
  init        : "generator" (model.reset_parameters(Generator(seed)), default; models without
                reset_parameters are built under torch.manual_seed(seed) in a forked RNG) |
                "global" (torch.manual_seed(seed) before the model is built, RNG not restored).
  report_point: "checkpoint" (default) | "every_step" -- see training.train.
  threads     : torch threads per job (default 1).
Several data seeds (seeds.data) become a design factor ``data_seed``.  With mini-batches
(budget.batch_size), several batch seeds (seeds.batch) become a design factor ``batch_seed``: jobs are
the product init seeds x batch seeds; one batch seed (or none: the init seed) is not a factor.  The batch
seed used is written to the record (``batch_seed``).  ``seeds.batch`` without ``budget.batch_size`` is
a config error (it would be unused).
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch

from ..metrics import n_params
from ..methods import build_method
from ..config import ConfigError
from ..registry import get, register
from ..training import train
from .base import Cell, Task

__all__ = ["RegressionTask", "make_data"]

F64 = torch.float64


def make_data(target, data_seed: int, n_train: int = 1000, n_test: int = 2000, n_val: int = 0,
              layout: str = "separate") -> Dict[str, torch.Tensor]:
    """Uniform samples on [-1, 1]^d; depends only on ``data_seed``."""
    g = torch.Generator().manual_seed(int(data_seed))
    d = target.d
    if layout == "separate":
        x_tr = torch.rand(n_train, d, generator=g, dtype=F64) * 2 - 1
        x_te = torch.rand(n_test, d, generator=g, dtype=F64) * 2 - 1
        x_val = torch.rand(n_val, d, generator=g, dtype=F64) * 2 - 1 if n_val else None
    elif layout == "split":
        x = 2 * torch.rand(n_train + n_val + n_test, d, generator=g, dtype=F64) - 1
        x_tr, x_val, x_te = x[:n_train], x[n_train:n_train + n_val], x[n_train + n_val:]
        x_val = x_val if n_val else None
    else:
        raise ValueError(f"layout must be 'separate' or 'split', got {layout!r}")
    data = {"x_tr": x_tr, "y_tr": target(x_tr), "x_te": x_te, "y_te": target(x_te)}
    if x_val is not None:
        data["x_val"], data["y_val"] = x_val, target(x_val)
    return data


@register("task", "regression", doc="fit a target function on [-1, 1]^d (synthetic protocols)")
class RegressionTask(Task):
    name = "regression"
    needs_budget = True

    def factors(self) -> List[Tuple[str, List[Any]]]:
        ds, bs = self.config.seeds.data, self.config.seeds.batch
        out: List[Tuple[str, List[Any]]] = [("data_seed", list(ds))] if len(ds) > 1 else []
        if bs and not (self.config.budget and self.config.budget.batch_size):
            raise ConfigError("seeds.batch: batch seeds need budget.batch_size (full-batch training "
                              "uses no batch seed)")
        if bs and len(bs) > 1:
            out.append(("batch_seed", list(bs)))
        return out

    def widths(self, target_name: str, d: int) -> List[int]:
        w = self.config.task_params.get("widths")
        if isinstance(w, dict):
            w = w.get(target_name)
        w = list(w) if w else [d, 1]
        if w[0] != d:
            raise ValueError(f"widths {w} start with {w[0]} but target {target_name!r} has d = {d}")
        return w

    def data(self, target, data_seed: int) -> Dict[str, torch.Tensor]:
        tp = self.config.task_params
        return make_data(target, data_seed, int(tp.get("n_train", 1000)), int(tp.get("n_test", 2000)),
                         int(tp.get("n_val", 0)), str(tp.get("layout", "separate")))

    def run_cell(self, cell: Cell, seed: int) -> Dict[str, Any]:
        cfg, tp = self.config, self.config.task_params
        torch.set_num_threads(int(tp.get("threads", 1)))
        spec = next(m for m in cfg.methods if m.key == cell.method)
        target = get("target", cell.target)()
        fac = dict(cell.factors)
        data_seed = int(fac.get("data_seed", cfg.seeds.data[0]))
        data = self.data(target, data_seed)
        widths = self.widths(cell.target, target.d)
        init = str(tp.get("init", "generator"))
        if init == "global":
            torch.manual_seed(int(seed))
            model = build_method(spec.name, widths, spec.params)
        else:
            # models without reset_parameters(generator) (MLP, external KANs) are built under a
            # forked global RNG seeded with the init seed: deterministic, no leak to other jobs
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed))
                model = build_method(spec.name, widths, spec.params)
            if not hasattr(model, "reset_parameters"):
                init = "none"
        b, s = cfg.budget, cfg.stop
        batch_seed = (int(fac.get("batch_seed", cfg.seeds.batch[0])) if cfg.seeds.batch else seed) \
            if b.batch_size else None
        rec = train(model, data, seed=seed, init=init, optimizer=b.optimizer, lr=b.lr,
                    steps=b.steps, extend_to=b.extend_to, check_every=b.check_every, tols=s.tols,
                    stop_metric=s.metric, stop_tol=s.tol, legacy_stop_on_test=s.legacy_stop_on_test,
                    checkpoints=b.checkpoints, report_point=str(tp.get("report_point", "checkpoint")),
                    batch_size=b.batch_size, batch_seed=batch_seed, time_s=b.time_s)
        metrics = {m: float(get("metric", m)(model, data)) for m in cfg.metrics}
        timing = {"seconds": rec.pop("seconds", None)}
        if "s_per_epoch" in rec:
            timing["s_per_epoch"] = rec.pop("s_per_epoch")
        out = {"metrics": metrics, "timing": timing, "train": rec, "data_seed": data_seed,
               "widths": widths, "n_params": n_params(model, data)}
        if batch_seed is not None:
            out["batch_seed"] = int(batch_seed)
        return out
