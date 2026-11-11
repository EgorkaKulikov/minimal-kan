"""The single training loop of the experiment base.

``train(model, data, ...)`` covers the two loops the published experiments used, selected by
``report_point`` (both choose the reported state from TRAINING error only):

* ``"checkpoint"`` -- every ``check_every`` steps record the train / stop-metric RMSE; the reported
  state is the checkpoint with minimal training RMSE.  With ``init="generator"``,
  ``optimizer="adam"`` and full batch this is step-for-step the former
  ``experiments/paper-ml/common/gk_harness.train_tol`` (identical outputs, tests/bench_pkg).
* ``"every_step"`` -- the training loss is evaluated at every step (full batch) and the state
  BEFORE the optimiser step with the minimal loss is kept, plus the state after each checkpoint
  step (former ``minimal_kan.bench.grant_bench.train.run_job``).

Stop rule: training stops when the ``stop_metric`` RMSE <= ``stop_tol`` at a check.  The default
stop metric is ``"val"`` (needs ``x_val``); ``"test"`` is accepted only with
``legacy_stop_on_test=True`` (reproduction of published runs).  ``extend_to`` > ``steps``
continues after the cap (doubling check) and records tolerances first reached after it.
Divergence: non-finite loss / RMSE.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from .metrics import predict

__all__ = ["train", "TrainingError", "SPLIT_KEYS"]

SPLIT_KEYS = {"train": ("x_tr", "y_tr"), "val": ("x_val", "y_val"), "test": ("x_te", "y_te")}


class TrainingError(ValueError):
    pass


def _rmse(model, x: Tensor, y: Tensor) -> float:
    with torch.no_grad():
        return float(torch.sqrt(((predict(model, x, y) - y) ** 2).mean()))


def _loss(model, x: Tensor, y: Tensor) -> Tensor:
    return ((predict(model, x, y) - y) ** 2).mean()


def _snapshot(model) -> Dict[str, Tensor]:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _init(model, seed: Optional[int], init: str) -> None:
    if seed is None or init == "none":
        return
    if init == "generator":
        if not hasattr(model, "reset_parameters"):
            raise TrainingError("init='generator' needs model.reset_parameters(generator); "
                                "use init='global' (torch.manual_seed before building) instead")
        model.reset_parameters(torch.Generator().manual_seed(int(seed)))
    elif init != "global":
        raise TrainingError(f"init must be 'generator', 'global' or 'none', got {init!r}")


def train(model: torch.nn.Module, data: Dict[str, Tensor], *, seed: Optional[int] = None,
          init: str = "generator", optimizer: str = "adam", lr: float = 1e-2, steps: int = 20000,
          extend_to: Optional[int] = None, check_every: int = 50, tols: Sequence[float] = (),
          stop_metric: str = "val", stop_tol: Optional[float] = None,
          legacy_stop_on_test: bool = False, checkpoints: Sequence[int] = (),
          report_point: str = "checkpoint", batch_size: Optional[int] = None,
          batch_seed: Optional[int] = None, time_s: Optional[float] = None,
          curve_points: int = 40) -> Dict[str, object]:
    """Train ``model`` on ``data`` (dict with x_tr, y_tr[, x_val, y_val][, x_te, y_te]).

    Returns a record; on return the model holds the reported state.  Keys (checkpoint mode):
    seed, epochs_to, epochs_to_ext, stopped_at, cap, extend_to, diverged, seconds, report_point,
    best_epoch, rmse_{train,val,test} (reported state), rmse_*_final (last step), best_upto
    (reported state among checks <= k for every checkpoint k and the cap), rmse_stop_at_cap, curve.
    """
    if stop_metric not in SPLIT_KEYS:
        raise TrainingError(f"stop_metric must be one of {tuple(SPLIT_KEYS)}, got {stop_metric!r}")
    if stop_metric == "test" and not legacy_stop_on_test:
        raise TrainingError("stopping on TEST data is refused; pass legacy_stop_on_test=True only "
                            "to reproduce a published run")
    sx, sy = SPLIT_KEYS[stop_metric]
    if report_point == "checkpoint" and sx not in data:
        if stop_tol is not None or tols:
            raise TrainingError(f"stop_metric={stop_metric!r} needs data[{sx!r}]")
        stop_metric, (sx, sy) = "train", SPLIT_KEYS["train"]   # no stop rule: curve on train
    if report_point not in ("checkpoint", "every_step"):
        raise TrainingError(f"report_point must be 'checkpoint' or 'every_step', got {report_point!r}")
    _init(model, seed, init)
    x_tr, y_tr = data["x_tr"], data["y_tr"]
    params = [p for p in model.parameters() if p.requires_grad]
    if optimizer == "adam":
        opt = torch.optim.Adam(params, lr=lr)
    elif optimizer == "lbfgs":
        opt = torch.optim.LBFGS(params, lr=lr, line_search_fn="strong_wolfe")
    else:
        raise TrainingError(f"optimizer must be 'adam' or 'lbfgs', got {optimizer!r}")
    if report_point == "every_step":
        return _train_every_step(model, data, opt, optimizer, seed, steps, checkpoints, stop_tol,
                                 stop_metric)
    gen = torch.Generator().manual_seed(int(batch_seed)) if batch_size else None
    cap = int(steps)
    last = int(extend_to) if (extend_to and extend_to > cap) else cap
    ep_to: Dict[str, Optional[int]] = {f"{t:g}": None for t in tols}
    ep_ext: Dict[str, Optional[int]] = {f"{t:g}": None for t in tols}
    curve: List[Tuple[int, float, float]] = []
    marks = sorted({int(k) for k in checkpoints} | {cap})
    best_upto: Dict[str, Optional[Dict[str, float]]] = {str(k): None for k in marks}
    has_te = "x_te" in data
    best = {"train": float("inf"), "stop": float("nan"), "test": float("nan"), "epoch": 0}
    best_state = _snapshot(model)
    diverged, stopped_at, rmse_cap = False, last, None
    t0 = time.perf_counter()
    for ep in range(1, last + 1):
        if optimizer == "lbfgs":
            def closure():
                opt.zero_grad(set_to_none=True)
                lo = _loss(model, x_tr, y_tr)
                lo.backward()
                return lo
            opt.step(closure)
        else:
            opt.zero_grad(set_to_none=True)
            if batch_size:
                idx = torch.randperm(x_tr.shape[0], generator=gen)
                for i in range(0, x_tr.shape[0], int(batch_size)):
                    j = idx[i:i + int(batch_size)]
                    opt.zero_grad(set_to_none=True)
                    _loss(model, x_tr[j], y_tr[j]).backward()
                    opt.step()
            else:
                _loss(model, x_tr, y_tr).backward()
                opt.step()
        if ep % check_every == 0 or ep == last:
            e_tr = _rmse(model, x_tr, y_tr)
            e_te = _rmse(model, data["x_te"], data["y_te"]) if has_te else float("nan")
            e = e_te if stop_metric == "test" else (e_tr if stop_metric == "train"
                                                     else _rmse(model, data[sx], data[sy]))
            if not (math.isfinite(e) and math.isfinite(e_tr)):
                diverged, stopped_at = True, ep
                break
            curve.append((ep, e, e_tr))
            if e_tr < best["train"]:
                best = {"train": e_tr, "stop": e, "test": e_te, "epoch": ep}
                best_state = _snapshot(model)
            for k in marks:
                if ep <= k:
                    row = {"rmse_train": best["train"]}
                    if has_te:
                        row["rmse_test"] = best["test"]
                    if stop_metric == "val":
                        row["rmse_val"] = best["stop"]
                    row["epoch"] = best["epoch"]
                    best_upto[str(k)] = row
            for t in tols:
                kk = f"{t:g}"
                if e <= t:
                    if ep <= cap and ep_to[kk] is None:
                        ep_to[kk] = ep
                    elif ep > cap and ep_to[kk] is None and ep_ext[kk] is None:
                        ep_ext[kk] = ep
            if ep == cap:
                rmse_cap = e
            if stop_tol is not None and e <= stop_tol:
                stopped_at = ep
                if rmse_cap is None:
                    rmse_cap = e
                break
            if time_s is not None and time.perf_counter() - t0 > time_s:
                stopped_at = ep
                break
    secs = time.perf_counter() - t0
    final = {s: _rmse(model, data[x], data[y]) for s, (x, y) in SPLIT_KEYS.items() if x in data}
    if best["epoch"] > 0:
        model.load_state_dict(best_state)
    rec: Dict[str, object] = {
        "seed": seed, "epochs_to": ep_to, "epochs_to_ext": ep_ext, "stopped_at": stopped_at,
        "cap": cap, "extend_to": extend_to, "diverged": diverged, "seconds": secs,
        "report_point": "min_train_rmse_checkpoint", "best_epoch": best["epoch"],
        "stop_metric": stop_metric, "best_upto": best_upto, "rmse_stop_at_cap": rmse_cap,
        "curve": curve[:: max(1, len(curve) // curve_points)]}
    for s, (x, y) in SPLIT_KEYS.items():
        if x in data:
            rec[f"rmse_{s}"] = _rmse(model, data[x], data[y])
            rec[f"rmse_{s}_final"] = final[s]
    return rec


def _train_every_step(model, data, opt, optimizer, seed, steps, checkpoints, stop_tol,
                      stop_metric) -> Dict[str, object]:
    """Report point = minimal training loss over every step (state before the step).

    Former ``grant_bench.train.run_job`` loop: at each step the full-batch training loss is
    evaluated; if it is below the best so far the current state (after ``ep - 1`` steps) is kept;
    at every checkpoint step k the state after k steps is also a candidate, and the slice
    "best up to k" is recorded (rmse_{train,val,test}_k, best_epoch_k).  ``stop_tol`` stops when
    sqrt(training loss) <= stop_tol (the refit rule).  Divergence: non-finite loss, or the final
    training RMSE > 10 x initial.
    """
    if optimizer != "adam":
        raise TrainingError("report_point='every_step' supports optimizer='adam' only")
    x_tr, y_tr = data["x_tr"], data["y_tr"]
    params = [p for p in model.parameters() if p.requires_grad]
    marks = sorted({int(k) for k in checkpoints} | {int(steps)})
    rec: Dict[str, object] = {"seed": seed, "report_point": "min_train_loss",
                              "rmse_train_0": _rmse(model, x_tr, y_tr)}
    buf = [p.detach().clone() for p in params]
    best_loss, best_epoch = math.inf, 0

    def keep(loss: float, epoch: int) -> None:
        nonlocal best_loss, best_epoch
        best_loss, best_epoch = loss, epoch
        with torch.no_grad():
            for b, p in zip(buf, params):
                b.copy_(p)

    def evaluate() -> Dict[str, float]:
        with torch.no_grad():
            cur = [p.detach().clone() for p in params]
            for b, p in zip(buf, params):
                p.copy_(b)
            out = {s: _rmse(model, data[x], data[y]) for s, (x, y) in SPLIT_KEYS.items() if x in data}
            for c, p in zip(cur, params):
                p.copy_(c)
        return out

    def record(k: int) -> None:
        for s, v in evaluate().items():
            rec[f"rmse_{s}_{k}"] = v
        rec[f"best_epoch_{k}"] = best_epoch

    t0 = time.perf_counter()
    nonfinite_at, done, stop = None, 0, False
    for ep in range(1, marks[-1] + 1):
        opt.zero_grad(set_to_none=True)
        loss = _loss(model, x_tr, y_tr)
        lv = float(loss.detach())
        if not math.isfinite(lv):
            nonfinite_at = ep
            break
        if lv < best_loss:
            keep(lv, ep - 1)
            if stop_tol is not None and math.sqrt(lv) <= stop_tol:
                stop = True
        if stop:
            done = ep - 1
            break
        loss.backward()
        opt.step()
        done = ep
        if ep in marks:
            with torch.no_grad():
                lp = float(_loss(model, x_tr, y_tr))
            if math.isfinite(lp) and lp < best_loss:
                keep(lp, ep)
            record(ep)
    wall = time.perf_counter() - t0
    for k in marks:
        if f"rmse_train_{k}" not in rec and best_epoch < k:
            record(k)
    for s, (x, y) in SPLIT_KEYS.items():
        if x in data:
            rec[f"rmse_{s}_final"] = _rmse(model, data[x], data[y])
    last = rec["rmse_train_final"]
    rec.update(epochs_done=done, seconds=wall, s_per_epoch=wall / max(done, 1),
               nonfinite_at=nonfinite_at, best_epoch=best_epoch,
               diverged=bool(nonfinite_at is not None or not math.isfinite(last)
                             or last > 10 * rec["rmse_train_0"]))
    with torch.no_grad():
        for b, p in zip(buf, params):
            p.copy_(b)
    for s, (x, y) in SPLIT_KEYS.items():
        if x in data:
            rec[f"rmse_{s}"] = _rmse(model, data[x], data[y])
    return rec
