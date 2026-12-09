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


def _check_args(data, stop_metric: str, stop_tol, tols, legacy_stop_on_test: bool,
                report_point: str) -> Tuple[str, str, str]:
    """Validated (stop_metric, x key, y key); without a stop split and no stop rule the curve is on train."""
    if stop_metric not in SPLIT_KEYS:
        raise TrainingError(f"stop_metric must be one of {tuple(SPLIT_KEYS)}, got {stop_metric!r}")
    if stop_metric == "test" and not legacy_stop_on_test:
        raise TrainingError("stopping on TEST data is refused; pass legacy_stop_on_test=True only "
                            "to reproduce a published run")
    sx, sy = SPLIT_KEYS[stop_metric]
    if sx not in data or sy not in data:
        if stop_tol is not None or tols:
            raise TrainingError(f"stop_metric={stop_metric!r} needs data[{sx!r}] and data[{sy!r}]")
        stop_metric, (sx, sy) = "train", SPLIT_KEYS["train"]   # no stop rule: curve on train
    if report_point not in ("checkpoint", "every_step"):
        raise TrainingError(f"report_point must be 'checkpoint' or 'every_step', got {report_point!r}")
    return stop_metric, sx, sy


def _optimizer(params, optimizer: str, lr: float):
    if optimizer == "adam":
        return torch.optim.Adam(params, lr=lr)
    if optimizer == "lbfgs":
        return torch.optim.LBFGS(params, lr=lr, line_search_fn="strong_wolfe")
    raise TrainingError(f"optimizer must be 'adam' or 'lbfgs', got {optimizer!r}")


def _epoch(model, opt, optimizer: str, x_tr: Tensor, y_tr: Tensor, batch_size: Optional[int],
           gen: Optional[torch.Generator]) -> None:
    """One epoch: an LBFGS step, one full-batch Adam step, or one pass of Adam over shuffled mini-batches."""
    if optimizer == "lbfgs":
        def closure():
            opt.zero_grad(set_to_none=True)
            lo = _loss(model, x_tr, y_tr)
            lo.backward()
            return lo
        opt.step(closure)
        return
    opt.zero_grad(set_to_none=True)
    if not batch_size:
        _loss(model, x_tr, y_tr).backward()
        opt.step()
        return
    idx = torch.randperm(x_tr.shape[0], generator=gen)
    for i in range(0, x_tr.shape[0], int(batch_size)):
        j = idx[i:i + int(batch_size)]
        opt.zero_grad(set_to_none=True)
        _loss(model, x_tr[j], y_tr[j]).backward()
        opt.step()


class _Checks:
    """State of the checkpoint loop: curve, best (minimal training RMSE) state, best-up-to slices,
    first epochs of the tolerances, RMSE at the cap."""

    def __init__(self, model, data, stop_metric, sx, sy, cap, tols, checkpoints) -> None:
        self.model, self.data, self.stop_metric, self.sx, self.sy = model, data, stop_metric, sx, sy
        self.cap, self.tols = cap, tols
        self.ep_to: Dict[str, Optional[int]] = {f"{t:g}": None for t in tols}
        self.ep_ext: Dict[str, Optional[int]] = {f"{t:g}": None for t in tols}
        self.curve: List[Tuple[int, float, float]] = []
        self.marks = sorted({int(k) for k in checkpoints} | {cap})
        self.best_upto: Dict[str, Optional[Dict[str, float]]] = {str(k): None for k in self.marks}
        self.has_te = "x_te" in data
        self.best = {"train": float("inf"), "stop": float("nan"), "test": float("nan"), "epoch": 0}
        self.best_state = _snapshot(model)
        self.rmse_cap: Optional[float] = None

    def measure(self, ep: int) -> Optional[float]:
        """Evaluate at epoch ``ep``; returns the stop-metric RMSE, or None if training diverged."""
        m, d = self.model, self.data
        e_tr = _rmse(m, d["x_tr"], d["y_tr"])
        e_te = _rmse(m, d["x_te"], d["y_te"]) if self.has_te else float("nan")
        e = e_te if self.stop_metric == "test" else (e_tr if self.stop_metric == "train"
                                                      else _rmse(m, d[self.sx], d[self.sy]))
        if not (math.isfinite(e) and math.isfinite(e_tr)):
            return None
        self.curve.append((ep, e, e_tr))
        if e_tr < self.best["train"]:
            self.best = {"train": e_tr, "stop": e, "test": e_te, "epoch": ep}
            self.best_state = _snapshot(m)
        self._slices(ep)
        self._tolerances(ep, e)
        if ep == self.cap:
            self.rmse_cap = e
        return e

    def _slices(self, ep: int) -> None:
        for k in self.marks:
            if ep <= k:
                row = {"rmse_train": self.best["train"]}
                if self.has_te:
                    row["rmse_test"] = self.best["test"]
                if self.stop_metric == "val":
                    row["rmse_val"] = self.best["stop"]
                row["epoch"] = self.best["epoch"]
                self.best_upto[str(k)] = row

    def _tolerances(self, ep: int, e: float) -> None:
        for t in self.tols:
            kk = f"{t:g}"
            if e <= t:
                if ep <= self.cap and self.ep_to[kk] is None:
                    self.ep_to[kk] = ep
                elif ep > self.cap and self.ep_to[kk] is None and self.ep_ext[kk] is None:
                    self.ep_ext[kk] = ep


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
    Checks happen every ``check_every`` epochs and also at the cap, at every checkpoint and at the
    last epoch, so ``rmse_stop_at_cap`` and ``best_upto`` describe exactly those epochs even when they
    are not multiples of ``check_every``. Every-step reporting supports full-batch Adam only;
    batch_size, extend_to, tols, time_s and checkpoints beyond steps are rejected in that mode.
    Mini-batch checkpoint reporting defaults the batch seed to seed if batch_seed is omitted;
    when both are None, the ambient RNG is used.
    """
    stop_metric, sx, sy = _check_args(data, stop_metric, stop_tol, tols, legacy_stop_on_test, report_point)
    if report_point == "every_step":
        if batch_size is not None or extend_to is not None or tols or time_s is not None:
            raise TrainingError("report_point='every_step' does not support batch_size, extend_to, "
                                "tols or time_s")
        if any(k > steps for k in checkpoints):
            raise TrainingError("report_point='every_step' checkpoints must not exceed steps")
    if optimizer == "lbfgs" and batch_size is not None:
        raise TrainingError("optimizer='lbfgs' does not support batch_size")
    if batch_size is not None and batch_size <= 0:
        raise TrainingError("batch_size must be positive")
    _init(model, seed, init)
    x_tr, y_tr = data["x_tr"], data["y_tr"]
    opt = _optimizer([p for p in model.parameters() if p.requires_grad], optimizer, lr)
    if report_point == "every_step":
        return _train_every_step(model, data, opt, optimizer, seed, steps, checkpoints, stop_tol,
                                 stop_metric)
    effective_seed = batch_seed if batch_seed is not None else seed
    gen = (torch.Generator().manual_seed(int(effective_seed))
           if batch_size and effective_seed is not None else None)
    cap = int(steps)
    last = int(extend_to) if (extend_to and extend_to > cap) else cap
    ck = _Checks(model, data, stop_metric, sx, sy, cap, tols, checkpoints)
    forced = set(ck.marks) | {last}
    diverged, stopped_at = False, last
    t0 = time.perf_counter()
    for ep in range(1, last + 1):
        _epoch(model, opt, optimizer, x_tr, y_tr, batch_size, gen)
        if ep % check_every and ep not in forced:
            continue
        e = ck.measure(ep)
        if e is None:
            diverged, stopped_at = True, ep
            break
        if stop_tol is not None and e <= stop_tol:
            stopped_at = ep
            if ck.rmse_cap is None:
                ck.rmse_cap = e
            break
        if time_s is not None and time.perf_counter() - t0 > time_s:
            stopped_at = ep
            break
    secs = time.perf_counter() - t0
    final = {s: _rmse(model, data[x], data[y]) for s, (x, y) in SPLIT_KEYS.items() if x in data}
    if ck.best["epoch"] > 0:
        model.load_state_dict(ck.best_state)
    rec: Dict[str, object] = {
        "seed": seed, "epochs_to": ck.ep_to, "epochs_to_ext": ck.ep_ext, "stopped_at": stopped_at,
        "cap": cap, "extend_to": extend_to, "diverged": diverged, "seconds": secs,
        "report_point": "min_train_rmse_checkpoint", "best_epoch": ck.best["epoch"],
        "stop_metric": stop_metric, "best_upto": ck.best_upto, "rmse_stop_at_cap": ck.rmse_cap,
        "curve": ck.curve[:: max(1, len(ck.curve) // curve_points)]}
    for s, (x, y) in SPLIT_KEYS.items():
        if x in data:
            rec[f"rmse_{s}"] = _rmse(model, data[x], data[y])
            rec[f"rmse_{s}_final"] = final[s]
    return rec


class _BestBuffer:
    """Parameters of the minimal-training-loss state (every-step mode) and evaluation at that state."""

    def __init__(self, model, data, params) -> None:
        self.model, self.data, self.params = model, data, params
        self.buf = [p.detach().clone() for p in params]
        self.loss, self.epoch = math.inf, 0

    def keep(self, loss: float, epoch: int) -> None:
        self.loss, self.epoch = loss, epoch
        with torch.no_grad():
            for b, p in zip(self.buf, self.params):
                b.copy_(p)

    def evaluate(self) -> Dict[str, float]:
        with torch.no_grad():
            cur = [p.detach().clone() for p in self.params]
            for b, p in zip(self.buf, self.params):
                p.copy_(b)
            out = {s: _rmse(self.model, self.data[x], self.data[y])
                   for s, (x, y) in SPLIT_KEYS.items() if x in self.data}
            for c, p in zip(cur, self.params):
                p.copy_(c)
        return out

    def record(self, rec: Dict[str, object], k: int) -> None:
        for s, v in self.evaluate().items():
            rec[f"rmse_{s}_{k}"] = v
        rec[f"best_epoch_{k}"] = self.epoch

    def restore(self) -> None:
        with torch.no_grad():
            for b, p in zip(self.buf, self.params):
                p.copy_(b)


def _every_step_loop(model, opt, x_tr, y_tr, best: _BestBuffer, rec, marks, stop_tol, stop_metric):
    """The every-step loop; returns (epochs done, epoch of a non-finite loss or None)."""
    nonfinite_at, done = None, 0
    sx, sy = SPLIT_KEYS[stop_metric]
    for ep in range(1, marks[-1] + 1):
        opt.zero_grad(set_to_none=True)
        loss = _loss(model, x_tr, y_tr)
        lv = float(loss.detach())
        if not math.isfinite(lv):
            nonfinite_at = ep
            break
        if lv < best.loss:
            best.keep(lv, ep - 1)
        if stop_tol is not None:
            error = math.sqrt(lv) if stop_metric == "train" else _rmse(model, best.data[sx], best.data[sy])
            if not math.isfinite(error):
                nonfinite_at = ep
                break
            if error <= stop_tol:
                done = ep - 1
                break
        loss.backward()
        opt.step()
        done = ep
        if ep in marks:
            with torch.no_grad():
                lp = float(_loss(model, x_tr, y_tr))
            if math.isfinite(lp) and lp < best.loss:
                best.keep(lp, ep)
            best.record(rec, ep)
    return done, nonfinite_at


def _train_every_step(model, data, opt, optimizer, seed, steps, checkpoints, stop_tol,
                      stop_metric) -> Dict[str, object]:
    """Report point = minimal training loss over every step (state before the step).

    Loop: at each step the full-batch training loss is
    evaluated; if it is below the best so far the current state (after ``ep - 1`` steps) is kept;
    at every checkpoint step k the state after k steps is also a candidate, and the slice
    "best up to k" is recorded (rmse_{train,val,test}_k, best_epoch_k). ``stop_tol`` checks the
    requested stop split before each optimiser step, independently of the best-training-loss state.
    Set stop_metric="train" for the historical refit rule. Divergence: non-finite loss / stop RMSE,
    or the final training RMSE > 10 x initial.
    """
    if optimizer != "adam":
        raise TrainingError("report_point='every_step' supports optimizer='adam' only")
    x_tr, y_tr = data["x_tr"], data["y_tr"]
    params = [p for p in model.parameters() if p.requires_grad]
    marks = sorted({int(k) for k in checkpoints} | {int(steps)})
    rec: Dict[str, object] = {"seed": seed, "report_point": "min_train_loss",
                              "rmse_train_0": _rmse(model, x_tr, y_tr)}
    best = _BestBuffer(model, data, params)
    t0 = time.perf_counter()
    done, nonfinite_at = _every_step_loop(model, opt, x_tr, y_tr, best, rec, marks, stop_tol, stop_metric)
    wall = time.perf_counter() - t0
    for k in marks:
        if f"rmse_train_{k}" not in rec and best.epoch < k:
            best.record(rec, k)
    for s, (x, y) in SPLIT_KEYS.items():
        if x in data:
            rec[f"rmse_{s}_final"] = _rmse(model, data[x], data[y])
    last = rec["rmse_train_final"]
    rec.update(epochs_done=done, seconds=wall, s_per_epoch=wall / max(done, 1),
               nonfinite_at=nonfinite_at, best_epoch=best.epoch,
               diverged=bool(nonfinite_at is not None or not math.isfinite(last)
                             or last > 10 * rec["rmse_train_0"]))
    best.restore()
    for s, (x, y) in SPLIT_KEYS.items():
        if x in data:
            rec[f"rmse_{s}"] = _rmse(model, data[x], data[y])
    return rec
