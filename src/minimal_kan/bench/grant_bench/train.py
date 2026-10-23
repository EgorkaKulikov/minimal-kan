"""Data and the training loop of T-ML-10 (Adam, lr 1e-2, full batch, float64).

Data (one data_seed for all methods): x ~ U[-1, 1]^d; selection 800 train + 200 val,
refit on all 1000, test 2000.

Report point (amendment P-A, README-p5/p6, after the pilot: late Adam spikes): the state
with the minimal TRAINING loss over the run; the training loss is evaluated at every epoch
(full batch) and the snapshot is taken before the optimiser step, so test and validation
data never take part in choosing it. For each checkpoint epoch k the job records the
slice "best up to k": RMSE_train / RMSE_val (and RMSE_test at refit) of the state with the
minimal training loss over epochs <= k (keys rmse_*_{k}, epoch best_epoch_{k}). The state
after the last epoch is kept as rmse_*_final for the supplementary.
Divergence: a non-finite loss at any epoch, or the last-epoch RMSE_train > 10 x initial.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Sequence

import torch

from . import methods, targets10

DATA_SEED = 20260920


def make_data(name: str, data_seed: int = DATA_SEED) -> Dict[str, torch.Tensor]:
    d = targets10.dim(name)
    g = torch.Generator().manual_seed(data_seed)
    x = 2 * torch.rand(3000, d, generator=g, dtype=torch.float64) - 1
    y = targets10.target(name, x)
    return {"x_tr": x[:800], "y_tr": y[:800], "x_val": x[800:1000], "y_val": y[800:1000],
            "x_all": x[:1000], "y_all": y[:1000], "x_te": x[1000:], "y_te": y[1000:]}


def _rmse(model, x, y) -> float:
    with torch.no_grad():
        return float(torch.sqrt(torch.mean((model(x) - y) ** 2)))


class _Best:
    """Copy of the trainable parameters at the minimal training loss (buffers are fixed)."""

    def __init__(self, model):
        self.params = [p for p in model.parameters()]
        self.buf = [p.detach().clone() for p in self.params]
        self.loss, self.epoch = math.inf, 0

    def update(self, loss: float, epoch: int) -> None:
        self.loss, self.epoch = loss, epoch
        with torch.no_grad():
            for b, p in zip(self.buf, self.params):
                b.copy_(p)

    def evaluate(self, model, data, xt, yt, refit) -> Dict[str, float]:
        with torch.no_grad():
            cur = [p.detach().clone() for p in self.params]
            for b, p in zip(self.buf, self.params):
                p.copy_(b)
            out = {"train": _rmse(model, xt, yt),
                   "val": _rmse(model, data["x_val"], data["y_val"])}
            if refit:
                out["test"] = _rmse(model, data["x_te"], data["y_te"])
            for c, p in zip(cur, self.params):
                p.copy_(c)
        return out


def run_job(job: Dict) -> Dict:
    """job: method, cfg, target, P, seed, epochs (checkpoints, ascending), lr, phase.

    Optional: rbf_layernorm (default True), threads.
    """
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(int(job.get("threads", 1)))
    name, P = job["target"], job["P"]
    widths = targets10.ARCH[name]
    rec = dict(job)
    rbf_ln = bool(job.get("rbf_layernorm", True))
    m = methods.budget_size(job["method"], job["cfg"], widths, P, rbf_layernorm=rbf_ln)
    if m is None:
        rec.update(status="infeasible_P")
        return rec
    size, p_act = m
    rec.update(size=size, P_act=p_act)
    if job["method"] == "phi_hat":
        h = 2.0 / size
        rec["lam_h"] = methods.lam_abs(job["cfg"]) * h
        if rec["lam_h"] > 2 + 1e-12:
            rec.update(status="excluded_lam_h")
            return rec
    data = make_data(name)
    refit = job.get("phase") == "refit"
    xt, yt = (data["x_all"], data["y_all"]) if refit else (data["x_tr"], data["y_tr"])
    torch.manual_seed(int(job["seed"]))
    try:
        model = methods.build(job["method"], job["cfg"], widths, size, rbf_layernorm=rbf_ln)
    except Exception as e:  # recorded, never silently dropped
        rec.update(status="build_error", error=repr(e))
        return rec
    rec["P_model"] = methods.n_trainable(model)
    if hasattr(model, "init_info"):
        rec.update(model.init_info)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=job["lr"])
    marks = sorted(job["epochs"])
    rec["rmse_train_0"] = _rmse(model, xt, yt)
    t0 = time.perf_counter()
    nonfinite_at = None
    done = 0
    best = _Best(model)
    stop = False
    for ep in range(1, marks[-1] + 1):
        opt.zero_grad(set_to_none=True)
        loss = torch.mean((model(xt) - yt) ** 2)
        lv = float(loss.detach())
        if not math.isfinite(lv):
            nonfinite_at = ep
            break
        if lv < best.loss:  # state BEFORE the step of epoch ep (= after ep - 1 steps)
            best.update(lv, ep - 1)
            if refit and math.sqrt(lv) <= 1e-12:
                stop = True
        if stop:
            done = ep - 1
            break
        loss.backward()
        opt.step()
        done = ep
        if ep in marks:
            # the state after ep steps is a candidate of the slice "best up to ep" too
            with torch.no_grad():
                lp = float(torch.mean((model(xt) - yt) ** 2))
            if math.isfinite(lp) and lp < best.loss:
                best.update(lp, ep)
            ev = best.evaluate(model, data, xt, yt, refit)
            rec[f"rmse_train_{ep}"] = ev["train"]
            rec[f"rmse_val_{ep}"] = ev["val"]
            rec[f"best_epoch_{ep}"] = best.epoch
            if refit:
                rec[f"rmse_test_{ep}"] = ev["test"]
    wall = time.perf_counter() - t0
    # slices not reached (early stop or non-finite loss): best state found so far
    for k in marks:
        if f"rmse_train_{k}" not in rec and best.epoch < k:
            ev = best.evaluate(model, data, xt, yt, refit)
            rec[f"rmse_train_{k}"], rec[f"rmse_val_{k}"] = ev["train"], ev["val"]
            rec[f"best_epoch_{k}"] = best.epoch
            if refit:
                rec[f"rmse_test_{k}"] = ev["test"]
    rec["rmse_train_final"] = _rmse(model, xt, yt)
    rec["rmse_val_final"] = _rmse(model, data["x_val"], data["y_val"])
    if refit:
        rec["rmse_test_final"] = _rmse(model, data["x_te"], data["y_te"])
    rec["report_point"] = "min_train_loss"
    last = rec["rmse_train_final"]
    div = (nonfinite_at is not None or not math.isfinite(last)
           or last > 10 * rec["rmse_train_0"])
    rec.update(status="ok", epochs_done=done, wall_s=wall,
               s_per_epoch=wall / max(done, 1), nonfinite_at=nonfinite_at, diverged=bool(div))
    return rec
