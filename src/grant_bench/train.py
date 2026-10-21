"""Data and the training loop of T-ML-10 (Adam, lr 1e-2, full batch, float64).

Data (one data_seed for all methods): x ~ U[-1, 1]^d; selection 800 train + 200 val,
refit on all 1000, test 2000. A job records RMSE_train / RMSE_val at the checkpoint
epochs (the state after exactly that many epochs, not the best so far).
Divergence: a non-finite loss at any epoch, or final RMSE_train > 10 x initial.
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


def run_job(job: Dict) -> Dict:
    """job: method, cfg, target, P, seed, epochs (checkpoints, ascending), lr, phase."""
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(int(job.get("threads", 1)))
    name, P = job["target"], job["P"]
    widths = targets10.ARCH[name]
    rec = dict(job)
    m = methods.budget_size(job["method"], job["cfg"], widths, P)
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
        model = methods.build(job["method"], job["cfg"], widths, size)
    except Exception as e:  # recorded, never silently dropped
        rec.update(status="build_error", error=repr(e))
        return rec
    rec["P_model"] = methods.n_trainable(model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=job["lr"])
    marks = sorted(job["epochs"])
    rec["rmse_train_0"] = _rmse(model, xt, yt)
    t0 = time.perf_counter()
    nonfinite_at = None
    done = 0
    for ep in range(1, marks[-1] + 1):
        opt.zero_grad(set_to_none=True)
        loss = torch.mean((model(xt) - yt) ** 2)
        if not math.isfinite(float(loss.detach())):
            nonfinite_at = ep
            break
        loss.backward()
        opt.step()
        done = ep
        if ep in marks:
            rec[f"rmse_train_{ep}"] = _rmse(model, xt, yt)
            rec[f"rmse_val_{ep}"] = _rmse(model, data["x_val"], data["y_val"])
            if refit:
                rec[f"rmse_test_{ep}"] = _rmse(model, data["x_te"], data["y_te"])
            if refit and rec[f"rmse_train_{ep}"] <= 1e-12:
                break
    wall = time.perf_counter() - t0
    last = rec.get(f"rmse_train_{marks[-1]}", float("nan"))
    div = (nonfinite_at is not None or not math.isfinite(last)
           or last > 10 * rec["rmse_train_0"])
    rec.update(status="ok", epochs_done=done, wall_s=wall,
               s_per_epoch=wall / max(done, 1), nonfinite_at=nonfinite_at, diverged=bool(div))
    return rec
