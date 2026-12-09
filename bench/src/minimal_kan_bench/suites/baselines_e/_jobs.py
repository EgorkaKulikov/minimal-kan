"""One T-ML-10 job: parameter matching, model under torch.manual_seed(seed), Adam lr 1e-2, full batch.

Two reporting rules, as the two stored parts were produced:
  * ``pilot`` (former train.run_job at commit afa269c): RMSE_train / RMSE_val of the state after exactly
    k epochs at each checkpoint k; divergence = non-finite loss or RMSE_train at the last checkpoint
    > 10 x initial.  The loop is this file's ``_train_state_at``.
  * ``n5`` (former train.run_job at commit a9be61b, report point = minimal training loss): the slices
    "best up to k" of ``minimal_kan_bench.training.train(report_point="every_step")``, which reproduces
    that loop; secondary fields rmse_*_final, best_epoch_k.
Validation and test data never select the reported state.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict

import torch

from . import _models as M


def _rmse(model, x, y) -> float:
    with torch.no_grad():
        return float(torch.sqrt(torch.mean((model(x) - y) ** 2)))


def _train_state_at(model, data, marks, lr) -> Dict[str, Any]:
    xt, yt = data["x_tr"], data["y_tr"]
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    rec: Dict[str, Any] = {"rmse_train_0": _rmse(model, xt, yt)}
    t0 = time.perf_counter()
    nonfinite_at, done = None, 0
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
    wall = time.perf_counter() - t0
    last = rec.get(f"rmse_train_{marks[-1]}", float("nan"))
    rec.update(epochs_done=done, wall_s=wall, s_per_epoch=wall / max(done, 1), nonfinite_at=nonfinite_at,
               diverged=bool(nonfinite_at is not None or not math.isfinite(last) or last > 10 * rec["rmse_train_0"]))
    return rec


def _train_best(model, data, marks, lr) -> Dict[str, Any]:
    from ...training import train
    d = {k: data[k] for k in ("x_tr", "y_tr", "x_val", "y_val")}      # select phase: no test data
    r = train(model, d, init="none", lr=lr, steps=marks[-1], checkpoints=marks, report_point="every_step")
    rec = {"rmse_train_0": r["rmse_train_0"]}
    for k in marks:
        rec[f"rmse_train_{k}"], rec[f"rmse_val_{k}"] = r[f"rmse_train_{k}"], r[f"rmse_val_{k}"]
        rec[f"best_epoch_{k}"] = r[f"best_epoch_{k}"]
    rec.update(rmse_train_final=r["rmse_train_final"], rmse_val_final=r["rmse_val_final"],
               report_point="min_train_loss", epochs_done=r["epochs_done"], wall_s=r["seconds"],
               s_per_epoch=r["s_per_epoch"], nonfinite_at=r["nonfinite_at"], diverged=r["diverged"])
    return rec


def run_job(job: Dict[str, Any], data_seed: int, threads: int = 1) -> Dict[str, Any]:
    """job: part, method, cfg, target, P, seed, epochs, lr[, rbf_layernorm] -> record of the former format
    (without the job keys); ``status`` ok | infeasible_P | excluded_lam_h.

    The job runs in float64 with ``threads`` intra-op threads; the process-wide torch default dtype and
    thread count are restored afterwards, so later jobs in the same worker are not affected."""
    old_dtype, old_threads = torch.get_default_dtype(), torch.get_num_threads()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(int(threads))
    try:
        return _run_job(job, data_seed)
    finally:
        torch.set_default_dtype(old_dtype)
        torch.set_num_threads(old_threads)


def _run_job(job: Dict[str, Any], data_seed: int) -> Dict[str, Any]:
    widths = M.ARCH[job["target"]]
    ln = bool(job.get("rbf_layernorm", False))
    m = M.match_params(job["method"], job["cfg"], widths, int(job["P"]), layernorm=ln)
    if m is None:
        return {"status": "infeasible_P"}
    size, p_act = m
    rec: Dict[str, Any] = {"size": size, "P_act": p_act}
    if job["method"] == "phi_hat":
        rec["lam_h"] = M.lam_abs(job["cfg"]) * 2.0 / size
        if rec["lam_h"] > 2 + 1e-12:
            rec["status"] = "excluded_lam_h"
            return rec
    data = M.make_data(job["target"], data_seed)
    torch.manual_seed(int(job["seed"]))
    model = M.build(job["method"], job["cfg"], widths, size, layernorm=ln)
    rec["P_model"] = M.n_trainable(model)
    if rec["P_model"] != p_act:
        raise ValueError(f"{job['method']}: actual parameter count {rec['P_model']} "
                         f"does not match planned count {p_act}")
    marks = sorted(int(k) for k in job["epochs"])
    loop = _train_state_at if job["part"] == "pilot" else _train_best
    rec.update(loop(model, data, marks, float(job["lr"])))
    rec["status"] = "ok"
    return rec
