"""Multivariate pieces of the group (former ``common_e56``): the L = 1 least-squares ceiling of a KAN [d, 1],
the KAN models of one variant and the former training loop of E5.

* ``joint_lsq_L1`` -- the output of a one-layer KAN is linear in all coefficients, so min_c ||f - Phi||_2 is a
  linear least-squares problem with the block design [W(x_1) | ... | W(x_d)] (gelsd on ``n_fit`` points of
  [-1, 1]^d drawn with ``seed_fit``, RMSE on ``n_eval`` independent points drawn with ``seed_eval``).  For
  additive targets it is the ceiling of the task ('exact-L1'), otherwise of the one-layer architecture
  ('arch-L1').
* ``make_kan`` -- minimal-spline KAN (``minimal_kan.nn.KAN``, coefficient init N(0, sigma^2) in edge order, no
  base term) or the cubic B-spline KAN of equal budget (``minimal_kan.baselines.bspline_kan``, G = n - 1).
* ``train_best`` -- full-batch Adam, data x ~ U[0, 1]^d from ``data_seed`` (train then test draw), inputs
  2x - 1; every ``check_every`` epochs (and at the last) the selection error is evaluated and the state with
  its minimum is reported.  Default: selection on a validation split (``n_val`` points drawn from the same
  generator AFTER the test draw, so train and test data are those of the published runs); the test RMSE is
  evaluated once, at the selected state.  ``legacy_stop_on_test=True`` = the former ``run_training``: the
  TEST RMSE is the selection error and its minimum is reported.  LEGACY: kept only to reproduce the published
  runs (config ``task_params.legacy_stop_on_test: true`` in multidim-ceiling, identity-cost-depth,
  structure-classes).
"""
from __future__ import annotations

import copy
import time
from typing import Any, Callable, Dict

import torch
from torch import Tensor

from minimal_kan import nn as N
from minimal_kan.baselines import bspline_kan

from ._fit import F64, generating


def grid_points(d: int, n_pts: int, seed: int) -> Tensor:
    gen = torch.Generator().manual_seed(int(seed))
    return 2.0 * torch.rand(n_pts, d, generator=gen, dtype=F64) - 1.0


def _design(design_1d: Callable[[Tensor], Tensor], x: Tensor) -> Tensor:
    return torch.cat([design_1d(x[:, p]) for p in range(x.shape[1])], dim=-1)


def joint_lsq_L1(design_1d: Callable[[Tensor], Tensor], target, n_fit: int = 20000, n_eval: int = 40000,
                 seed_fit: int = 4041, seed_eval: int = 9091) -> Dict[str, Any]:
    d = target.d
    with torch.no_grad():
        x_fit = grid_points(d, n_fit, seed_fit)
        A = _design(design_1d, x_fit)
        y = target((x_fit + 1.0) / 2.0)
        c = torch.linalg.lstsq(A, y.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
        try:
            cond = float(torch.linalg.cond(A))
        except (RuntimeError, ValueError):  # linalg failure -> cond = inf (diagnostic only)
            cond = float("inf")
        x_ev = grid_points(d, n_eval, seed_eval)
        resid = _design(design_1d, x_ev) @ c - target((x_ev + 1.0) / 2.0)
        rmse = float(torch.sqrt((resid ** 2).mean()))
        linf = float(resid.abs().max())
    kind = "exact-L1" if target.structure == "additive" else "arch-L1"
    return {"rmse": rmse, "linf": linf, "cond": cond, "n_params": int(A.shape[-1]), "kind": kind}


def make_kan(params: Dict[str, Any], widths, n: int, sigma_c: float = 0.1) -> torch.nn.Module:
    if params.get("family") == "cubic":
        return bspline_kan(list(widths), grid_size=n - 1, order=3, use_base=False, sigma_c=sigma_c)
    spec = N.EdgeSpec(generating(params), n=int(n), a=-1.0, b=1.0, param="coef")
    return N.KAN(list(widths), spec, base=None, init=N.InitConfig("coef", sigma_c), share_basis=True)


def train_best(model: torch.nn.Module, target, seed: int, *, data_seed: int, n_train: int, n_test: int,
               epochs: int, lr: float, check_every: int = 25, legacy_stop_on_test: bool = False,
               n_val: int | None = None) -> Dict[str, Any]:
    g = torch.Generator().manual_seed(int(data_seed))
    x_tr = torch.rand(n_train, target.d, generator=g, dtype=F64)
    x_te = torch.rand(n_test, target.d, generator=g, dtype=F64)
    if legacy_stop_on_test:
        x_sel = x_te
    else:
        x_sel = torch.rand(int(n_val if n_val is not None else max(1, n_train // 4)), target.d, generator=g,
                           dtype=F64)
    y_tr, y_te, y_sel = target(x_tr), target(x_te), target(x_sel)
    x_tr, x_te, x_sel = 2.0 * x_tr - 1.0, 2.0 * x_te - 1.0, 2.0 * x_sel - 1.0
    model.reset_parameters(torch.Generator().manual_seed(int(seed)))
    if hasattr(model, "reset_clip_stats"):
        model.reset_clip_stats()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_rmse, best_linf, best_ep, best_state = float("inf"), float("inf"), -1, None
    t0 = time.perf_counter()
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = ((model(x_tr).squeeze(-1) - y_tr) ** 2).mean()
        loss.backward()
        opt.step()
        if ep % check_every == 0 or ep == epochs - 1:
            with torch.no_grad():
                r = model(x_sel).squeeze(-1) - y_sel
                rm = float(torch.sqrt((r ** 2).mean()))
                if rm < best_rmse:
                    best_rmse, best_linf, best_ep = rm, float(r.abs().max()), ep
                    if not legacy_stop_on_test:
                        best_state = copy.deepcopy(model.state_dict())
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    out = {"rmse": best_rmse, "linf": best_linf, "best_epoch": best_ep, "n_params": int(n_params)}
    if not legacy_stop_on_test:
        if best_state is not None:
            model.load_state_dict(best_state)
        with torch.no_grad():
            r = model(x_te).squeeze(-1) - y_te
        out.update(rmse=float(torch.sqrt((r ** 2).mean())), linf=float(r.abs().max()), rmse_val=best_rmse,
                   select_on="validation")
    out["seconds"] = time.perf_counter() - t0
    return out
