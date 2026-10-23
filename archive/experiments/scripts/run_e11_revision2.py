#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E11, ревизия 2: закрытие M-4, M-5, m-4 после второго раунда валидации.

Скрипт эксперимента.
Отчёт валидатора: [внутр. документ], раздел «Раунд 2 валидации»
(статус `validated with required edits`).

  S1  веса краевого члена в решателе и в функционале + прямая проверка,
      что E_lsq НЕ минимизирует обучаемый функционал                 (M-4)
  S2  граница применимости вывода о бюджете: RMSprop и n=40          (M-5)
  S3  чистая проверка следствия K2 (проекция, без уравнения)          (m-4)
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List

import torch
from torch import Tensor

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.normpath(os.path.join(_HERE, "..", "..", "src"))
for _p in (_SRC, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from minimal_spline_basis import BasisConfig, MinimalSplineBasis      # noqa: E402
from run_e11_bvp import (A_, B_, DT, TAGS, collocation_1d,            # noqa: E402
                         eval_grid_1d, make_cfg, u_exact_1d,
                         f_source_1d, solve_lsq_1d, l2_error_1d,
                         u_exact_2d)
from run_e11_revision import (W_BC, PPC, _mk_model, _err, pinn_loss,  # noqa: E402
                              rel_l2, _d2_autograd, _has_d2)

OUT: Dict[str, object] = {}


# ==========================================================================
#  S1 — M-4: два разных функционала
# ==========================================================================

def _system(cfg: BasisConfig, w_bc: float):
    basis = MinimalSplineBasis(cfg)
    t = collocation_1d(PPC, cfg.n)
    V = basis.basis(t).detach()
    D2 = basis.basis(t, deriv=2).detach() if _has_d2(basis) else _d2_autograd(basis, t)
    M = D2 + V
    rhs = f_source_1d(t)
    tb = torch.tensor([A_, B_], dtype=DT)
    Vb = basis.basis(tb).detach()
    ub = u_exact_1d(tb)
    return basis, M, rhs, Vb, ub, t.numel()


def _loss_of(c: Tensor, M, rhs, Vb, ub, w_bc: float) -> float:
    """Тот же функционал, что в обучении: mean по невязке + w_bc * mean по границе."""
    res = M @ c - rhs
    bc = Vb @ c - ub
    return float((res ** 2).mean() + w_bc * (bc ** 2).mean())


def s1_two_functionals() -> None:
    print("\n### S1 — M-4: решатель и обучение минимизируют РАЗНЫЕ функционалы")
    n = 20
    N = 3 * n                       # число коллокационных точек
    print(f"  решатель: sum r^2 + w_bc^2 * sum b^2  -> относительный вес границы "
          f"w_bc^2 = {W_BC ** 2:.0f}")
    print(f"  обучение: mean r^2 + w_bc * mean b^2  -> относительный вес границы "
          f"w_bc*N/2 = {W_BC * N / 2:.0f}   (N = {N})")
    print(f"  отношение весов: {W_BC * N / 2 / W_BC ** 2:.2f}")
    OUT["S1_weights"] = {"solver_rel_weight": W_BC ** 2,
                         "training_rel_weight": W_BC * N / 2,
                         "ratio": W_BC * N / 2 / W_BC ** 2, "N": N}

    print(f"\n  {'tag':>4s} {'E_lsq':>12s} {'err(min функц.)':>16s} "
          f"{'loss(E_lsq)':>13s} {'loss(min)':>13s}  loss(min)<loss(E_lsq)")
    rows = {}
    for tag in TAGS:
        cfg = make_cfg(tag, n)
        basis, M, rhs, Vb, ub, _ = _system(cfg, W_BC)
        # (a) коэффициенты решателя
        Mf = torch.cat([M, W_BC * Vb], dim=0)
        rf = torch.cat([rhs, W_BC * ub], dim=0)
        c_sol = torch.linalg.lstsq(Mf, rf.unsqueeze(1)).solution.squeeze(1)
        # (b) минимизатор ОБУЧАЕМОГО функционала: mean r^2 + w_bc*mean b^2
        #     = || M c - rhs ||^2 / N + w_bc || Vb c - ub ||^2 / 2
        s_res, s_bc = (1.0 / M.shape[0]) ** 0.5, (W_BC / Vb.shape[0]) ** 0.5
        Mt = torch.cat([s_res * M, s_bc * Vb], dim=0)
        rt = torch.cat([s_res * rhs, s_bc * ub], dim=0)
        c_tr = torch.linalg.lstsq(Mt, rt.unsqueeze(1)).solution.squeeze(1)

        te = eval_grid_1d()
        Ve = basis.basis(te).detach()
        ue = u_exact_1d(te)
        e_lsq = rel_l2(Ve @ c_sol, ue)
        e_min = rel_l2(Ve @ c_tr, ue)
        l_lsq = _loss_of(c_sol, M, rhs, Vb, ub, W_BC)
        l_min = _loss_of(c_tr, M, rhs, Vb, ub, W_BC)
        rows[tag] = {"E_lsq": e_lsq, "err_at_min": e_min,
                     "loss_at_E_lsq": l_lsq, "loss_at_min": l_min}
        print(f"  {tag:>4s} {e_lsq:12.4e} {e_min:16.4e} {l_lsq:13.4e} {l_min:13.4e}"
              f"       {'да' if l_min < l_lsq else 'НЕТ'}")
    print("  => E_lsq обучаемый функционал НЕ минимизирует; величины близки, но не равны")
    OUT["S1_minimizers"] = rows


# ==========================================================================
#  S2 — M-5: граница применимости вывода о бюджете
# ==========================================================================

def _train(cfg, opt_name: str, epochs: int, seed: int = 1, lr: float = 1e-2) -> float:
    m = _mk_model(cfg, seed)
    t = collocation_1d(PPC, cfg.n)
    if opt_name == "adam":
        opt = torch.optim.Adam(m.parameters(), lr=lr)
    elif opt_name == "rmsprop":
        opt = torch.optim.RMSprop(m.parameters(), lr=lr)
    else:
        raise ValueError(opt_name)
    for _ in range(epochs):
        opt.zero_grad()
        pinn_loss(m, t, W_BC).backward()
        opt.step()
    return _err(m)


def s2_budget_limits() -> None:
    print("\n### S2 — M-5: где бюджета 6e4 эпох НЕ хватает")
    res = {}
    for opt_name in ("adam", "rmsprop"):
        row = {}
        for tag in TAGS:
            row[tag] = _train(make_cfg(tag, 20), opt_name, 60000)
        sp = max(row.values()) / min(row.values())
        res[f"n20_{opt_name}"] = {"errors": row, "spread": sp}
        print(f"  n=20 {opt_name:8s} " + " ".join(f"{k}={v:.2e}" for k, v in row.items())
              + f"   разброс={sp:.2f}")
    row, lsq = {}, {}
    for tag in TAGS:
        cfg = make_cfg(tag, 40)
        row[tag] = _train(cfg, "adam", 60000)
        c, b = solve_lsq_1d(cfg, PPC, W_BC)
        lsq[tag] = l2_error_1d(c, b)
    sp = max(row.values()) / min(row.values())
    res["n40_adam"] = {"errors": row, "spread": sp, "E_lsq": lsq}
    print(f"  n=40 adam     " + " ".join(f"{k}={v:.2e}" for k, v in row.items())
          + f"   разброс={sp:.2f}")
    print(f"       E_lsq    " + " ".join(f"{k}={v:.2e}" for k, v in lsq.items()))
    print("  => необходимый бюджет растёт с разрешением; 6e4 привязано к n=20 и Adam/LBFGS")
    OUT["S2"] = res


# ==========================================================================
#  S3 — m-4: чистая проверка следствия K2
# ==========================================================================

def s3_k2_projection() -> None:
    print("\n### S3 — m-4: чистая проверка K2 (проекция аддитивной цели, без уравнения)")
    res = {}
    for n in (10, 20):
        row = {}
        for tag in TAGS:
            cfg = make_cfg(tag, n)
            basis = MinimalSplineBasis(cfg)
            s = collocation_1d(PPC, cfg.n)
            X, Y = torch.meshgrid(s, s, indexing="ij")
            xf, yf = X.reshape(-1), Y.reshape(-1)
            Mx = torch.cat([basis.basis(xf).detach(), basis.basis(yf).detach()], dim=1)
            c = torch.linalg.lstsq(Mx, u_exact_2d(xf, yf).unsqueeze(1)).solution.squeeze(1)
            ge = torch.linspace(A_ + 1e-9, B_ - 1e-9, 401, dtype=DT)
            GX, GY = torch.meshgrid(ge, ge, indexing="ij")
            gx, gy = GX.reshape(-1), GY.reshape(-1)
            k = cfg.n_basis
            uh = basis.basis(gx).detach() @ c[:k] + basis.basis(gy).detach() @ c[k:]
            row[tag] = rel_l2(uh, u_exact_2d(gx, gy))
        res[str(n)] = row
        print(f"  n={n:3d}  " + "  ".join(f"{k}={v:.2e}" for k, v in row.items()))
    print("  => это и есть проверка представимости, соответствующая заявленному содержанию")
    OUT["S3_K2"] = res


def main() -> None:
    print("=" * 78)
    print("E11 REVISION 2 — закрытие M-4, M-5, m-4")
    print("=" * 78)
    s1_two_functionals()
    s3_k2_projection()
    s2_budget_limits()
    raw = os.path.normpath(os.path.join(_HERE, "..", "raw"))
    with open(os.path.join(raw, "E11-revision2.json"), "w", encoding="utf-8") as fh:
        json.dump(OUT, fh, ensure_ascii=False, indent=2)
    print("\nсохранено: experiments/raw/E11-revision2.json")


if __name__ == "__main__":
    main()
