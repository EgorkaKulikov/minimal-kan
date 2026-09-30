#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Диагностика: достигает ли обучение (E1) потолка базиса (E0)?

Независимые валидационные тесты. Обнаружено в прогоне V2: на цели `exp1d` согласованное семейство
H_{3,3} при обучении даёт ~7.7e-2, тогда как E0 (прямое НК) в заметках
реализации (§5.4) даёт 3.9e-15 — расхождение 13 порядков.

Если это подтверждается, то механизм «согласование базиса -> выигрыш»
НЕ ПРОЯВЛЯЕТСЯ в обучении для H, и вывод в пользу гипотезы H, основанный
на обучении, для этого семейства НЕ ОБОСНОВАН (риск R-A3 / решение).

Печатает по каждой согласованной паре: E0 (НК), E1 (обучение, 3 seed),
отношение E1/E0 и диагностику (cond матрицы плана, финальный train loss).
"""
import numpy as np
import torch

import conftest  # noqa: F401
import tp_common as C
from lsq_fit import lsq_fit_edge
from kan_model import MinimalSplineKAN
from minimal_spline_basis import BasisConfig, MinimalSplineBasis
from targets import get_target
from training import TrainConfig, make_dataset, train_model

N = 10
SEEDS = (1, 2, 3)
CASES = [
    ("poly1d", "B", None),
    ("harm1d", "T", 4.0),
    ("harm1d_full", "T", 4.0),
    ("exp1d", "H", 3.0),
    ("exp1d_full", "H", 3.0),
]


def cfg_of(fam, hint):
    if fam == "B":
        return C.cfg_B(N)
    if fam == "T":
        return BasisConfig("T", n=N, a=-1.0, b=1.0, gamma=hint)
    return BasisConfig("H", n=N, a=-1.0, b=1.0, p=hint, q=hint)


print(f"{'target x fam':>22s} {'E0 (НК)':>12s} {'E1 min':>12s} "
      f"{'E1 avg':>12s} {'E1/E0':>12s} {'cond(A)':>11s} {'|c*|max':>10s}")
for tname, fam, hint in CASES:
    tgt = get_target(tname)
    cfg = cfg_of(fam, hint)
    b = MinimalSplineBasis(cfg)

    # --- E0: прямое НК на том же отрезке ---
    f = lambda u: tgt(((u + 1.0) / 2.0).unsqueeze(-1))
    e0 = lsq_fit_edge(cfg, f, basis=b)

    # --- E1: обучение по общему харнессу ---
    for epochs, lr in ((2000, 2e-2),):
        tcfg = TrainConfig(epochs=epochs, lr=lr, n_train=1000, n_test=2000,
                           log_every=0)
        data = make_dataset(tgt, tcfg)
        rs = []
        for sd in SEEDS:
            m = MinimalSplineKAN([1, 1], cfg, use_base=False)
            rs.append(train_model(m, data, tcfg, init_seed=sd).rmse_test)
        print(f"{tname + ' x ' + fam:>22s} {e0.rmse:12.4e} {min(rs):12.4e} "
              f"{sum(rs)/len(rs):12.4e} {min(rs)/max(e0.rmse, 1e-300):12.3e} "
              f"{e0.cond:11.3e} {float(e0.coef.abs().max()):10.3e}")

# ---- Проверка: помогают ли больше эпох / другой lr / LBFGS? ----
print("\nexp1d x H(3,3): зависимость от протокола оптимизации")
tgt = get_target("exp1d")
cfg = cfg_of("H", 3.0)
for opt, epochs, lr in (("adam", 2000, 2e-2), ("adam", 20000, 2e-2),
                        ("adam", 20000, 1e-1), ("adam", 20000, 5e-1),
                        ("lbfgs", 300, 1.0)):
    tcfg = TrainConfig(epochs=epochs, lr=lr, optimizer=opt, n_train=1000,
                       n_test=2000, log_every=0)
    data = make_dataset(tgt, tcfg)
    m = MinimalSplineKAN([1, 1], cfg, use_base=False)
    r = train_model(m, data, tcfg, init_seed=1)
    print(f"  {opt:>6s} epochs={epochs:>6d} lr={lr:<5g} -> "
          f"rmse={r.rmse_test:.4e}  t={r.seconds:.1f}s")

# ---- Диагностика причины: масштаб оптимальных коэффициентов ----
print("\nМасштаб оптимальных коэффициентов (E0) vs инициализация sigma_c=0.1")
for tname, fam, hint in CASES:
    tgt = get_target(tname)
    cfg = cfg_of(fam, hint)
    f = lambda u: tgt(((u + 1.0) / 2.0).unsqueeze(-1))
    e0 = lsq_fit_edge(cfg, f, basis=MinimalSplineBasis(cfg))
    c = e0.coef.numpy()
    print(f"  {tname:>14s} x {fam}: |c*|max={np.abs(c).max():10.3e}  "
          f"std={c.std():10.3e}  (init std = 0.1) -> отношение "
          f"{np.abs(c).max()/0.1:8.1f}x")
