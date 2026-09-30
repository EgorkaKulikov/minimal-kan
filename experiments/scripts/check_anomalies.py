#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Проверка двух аномалий, замеченных в прогонах E1/E2.

АНОМАЛИЯ 1. poly1d x B, n = 40: E1 = 7.78e-08 при потолке E0 = 8.68e-16.
АНОМАЛИЯ 2. mixed1d x B, n = 40: E1 = 1.08e-04 при потолке E0 = 6.85e-06,
            то есть ХУЖЕ, чем при n = 20 (5.51e-05) -- немонотонность по n.
АНОМАЛИЯ 3. cubic x poly1d, n = 10: E1/E0 = 5.7e+06 (внешний ориентир НЕ
            достигает собственного потолка, тогда как минимально-сплайновые
            конфигурации достигают своего с E1/E0 ~ 0.99).

Вопрос: это дефект базиса или НЕДОСТАТОЧНОСТЬ БЮДЖЕТА ОПТИМИЗАЦИИ?
Различающий признак: если при увеличении числа эпох ошибка идёт к потолку
E0, то дело в бюджете обучения, а не в аппроксимационной способности.

Это существенно для честности отчёта: без проверки клетку легко истолковать
как «базис хуже», хотя ограничение лежит в протоколе обучения (одинаковом
для всех, а потому не нарушающем однофакторность, но ограничивающем выводы).
"""
from __future__ import annotations

import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import edge_fn, normalized, safe_ratio       # noqa: E402
from baseline_kan import BSplineKAN                      # noqa: E402
from init_schemes import InitConfig                      # noqa: E402
from kan_model import MinimalSplineKAN                   # noqa: E402
from lsq_fit import lsq_fit_edge                         # noqa: E402
from minimal_spline_basis import BasisConfig             # noqa: E402
from training import TrainConfig, make_dataset, set_determinism, train_model  # noqa: E402

set_determinism(12345)
init = InitConfig(scheme="function", sigma=0.1)
SEEDS = (1, 2, 3)

print("=" * 96)
print("ПРОВЕРКА АНОМАЛИЙ: дефект базиса или недостаточность бюджета обучения?")
print("=" * 96)
print("Признак: рост числа эпох приближает E1 к потолку E0 => дело в бюджете.")
print()

for nm, fam, kw, n in [("poly1d", "B", {}, 40),
                       ("mixed1d", "B", {}, 40),
                       ("harm1d", "T", {"gamma": 4.0}, 40)]:
    tgt = normalized(nm)
    f = edge_fn(tgt)
    cfg = BasisConfig(fam, n, **kw)
    e0 = lsq_fit_edge(cfg, f).rmse
    print(f"  {nm} x {fam} n={n}   потолок E0 = {e0:.3e}")
    print(f"    {'эпох':>8s} {'E1 медиана':>13s} {'E1/E0':>11s}")
    for ep in (2000, 8000, 32000):
        tc = TrainConfig(epochs=ep, optimizer="adam", lr=2e-2,
                         n_train=1000, n_test=2000, data_seed=20240101,
                         log_every=0)
        data = make_dataset(tgt, tc)
        errs = []
        for sd in SEEDS:
            m = MinimalSplineKAN([1, 1], cfg, use_base=False, init=init)
            errs.append(train_model(m, data, tc, init_seed=sd).rmse_test)
        med = statistics.median(errs)
        print(f"    {ep:>8d} {med:>13.3e} {safe_ratio(med, e0):>11.2e}")
    print()

print("=" * 96)
print("АНОМАЛИЯ 3: внешний кубический ориентир не достигает своего потолка")
print("=" * 96)
for nm, n in [("poly1d", 10), ("harm1d", 10)]:
    tgt = normalized(nm)
    f = edge_fn(tgt)
    from common import cubic_basis_for
    from common import lsq_generic
    cb = cubic_basis_for(n)
    e0 = lsq_generic(lambda t, _b=cb: _b(t), f, "cubic", n).rmse
    print(f"  {nm} x cubic n={n}   потолок E0 = {e0:.3e}")
    print(f"    {'эпох':>8s} {'E1 медиана':>13s} {'E1/E0':>11s}")
    for ep in (2000, 8000, 32000):
        tc = TrainConfig(epochs=ep, optimizer="adam", lr=2e-2,
                         n_train=1000, n_test=2000, data_seed=20240101,
                         log_every=0)
        data = make_dataset(tgt, tc)
        errs = []
        for sd in SEEDS:
            m = BSplineKAN([1, 1], grid_size=n - 1, order=3,
                           use_base=False, sigma_c=0.1)
            errs.append(train_model(m, data, tc, init_seed=sd).rmse_test)
        med = statistics.median(errs)
        print(f"    {ep:>8d} {med:>13.3e} {safe_ratio(med, e0):>11.2e}")
    print()
