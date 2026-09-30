#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Диагностика D-2: по каким omega_j градиент по gamma нулевой и почему.

Независимые валидационные тесты. Печатает d/dgamma [sum_t omega_j(t)] и d/dgamma [sum_t omega_j(t)^2]
для каждого j, чтобы отделить «градиент не проходит» (дефект D-2) от
«функционал инвариантен по построению» (ложноположительный индикатор того
же типа, что и разбиение единицы).
"""
import numpy as np
import torch

import conftest  # noqa: F401
import tp_common as C
from minimal_spline_basis import MinimalSplineBasis

cfg = C.cfg_T(20, 2.0).with_(trainable_shape=True)
b = MinimalSplineBasis(cfg)
t = torch.as_tensor(C.interior_points(cfg), dtype=torch.float64)
W = b.basis(t)

print(f"{'j':>4s} {'sum_t w_j':>14s} {'d/dg sum w_j':>16s} "
      f"{'sum_t w_j^2':>14s} {'d/dg sum w_j^2':>16s}")
for jj in range(cfg.n_basis):
    s1 = W[:, jj].sum()
    g1 = torch.autograd.grad(s1, b.gen.gamma, retain_graph=True,
                             allow_unused=True)[0]
    s2 = (W[:, jj] ** 2).sum()
    g2 = torch.autograd.grad(s2, b.gen.gamma, retain_graph=True,
                             allow_unused=True)[0]
    print(f"{jj-2:>4d} {float(s1):14.8f} "
          f"{(float('nan') if g1 is None else float(g1)):16.6e} "
          f"{float(s2):14.8f} "
          f"{(float('nan') if g2 is None else float(g2)):16.6e}")

# Проверка гипотезы: при равномерной сетке + инвариантности к сдвигу
# внутренние omega_j — сдвиги ОДНОЙ функции, поэтому sum_t omega_j есть
# ОДНО И ТО ЖЕ число для всех внутренних j, а из разбиения единицы
# sum_j sum_t omega_j = T, откуда это число = T/(число «полных» j) и
# ОТ gamma НЕ ЗАВИСИТ. Проверим прямым сканированием.
print("\nСканирование по gamma: sum_t omega_j для внутреннего j=5")
for gh in (1.0, 1.5, 2.0, 2.5, 3.0):
    c2 = C.cfg_T(20, gh)
    Wn = C.W_impl(c2, C.interior_points(c2))
    print(f"  gamma*h={gh:4.1f}: sum_t w_5 = {Wn[:, 7].sum():18.12f}, "
          f"sum_t w_5^2 = {(Wn[:, 7] ** 2).sum():18.12f}")
