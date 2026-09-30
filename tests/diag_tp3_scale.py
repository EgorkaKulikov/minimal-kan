#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Диагностика TP-3: абсолютная и относительная шкала воспроизведения.

Независимые валидационные тесты. Цель — установить, является ли превышение порога 1e-11 на
H_{k,k} при малых n дефектом базиса или следствием выбора нормировки
(контракт TP-3 требует «1e-11 (отн.)», но не задаёт знаменатель).

Печатает по каждой конфигурации:
    raw      -- max_i max_t |sum_j [a_j^N]_i omega_j - [phi]_i|
    /phi     -- нормировка на max|phi| на [a,b]   (использовалась в тесте)
    /aN      -- нормировка на max|a_j^N| (масштаб самих коэффициентов)
    aN_max   -- max|a_j^N|
    REF      -- то же для НЕЗАВИСИМОГО эталона reference/core_basis.py
"""
import numpy as np

import conftest  # noqa: F401
import core_basis as REF
import tp_common as C
from minimal_spline_basis import make_generating


def ref_basis(cfg):
    grid = REF.uniform_grid(cfg.a, cfg.b, cfg.n)
    if cfg.family == "B":
        f, d1 = REF.gen_B()
    elif cfg.family == "T":
        f, d1 = REF.gen_T(cfg.gamma)
    else:
        f, d1 = REF.gen_H(cfg.p, cfg.q)
    return REF.MinimalSplineBasis(grid, f, d1)


print(f"{'config':26s} {'raw':>10s} {'/phi':>10s} {'/aN':>10s} "
      f"{'aN_max':>10s} {'REFraw':>10s} {'REF/aN':>10s}")
for n in C.NS:
    for name, cfg in C.all_families(n):
        gen = make_generating(cfg)
        nodes = C.uniform_nodes(cfg)
        _, AN, _, _ = C.d_and_aN(gen, nodes)
        t = C.interior_points(cfg)
        W = C.W_impl(cfg, t)
        want = C.phi_np(gen, t, 0)
        raw = float(np.abs(W @ AN - want).max())
        aN_max = float(np.abs(AN).max())
        phi_max = float(np.abs(want).max())
        Wr = ref_basis(cfg).eval(t)
        rawr = float(np.abs(Wr @ AN - want).max())
        print(f"{name+' n='+str(n):26s} {raw:10.3e} {raw/max(1,phi_max):10.3e} "
              f"{raw/max(1,aN_max):10.3e} {aN_max:10.3e} "
              f"{rawr:10.3e} {rawr/max(1,aN_max):10.3e}")
