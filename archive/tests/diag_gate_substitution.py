#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Диагностика: ловит ли gate молчаливую подмену базиса сдвигом (W-3)?

Независимые валидационные тесты. Конфигурация H_{p,q}, p != q, shift=True — по W-3 даёт ДРУГОЙ
базис. Печатаются все метрики gate, чтобы установить, какой именно критерий
срабатывает (и срабатывает ли внутренний repro_err вообще).
"""
import warnings

import numpy as np

import conftest  # noqa: F401
import tp_common as C
from gate import run_gate
from minimal_spline_basis import BasisConfig, MinimalSplineBasis, make_generating

warnings.simplefilter("ignore")

for (p, q) in ((1.0, 2.0), (1.0, 3.0), (2.0, 5.0)):
    for n in (10, 20):
        cfg = BasisConfig("H", n=n, a=C.A, b=C.B, p=p, q=q, shift=True,
                          strict=False)
        b = MinimalSplineBasis(cfg)
        rep = run_gate(cfg, basis=b)
        # НЕЗАВИСИМЫЙ repro в ГЛОБАЛЬНЫХ координатах (эталон валидатора)
        gen = make_generating(cfg)
        nodes = C.uniform_nodes(cfg)
        _, AN, _, _ = C.d_and_aN(gen, nodes)
        t = C.interior_points(cfg)
        W = C.W_impl(cfg, t, basis=b)
        want = C.phi_np(gen, t, 0)
        indep = float(np.abs(W @ AN - want).max())
        W0 = C.W_impl(cfg.with_(shift=False), t)
        dev = float(np.abs(W - W0).max())
        print(f"\nH_({p},{q}) n={n} shift=True  -> gate ok={rep.ok}")
        print(f"   gate metrics : " + "  ".join(
            f"{k}={v:.3e}" for k, v in rep.metrics.items()))
        print(f"   gate reasons : {rep.reasons}")
        print(f"   НЕЗАВИСИМЫЙ repro (глоб. a_j^N): {indep:.3e}")
        print(f"   расхождение с законным базисом : {dev:.3e}")
