#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2: регрессионные тесты по разрыву базлайнов и по достижимости потолка.

Независимые валидационные тесты. Полный прогон — `v2_baseline_gap.py`,
сырой вывод — `raw/v2-baseline-gap.txt`, `raw/diag-e0-vs-e1-ceiling.txt`.

Здесь фиксируются короткие (быстрые) регрессионные проверки установленных
фактов, чтобы они не «уплыли» молча.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import conftest  # noqa: F401
import tp_common as C
from minimal_kan.bench.baseline_kan import BSplineKAN
from minimal_kan.core.kan_model import MinimalSplineKAN
from minimal_kan.core.lsq_fit import lsq_fit_edge
from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis
from minimal_kan.core.targets import get_target
from minimal_kan.core.training import TrainConfig, make_dataset, train_model

SEEDS = (1, 2, 3)


def _best_rmse(factory, tgt, tcfg, data):
    return min(train_model(factory(), data, tcfg, init_seed=sd).rmse_test
               for sd in SEEDS)


# ======================================================================
#  (а) Подтверждение разрыва на harm1d при бюджете 12
# ======================================================================

def test_v2_gap_reproduced_on_harm1d_budget_12():
    """Заявление автора: 5.55e-4 (кубика) vs 2.36e-3 (квадратика), ~4x.

    Воспроизводится независимо: разрыв ПОДТВЕРЖДАЕТСЯ (~4.4x при одинаковом
    числе параметров 12). Абсолютные числа отличаются на десятки процентов
    из-за иного числа seed/эпох, но порядок и направление совпадают.
    """
    tcfg = TrainConfig(epochs=2000, lr=2e-2, n_train=1000, n_test=2000,
                       log_every=0)
    tgt = get_target("harm1d")
    data = make_dataset(tgt, tcfg)
    n, nb = 10, 12
    qcfg = C.cfg_B(n)
    q = _best_rmse(lambda: MinimalSplineKAN([1, 1], qcfg, use_base=False),
                   tgt, tcfg, data)
    c = _best_rmse(lambda: BSplineKAN([1, 1], grid_size=nb - 3, order=3,
                                      a=-1.0, b=1.0, use_base=False),
                   tgt, tcfg, data)
    print(f"\n[V2] harm1d, params=12: квадратичный={q:.4e}, "
          f"кубический={c:.4e}, отношение={q/c:.3f}x")
    assert 2.0 < q / c < 8.0, f"разрыв {q/c:.3f}x вне ожидаемого диапазона"


def test_v2_equal_parameter_count_verified():
    """Уравнивание бюджета корректно: n+2 == G+k при G = n-1, k = 3."""
    for n in (5, 8, 10, 16, 20, 40):
        q = MinimalSplineKAN([1, 1], C.cfg_B(n), use_base=False).n_trainable()
        c = BSplineKAN([1, 1], grid_size=n - 1, order=3, use_base=False
                       ).n_trainable()
        assert q == c == n + 2, (n, q, c)


# ======================================================================
#  (б) Разрыв — функция бюджета И ЦЕЛИ; знак разрыва меняется
# ======================================================================

def test_v2_gap_sign_reverses_on_some_targets():
    """КРИТИЧНО: разрыв НЕ универсален — на mixed1d/poly1d он ОБРАТНЫЙ.

    Из этого следует, что заявление «внешний ориентир систематически
    точнее внутреннего» НЕВЕРНО как общее утверждение: разрыв зависит от
    цели и на части целей квадратичный уровень 1 ЛУЧШЕ кубического.
    Evidence: raw/v2-baseline-gap.txt.
    """
    tcfg = TrainConfig(epochs=2000, lr=2e-2, n_train=1000, n_test=2000,
                       log_every=0)
    ratios = {}
    for tname in ("harm1d", "mixed1d", "poly1d"):
        tgt = get_target(tname)
        data = make_dataset(tgt, tcfg)
        n = 10
        q = _best_rmse(lambda: MinimalSplineKAN([1, 1], C.cfg_B(n),
                                                use_base=False),
                       tgt, tcfg, data)
        c = _best_rmse(lambda: BSplineKAN([1, 1], grid_size=n - 1, order=3,
                                          a=-1.0, b=1.0, use_base=False),
                       tgt, tcfg, data)
        ratios[tname] = q / c
        print(f"\n[V2] {tname}: quad/cub = {q/c:.4f} "
              f"(quad={q:.3e}, cub={c:.3e})")
    assert ratios["harm1d"] > 1.5, ratios
    assert ratios["mixed1d"] < 1.0, \
        f"на mixed1d разрыв не обратный: {ratios['mixed1d']:.3f}"
    assert ratios["poly1d"] < 0.01, \
        f"на poly1d квадратика не машинная: {ratios['poly1d']:.3e}"


# ======================================================================
#  (в) Обучение НЕ достигает потолка базиса для H  (ключевой дефект)
# ======================================================================

def test_v2_training_reaches_ceiling_for_T_but_not_for_H():
    """НАЙДЕННЫЙ ДЕФЕКТ D-12-5: для H обучение НЕ добирает потолок E0.

    E0 (прямое НК) на согласованной паре (exp1d, H_{3,3}) даёт ~4e-15, а
    обучение по общему протоколу (Adam, lr=2e-2, 2000 эпох) — ~7.7e-2,
    то есть на 13 порядков хуже. Для T расхождения нет.

    Причина установлена: оптимальные коэффициенты для H по модулю ~13, а
    инициализация sigma_c=0.1 даёт масштаб 0.1 — разрыв ~130x, который
    2000 шагов Adam при lr=2e-2 не покрывают. Для T/B оптимальные
    коэффициенты ~1 (разрыв ~10x) и потолок достигается.

    ПОСЛЕДСТВИЕ ДЛЯ СТАТЬИ: заявление об однофакторности (A7) формально
    выполнено (одна sigma_c для всех G), но НЕ НЕЙТРАЛЬНО: одинаковая
    sigma_c систематически невыгодна семейству H. Обоснование переноса
    sigma_c в контракте §5 («при c_j = C имеем g == C») верно, но
    недостаточно: оно не учитывает МАСШТАБ оптимальных коэффициентов.
    Evidence: raw/diag-e0-vs-e1-ceiling.txt.
    """
    tcfg = TrainConfig(epochs=2000, lr=2e-2, n_train=1000, n_test=2000,
                       log_every=0)
    out = {}
    for tname, fam, hint in (("harm1d", "T", 4.0), ("exp1d", "H", 3.0)):
        tgt = get_target(tname)
        cfg = (BasisConfig("T", n=10, a=-1.0, b=1.0, gamma=hint) if fam == "T"
               else BasisConfig("H", n=10, a=-1.0, b=1.0, p=hint, q=hint))
        f = lambda u: tgt(((u + 1.0) / 2.0).unsqueeze(-1))
        e0 = lsq_fit_edge(cfg, f, basis=MinimalSplineBasis(cfg))
        data = make_dataset(tgt, tcfg)
        e1 = _best_rmse(lambda: MinimalSplineKAN([1, 1], cfg, use_base=False),
                        tgt, tcfg, data)
        out[fam] = (e0.rmse, e1, float(e0.coef.abs().max()))
        print(f"\n[V2/D-12-5] {tname} x {fam}: E0={e0.rmse:.4e}, "
              f"E1={e1:.4e}, E1/E0={e1/e0.rmse:.3e}, |c*|max={out[fam][2]:.3e}")
    assert out["T"][1] / out["T"][0] < 10.0, \
        f"для T потолок не достигается: {out['T']}"
    assert out["H"][1] / out["H"][0] > 1e6, \
        f"дефект D-12-5 не воспроизводится: {out['H']}"
    assert out["H"][2] / out["T"][2] > 5.0, \
        "масштаб оптимальных коэффициентов не объясняет расхождение"


def test_v2_H_reaches_ceiling_with_more_epochs():
    """Подтверждение причины: с 20000 эпох H улучшается на 5 порядков.

    Значит дело не в базисе, а в бюджете оптимизации при данной sigma_c
    (объяснение (2) в терминах проектное решение, а не (1)).
    """
    tgt = get_target("exp1d")
    cfg = BasisConfig("H", n=10, a=-1.0, b=1.0, p=3.0, q=3.0)
    short = TrainConfig(epochs=2000, lr=2e-2, n_train=1000, n_test=2000,
                        log_every=0)
    long = TrainConfig(epochs=20000, lr=2e-2, n_train=1000, n_test=2000,
                       log_every=0)
    d1, d2 = make_dataset(tgt, short), make_dataset(tgt, long)
    r1 = train_model(MinimalSplineKAN([1, 1], cfg, use_base=False), d1,
                     short, init_seed=1).rmse_test
    r2 = train_model(MinimalSplineKAN([1, 1], cfg, use_base=False), d2,
                     long, init_seed=1).rmse_test
    print(f"\n[V2/D-12-5] exp1d x H: 2000 эпох -> {r1:.4e}; "
          f"20000 эпох -> {r2:.4e} (улучшение {r1/r2:.1f}x)")
    assert r2 < r1 / 100.0, (r1, r2)


def test_v2_optimal_coefficient_scale_differs_by_family():
    """Механизм D-12-5: масштаб оптимальных c зависит от family.

    Именно поэтому единая sigma_c не является нейтральной. Фиксируем числа.
    """
    scales = {}
    for tname, fam, hint in (("poly1d", "B", None), ("harm1d", "T", 4.0),
                             ("exp1d", "H", 3.0)):
        tgt = get_target(tname)
        cfg = (C.cfg_B(10) if fam == "B" else
               BasisConfig("T", n=10, a=-1.0, b=1.0, gamma=hint) if fam == "T"
               else BasisConfig("H", n=10, a=-1.0, b=1.0, p=hint, q=hint))
        f = lambda u: tgt(((u + 1.0) / 2.0).unsqueeze(-1))
        e0 = lsq_fit_edge(cfg, f, basis=MinimalSplineBasis(cfg))
        scales[fam] = float(e0.coef.abs().max())
    print(f"\n[V2] масштаб |c*|max по семействам: {scales} (init sigma_c=0.1)")
    assert scales["H"] > 5 * scales["T"], scales
    assert scales["H"] > 5 * scales["B"], scales
