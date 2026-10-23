#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Переопределение механизма D-12-5: разрыв следует за АМПЛИТУДОЙ цели.

Независимые валидационные тесты.

ИСТОРИЯ. В первом проходе валидатор зафиксировал D-12-5 (`blocker`):
на согласованной паре (`exp1d`, H_{3,3}) обучение даёт 7.7e-2 против
потолка E0 3.9e-15, тогда как для T потолок достигается. Первичное
объяснение валидатора — масштаб оптимальных коэффициентов, зависящий от
СЕМЕЙСТВА.

ПЕРЕОПРЕДЕЛЕНИЕ (автор реализации, проверяется здесь независимо): причина
не в семействе, а в **амплитуде цели**. Отношение |c*|max / |f|max почти
одинаково у всех семейств (~1.0-1.3), а различалась амплитуда самих целей
(harm1d 1.00, exp1d 10.02 — цель sh(3u) на [-1,1] достигает 10.02).

РЕШАЮЩАЯ ПРОВЕРКА — перекрёстный тест: если механизм амплитудный, то
  * усиленная 10*harm1d x T (согласованная!) обязана ПОТЕРЯТЬ потолок;
  * нормированная exp1d x H обязана его ДОСТИЧЬ.
Это разделяет две гипотезы, поскольку семейство в каждой паре фиксировано.

Все числа получены прогоном; сырой вывод —
внутренние материалы проверки.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import conftest  # noqa: F401
import tp_common as C
from minimal_kan.core.kan_model import MinimalSplineKAN
from minimal_kan.core.lsq_fit import lsq_fit_edge
from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis
from minimal_kan.core.targets import get_target
from minimal_kan.core.training import TrainConfig, make_dataset, train_model

SEEDS = (1, 2, 3)


class _Rescaled:
    """Цель, домноженная на константу k (амплитуда меняется, структура — нет).

    Законность: V_phi ЛИНЕЙНО, поэтому f in V_phi <=> k*f in V_phi, и
    уровень структурного согласования (D11) не меняется. Именно это делает
    перекрёстный тест корректным разделяющим экспериментом.
    """

    def __init__(self, target, k: float):
        self._t, self.k = target, float(k)
        for a in ("d", "structure", "matched", "shape_hint", "formula", "note"):
            setattr(self, a, getattr(target, a))
        self.name = f"{target.name}x{k:g}"

    def __call__(self, x):
        return self._t(x) * self.k

    def match_level(self, family):
        return self._t.match_level(family)

    def describe(self):
        return self.name


def _amplitude(tgt) -> float:
    u = torch.linspace(-1.0, 1.0, 20001, dtype=torch.float64)
    return float(tgt(((u + 1.0) / 2.0).unsqueeze(-1)).abs().max())


def _e0_e1(tgt, cfg, epochs=2000, lr=2e-2):
    """(E0 потолок НК, E1 лучшая ошибка обучения, амплитуда, |c*|max)."""
    f = lambda u: tgt(((u + 1.0) / 2.0).unsqueeze(-1))
    e0 = lsq_fit_edge(cfg, f, basis=MinimalSplineBasis(cfg))
    tc = TrainConfig(epochs=epochs, lr=lr, n_train=1000, n_test=2000,
                     log_every=0)
    data = make_dataset(tgt, tc)
    e1 = min(train_model(MinimalSplineKAN([1, 1], cfg, use_base=False),
                         data, tc, init_seed=s).rmse_test for s in SEEDS)
    return e0.rmse, e1, _amplitude(tgt), float(e0.coef.abs().max())


def _cfg(fam):
    return {"B": BasisConfig("B", n=10),
            "T": BasisConfig("T", n=10, gamma=4.0),
            "H": BasisConfig("H", n=10, p=3.0, q=3.0)}[fam]


# ======================================================================
#  1. Улика автора: |c*|/|f| почти не зависит от семейства
# ======================================================================

def test_coefficient_to_amplitude_ratio_is_family_independent():
    """|c*|max / |f|max ~ 1.0-1.3 для всех трёх семейств.

    Это опровергает первичное объяснение валидатора (масштаб коэффициентов
    как СВОЙСТВО семейства): нормированный на амплитуду масштаб одинаков,
    различается только сама амплитуда цели.
    """
    ratios, amps = {}, {}
    for nm, fam in (("poly1d", "B"), ("harm1d", "T"), ("exp1d", "H")):
        tgt = get_target(nm)
        f = lambda u: tgt(((u + 1.0) / 2.0).unsqueeze(-1))
        cfg = _cfg(fam)
        e0 = lsq_fit_edge(cfg, f, basis=MinimalSplineBasis(cfg))
        amp = _amplitude(tgt)
        ratios[fam] = float(e0.coef.abs().max()) / amp
        amps[fam] = amp
    print(f"\n[D-12-5] |c*|/|f| по семействам: "
          + "  ".join(f"{k}={v:.3f}" for k, v in ratios.items()))
    print(f"[D-12-5] амплитуды целей:        "
          + "  ".join(f"{k}={v:.3f}" for k, v in amps.items()))
    # нормированный масштаб почти одинаков (разброс < 1.5x)
    assert max(ratios.values()) / min(ratios.values()) < 1.5, ratios
    # а амплитуды различаются на порядок — вот истинный различающий фактор
    assert max(amps.values()) / min(amps.values()) > 5.0, amps


# ======================================================================
#  2. РЕШАЮЩИЙ перекрёстный тест
# ======================================================================

def test_cross_test_amplitude_not_family_drives_ceiling_loss():
    """Усиленная T теряет потолок; нормированная H его достигает.

    Семейство в каждой паре ФИКСИРОВАНО, меняется только амплитуда —
    поэтому наблюдение однозначно приписывает эффект амплитуде.
    """
    res = {}
    for lab, tgt, fam in (
            ("harm1d x T (амп 1)", get_target("harm1d"), "T"),
            ("10*harm1d x T (амп 10)", _Rescaled(get_target("harm1d"), 10.0), "T"),
            ("exp1d x H (амп 10)", get_target("exp1d"), "H"),
            ("0.1*exp1d x H (амп 1)", _Rescaled(get_target("exp1d"), 0.1), "H"),
    ):
        e0, e1, amp, _ = _e0_e1(tgt, _cfg(fam))
        res[lab] = (e0, e1, e1 / max(e0, 1e-300), amp)
        print(f"\n[D-12-5] {lab:>26s}: E0={e0:.3e} E1={e1:.3e} "
              f"E1/E0={e1/max(e0,1e-300):.3e} |f|={amp:.3f}")

    # T при амплитуде 1 — потолок достигнут
    assert res["harm1d x T (амп 1)"][2] < 10.0
    # T при амплитуде 10 — потолок ПОТЕРЯН (хотя семейство согласовано!)
    assert res["10*harm1d x T (амп 10)"][2] > 1e6, \
        "усиленная T сохранила потолок — амплитудный механизм не подтверждён"
    # H при амплитуде 10 — потолок потерян
    assert res["exp1d x H (амп 10)"][2] > 1e6
    # H при амплитуде 1 — потолок ДОСТИГНУТ (хотя семейство то же!)
    assert res["0.1*exp1d x H (амп 1)"][2] < 10.0, \
        "ослабленная H не достигла потолка — амплитудный механизм не подтверждён"


# ======================================================================
#  3. Скан по амплитуде: порог одинаков у обоих семейств
# ======================================================================

@pytest.mark.parametrize("nm,fam", [("harm1d", "T"), ("exp1d", "H")])
def test_ceiling_loss_threshold_is_the_same_for_T_and_H(nm, fam):
    """Потолок теряется при |f|max между 1 и 3 — ОДИНАКОВО для T и H.

    Если бы механизм был «свойством семейства», пороги различались бы.
    """
    tgt0 = get_target(nm)
    amp0 = _amplitude(tgt0)
    rows = []
    for target_amp in (1.0, 3.0, 10.0):
        k = target_amp / amp0
        e0, e1, amp, _ = _e0_e1(_Rescaled(tgt0, k), _cfg(fam))
        rows.append((amp, e0, e1, e1 / max(e0, 1e-300)))
        print(f"\n[D-12-5] {nm} x {fam}: |f|={amp:6.3f} E0={e0:.3e} "
              f"E1={e1:.3e} E1/E0={e1/max(e0,1e-300):.3e}")
    # при амплитуде 1 потолок достигается
    assert rows[0][3] < 10.0, rows
    # при амплитуде 10 — потерян
    assert rows[2][3] > 1e6, rows
    # монотонность деградации
    assert rows[0][3] < rows[1][3] < rows[2][3], rows


# ======================================================================
#  4. Нормировка проектное решение снимает разрыв на всех согласованных парах
# ======================================================================

def test_normalization_restores_ceiling_on_all_matched_pairs():
    """После нормировки на ||f||_inf = 1 все согласованные пары достигают потолка.

    Это и есть основание решения. Проверяется НЕЗАВИСИМОЙ реализацией
    нормировки (класс `_Rescaled` валидатора), а не `experiments/paper-ml/common/common.py`.
    """
    worst = 0.0
    for nm, fam in (("poly1d", "B"), ("harm1d", "T"), ("harm1d_full", "T"),
                    ("exp1d", "H"), ("exp1d_full", "H")):
        tgt0 = get_target(nm)
        tgt = _Rescaled(tgt0, 1.0 / _amplitude(tgt0))
        e0, e1, amp, _ = _e0_e1(tgt, _cfg(fam))
        ratio = e1 / max(e0, 1e-300)
        worst = max(worst, ratio)
        print(f"\n[D-S14] {nm:>13s} x {fam}: |f|={amp:.4f} E0={e0:.3e} "
              f"E1={e1:.3e} E1/E0={ratio:.3e}")
        assert abs(amp - 1.0) < 1e-9, f"{nm}: нормировка не дала |f|=1"
        assert e0 < 1e-13, f"{nm} x {fam}: потолок E0 не машинный ({e0:.3e})"
    print(f"\n[D-S14] худшее E1/E0 после нормировки: {worst:.3e} "
          f"(до нормировки было ~2e+13)")
    # ключевое: разрыв 13 порядков снят
    assert worst < 1e4, f"нормировка разрыв не сняла: {worst:.3e}"


# ======================================================================
#  5. Нормировка не меняет уровень структурного согласования
# ======================================================================

def test_normalization_preserves_match_level():
    """Законность проектное решение: V_phi линейно, поэтому f in V_phi <=> c*f in V_phi.

    Операциональная проверка: потолок E0 остаётся машинным при любом
    масштабе, то есть согласование не зависит от амплитуды.
    """
    tgt0 = get_target("harm1d")
    for k in (0.01, 0.1, 1.0, 10.0, 100.0):
        tgt = _Rescaled(tgt0, k)
        cfg = _cfg("T")
        f = lambda u: tgt(((u + 1.0) / 2.0).unsqueeze(-1))
        e0 = lsq_fit_edge(cfg, f, basis=MinimalSplineBasis(cfg))
        rel = e0.rmse / _amplitude(tgt)
        print(f"\n[D-S14] k={k:6g}: E0={e0.rmse:.3e}, отн. к амплитуде {rel:.3e}")
        assert rel < 1e-14, f"k={k}: относительный потолок не машинный"
