#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V4: независимая проверка отступлений O-1..O-6 (`src/implementation-notes.md` §4).

Независимые валидационные тесты. Пункт валидации выделен отдельно.

По каждому отступлению проверяется: (i) заявленное свойство фактически имеет
место; (ii) отступление не маскирует дефект. Особое внимание — O-4 (`force_k`:
не является ли это подгонкой теста под реализацию) и O-6 (`strict=False`).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch

import _helpers  # noqa: F401
import tp_common as C
from minimal_kan.bench.baseline_kan import BSplineKAN
from minimal_kan.core.gate import run_gate
from minimal_kan.core.kan_layer import MinimalSplineKANLayer
from minimal_kan.core.kan_model import MinimalSplineKAN
from minimal_kan.core.minimal_spline_basis import (BasisConfig, MinimalSplineBasis,
                                  checks_enabled, make_generating, runtime_checks)
from minimal_kan.core.targets import get_target
from minimal_kan.core.training import TrainConfig, make_dataset, train_model


# ======================================================================
#  O-1: инициализация c ~ N(0, 0.1^2) вместо curve2coeff
# ======================================================================

def test_o1_initialization_identical_across_families():
    """O-1 обоснован, ЕСЛИ инициализация численно одинакова для всех family.

    Именно это и есть содержание A7: curve2coeff дал бы зависимость от базиса.
    """
    ref = None
    for name, cfg in C.all_families(10):
        m = MinimalSplineKAN([2, 3, 1], cfg, sigma_c=0.1)
        m.reset_parameters(torch.Generator().manual_seed(42))
        coefs = torch.cat([l.coef.flatten() for l in m.layers])
        if ref is None:
            ref = coefs
        else:
            assert torch.equal(coefs, ref), \
                f"{name}: инициализация отличается — A7 нарушено"
    print(f"\n[O-1] инициализация побитово одинакова для всех family; "
          f"std={float(ref.std()):.4f} (ожидается ~0.1)")
    assert abs(float(ref.std()) - 0.1) < 0.02


def test_o1_applied_to_external_baseline_too():
    """O-1 заявлен применённым и к внешнему ориентиру — проверяем."""
    m = BSplineKAN([1, 1], grid_size=9, order=3, use_base=False, sigma_c=0.1)
    m.reset_parameters(torch.Generator().manual_seed(42))
    c = m.layers[0].coef
    assert abs(float(c.std()) - 0.1) < 0.05, float(c.std())
    # и это НЕ curve2coeff: коэффициенты нормальны, а не результат НК
    assert float(c.mean().abs()) < 0.1


def test_o1_partition_of_unity_justifies_shared_sigma():
    """Обоснование переноса sigma_c: при c_j = C имеем g == C для ЛЮБОГО G.

    Это единственный аргумент, делающий одинаковую sigma_c содержательной,
    а не формальной. Проверяем прямо.
    """
    for name, cfg in C.all_families(10):
        lay = MinimalSplineKANLayer(1, 1, cfg, use_base=False)
        with torch.no_grad():
            lay.coef.fill_(0.37)
        z = torch.linspace(-1, 1, 101, dtype=torch.float64).unsqueeze(-1)
        with torch.no_grad():
            out = lay(z)
        err = float((out - 0.37).abs().max())
        assert err < 1e-11, f"{name}: g != C при c_j = C ({err:.3e})"


# ======================================================================
#  O-2: множитель w_s опущен (поглощён в c_j)
# ======================================================================

def test_o2_ws_absorption_does_not_change_representable_set():
    """O-2 обоснован: множество представимых функций не меняется.

    Проверка: слой с c и слой с (alpha*c) при масштабировании выхода на
    1/alpha дают тот же результат — то есть w_s был бы избыточным
    параметром. Существенно, что это верно ОДИНАКОВО для всех family.
    """
    for name, cfg in C.all_families(10):
        lay = MinimalSplineKANLayer(1, 1, cfg, use_base=False)
        z = torch.linspace(-1, 1, 51, dtype=torch.float64).unsqueeze(-1)
        with torch.no_grad():
            o1 = lay(z)
            lay.coef.mul_(3.0)
            o2 = lay(z)
        assert float((o2 / 3.0 - o1).abs().max()) < 1e-13, name


def test_o2_no_ws_parameter_present():
    """Отсутствие w_s подтверждается составом параметров (TP-10 согласован)."""
    for name, cfg in C.all_families(10):
        m = MinimalSplineKAN([2, 1], cfg, use_base=False)
        keys = [k for k, _ in m.named_parameters()]
        assert not any("w_s" in k or "scale" in k for k in keys), (name, keys)
        assert m.n_trainable() == 2 * 1 * 12


# ======================================================================
#  O-3: eval_mode не влияет на вычисление базиса
# ======================================================================

def test_o3_eval_mode_does_not_change_numbers():
    """O-3 обоснован структурно — но проверяем ЧИСЛЕННО, не по коду."""
    for name, cfg in C.all_families(20):
        m_auto = MinimalSplineKAN([2, 2, 1], cfg)
        z = torch.rand(31, 2, dtype=torch.float64) * 2 - 1
        outs = {}
        for mode in ("dense", "sparse", "auto"):
            m = MinimalSplineKAN([2, 2, 1], cfg.with_(eval_mode=mode))
            m.reset_parameters(torch.Generator().manual_seed(3))
            with torch.no_grad():
                outs[mode] = m(z)
        assert float((outs["dense"] - outs["sparse"]).abs().max()) < 1e-12, name
        assert float((outs["auto"] - outs["dense"]).abs().max()) < 1e-12, name


def test_o3_auto_threshold_resolution_documented_behaviour():
    """Порог auto (n=16) — рабочее допущение; проверяем, что он не влияет
    на числа, только на путь."""
    for n, expect in ((10, "dense"), (16, "dense"), (17, "sparse")):
        b = MinimalSplineBasis(C.cfg_B(n))
        assert b.resolve_mode() == expect, (n, b.resolve_mode())


# ======================================================================
#  O-4: служебный force_k — ПОДГОНКА ТЕСТА ПОД РЕАЛИЗАЦИЮ?
# ======================================================================

def test_o4_force_k_is_not_needed_to_verify_c1():
    """O-4 НЕ является подгонкой: C^1 проверяется БЕЗ force_k.

    Доказательство: односторонние ветви берутся через np.nextafter (соседние
    представимые числа), и порог 1e-11 ДОСТИГАЕТСЯ. То есть заявление автора
    («иначе порог 1e-11 недостижим») верно только для КОНЕЧНЫХ РАЗНОСТЕЙ,
    но не для односторонних пределов вообще.
    """
    for name, cfg in C.all_families(20):
        nodes = C.uniform_nodes(cfg)
        inner = nodes[3:cfg.n + 2]
        for dv in (0, 1):
            Wr = C.W_impl(cfg, inner, deriv=dv)              # без force_k
            Wl = C.W_impl(cfg, np.nextafter(inner, -np.inf), deriv=dv)
            sc = np.maximum(1.0, np.maximum(np.abs(Wr), np.abs(Wl)))
            err = float((np.abs(Wr - Wl) / sc).max())
            assert err <= 1e-11, f"{name} deriv={dv}: {err:.3e}"
    print("\n[O-4] C^1 проверен БЕЗ force_k (через nextafter) — "
          "порог 1e-11 достигнут, подгонки нет")


def test_o4_force_k_agrees_with_natural_index():
    """force_k не «улучшает» результат: при force_k = естественному индексу
    выход совпадает с обычным прямым проходом побитово."""
    for name, cfg in C.all_families(20):
        b = MinimalSplineBasis(cfg)
        h = C.h_of(cfg.n)
        k = np.arange(cfg.n)
        t = torch.as_tensor(cfg.a + h * (k + 0.5), dtype=torch.float64)
        kk = torch.as_tensor(k, dtype=torch.long)
        with torch.no_grad():
            w0 = b.basis(t)
            w1 = b.basis(t, force_k=kk)
        assert torch.equal(w0, w1), name


def test_o4_force_k_is_unused_in_normal_forward():
    """force_k не участвует в прямом проходе слоя/сети (только диагностика)."""
    cfg = C.cfg_B(10)
    lay = MinimalSplineKANLayer(1, 1, cfg)
    z = torch.linspace(-1, 1, 33, dtype=torch.float64).unsqueeze(-1)
    with torch.no_grad():
        o = lay(z)
    assert torch.isfinite(o).all()
    # проверка, что force_k может ИСКАЗИТЬ результат — значит это реальный
    # рычаг, и его использование в gate требует контроля (см. D-12-3)
    b = lay.basis
    with torch.no_grad():
        wa = b.basis(z.squeeze(-1))
        wb = b.basis(z.squeeze(-1),
                     force_k=torch.zeros(z.shape[0], dtype=torch.long))
    assert float((wa - wb).abs().max()) > 1e-3, \
        "force_k не влияет на результат — тогда он бессмыслен"


# ======================================================================
#  O-5: runtime_checks(False)
# ======================================================================

def test_o5_disabling_checks_does_not_change_numbers():
    """O-5 обоснован, ЕСЛИ отключение проверок не меняет численный результат."""
    for name, cfg in C.all_families(20):
        m = MinimalSplineKAN([2, 2, 1], cfg)
        m.reset_parameters(torch.Generator().manual_seed(5))
        z = torch.rand(41, 2, dtype=torch.float64) * 2 - 1
        with torch.no_grad():
            on = m(z)
        with runtime_checks(False):
            assert not checks_enabled()
            with torch.no_grad():
                off = m(z)
        assert checks_enabled(), "runtime_checks не восстановил состояние"
        assert torch.equal(on, off), f"{name}: отключение проверок меняет числа"


def test_o5_disabling_checks_hides_nan_failure_mode():
    """РИСК O-5: при отключённых проверках режим отказа F1 (nan) МОЛЧАЛИВ.

    Фиксируется как замечание: gate обязателен ПЕРЕД любым прогоном с
    runtime_checks(False), иначе nan пройдёт в результат без диагностики.
    """
    cfg = C.cfg_T(20, 2 * math.pi)
    # classical frame: nan at gamma*h = 2*pi (the default stable frame gives ~1e30, also rejected
    # by the runtime check, but finite when checks are off)
    b = MinimalSplineBasis(cfg, generating=make_generating(cfg, stable=False))
    t = torch.linspace(-0.9, 0.9, 21, dtype=torch.float64)
    with pytest.raises(FloatingPointError):
        b.basis(t)                      # с проверками: явный отказ
    with runtime_checks(False):
        out = b.basis(t)                # без проверок: молча nan
    assert not torch.isfinite(out).all(), \
        "неожиданно: без проверок nan не появился"
    print("\n[O-5] ЗАМЕЧАНИЕ: при runtime_checks(False) nan проходит молча; "
          "gate обязателен до прогона (риск, не дефект)")


def test_o5_clip_statistics_still_collected_in_train_mode():
    """O-5 не должен ломать TP-12: статистика клиппинга в train-режиме есть."""
    m = MinimalSplineKAN([1, 1], C.cfg_B(10))
    m.train()
    m.reset_clip_stats()
    with runtime_checks(False):
        m(torch.tensor([[-3.0], [0.0], [3.0], [0.5]], dtype=torch.float64))
    fr = m.clip_fractions()["shared"]
    assert abs(fr - 0.5) < 1e-12, fr


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("checks", [True, False])
def test_o5_clip_statistics_collected_in_all_four_modes(training, checks):
    """ДЕФЕКТ D-12-4 ИСПРАВЛЕН: клиппинг считается БЕЗУСЛОВНО.

    Прежнее условие `if self.training or _RUNTIME_CHECKS` в `_clip`
    отключало счётчики ровно в конфигурации эксперимента E3
    (`model.eval()` + `runtime_checks(False)`), где `clip_fraction()`
    возвращал 0.0 при фактическом клиппинге 50%, делая режим отказа
    F6 недиагностируемым именно там, где измеряется стоимость.

    Проверяются все четыре комбинации (train/eval) x (checks on/off):
    во всех ожидается 0.5 (2 точки из 4 вне [-1,1]).
    Evidence: внутренние материалы проверки
    """
    m = MinimalSplineKAN([1, 1], C.cfg_B(10))
    m.train(training)
    m.reset_clip_stats()
    with runtime_checks(checks):
        with torch.no_grad():
            m(torch.tensor([[-3.0], [0.0], [3.0], [0.5]], dtype=torch.float64))
    fr = m.clip_fractions()["shared"]
    print(f"\n[O-5/D-12-4] training={training} checks={checks}: "
          f"clip_fraction = {fr}")
    assert abs(fr - 0.5) < 1e-12, \
        f"регрессия D-12-4: training={training} checks={checks} даёт {fr}"


def test_o5_clip_counting_does_not_change_numbers():
    """Безусловный подсчёт клиппинга не меняет численный результат.

    После исправления D-12-4 счётчики работают всегда; надо убедиться,
    что это не затронуло выход (требование O-5).
    """
    for name, cfg in C.all_families(20):
        m = MinimalSplineKAN([2, 2, 1], cfg)
        m.reset_parameters(torch.Generator().manual_seed(5))
        z = torch.rand(41, 2, dtype=torch.float64) * 2 - 1
        m.eval()
        with torch.no_grad():
            on = m(z)
        with runtime_checks(False):
            with torch.no_grad():
                off = m(z)
        assert torch.equal(on, off), name


# ======================================================================
#  O-6: strict=False
# ======================================================================

def test_o6_strict_true_blocks_illegal_configurations():
    """O-6: при strict=True (по умолчанию) незаконные конфигурации ОТКЛОНЕНЫ."""
    with pytest.raises(ValueError, match="P3/W-3"):
        BasisConfig("H", n=10, p=1.0, q=2.0, shift=True)
    with pytest.raises(ValueError, match="P3/W-2"):
        BasisConfig("H", n=10, p=2.0, q=2.0, shift=False)


def test_o6_strict_false_warns_loudly():
    """O-6 приемлем, ЕСЛИ «форточка» выдаёт RuntimeWarning при построении."""
    cfg = BasisConfig("H", n=10, p=1.0, q=2.0, shift=True, strict=False)
    with pytest.warns(RuntimeWarning, match="W-3"):
        MinimalSplineBasis(cfg)


def test_o6_strict_false_configuration_is_caught_by_gate():
    """O-6 не маскирует дефект: конфигурация из «форточки» отсеивается gate'ом."""
    cfg = BasisConfig("H", n=10, p=1.0, q=2.0, shift=True, strict=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = run_gate(cfg)
    assert not rep.ok, "gate пропустил конфигурацию из strict=False"


def test_o6_strict_false_is_needed_only_for_tp9b():
    """O-6 действительно НЕОБХОДИМ: TP-9b без него невыполним.

    Проверка: построить требуемую TP-9b конфигурацию при strict=True нельзя.
    """
    with pytest.raises(ValueError):
        BasisConfig("H", n=10, p=1.0, q=2.0, shift=True, strict=True)
    # ...а при strict=False — можно, и это единственное её применение
    cfg = BasisConfig("H", n=10, p=1.0, q=2.0, shift=True, strict=False)
    assert cfg.shift and cfg.p != cfg.q


def test_o6_strict_false_does_not_leak_into_defaults():
    """O-6 локален: strict по умолчанию True, «форточка» не станет нормой."""
    assert BasisConfig("B", n=10).strict is True
    assert C.cfg_B(10).strict is True
    assert C.cfg_T(10, 2.0).strict is True
    assert C.cfg_Hpq(10, 1.0, 2.0).strict is True
