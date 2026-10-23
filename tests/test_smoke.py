#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Обязательные дымовые тесты (правило 3 [внутр. документ]).

Независимые валидационные тесты.

КАНОНИЧЕСКИЙ НАБОР интегрирования на [0,1] из
[внутр. документ]:
    f = 1   -> 1
    f = x   -> 1/2
    f = x^2 -> 1/3
    f = x^3 -> 1/4

ОГОВОРКА ОБ ПРИМЕНИМОСТИ. Проверяемая реализация — не квадратурная формула,
а базис аппроксимации. Поэтому канонический набор применяется в двух
осмысленных формах:
  (S1) интегрирование через базис: I[f] = sum_j c_j * integral(omega_j), где c
       — коэффициенты интерполяции/НК функции f. Точные значения интегралов
       omega_j считаются независимо (Гаусс-Лежандр 8 узлов на интервал, точен
       для полиномов степени <= 15, то есть для квадратичных omega_j — точен
       машинно);
  (S2) представимость: для f = 1, x, x^2 из span{1,t,t^2} прямое НК в базисе
       family='B' обязано давать машинную точность, для f = x^3 — нет
       (кубика не лежит в квадратичном пространстве), и наблюдаемая ошибка
       должна убывать как O(h^3).

Также: канонический набор для `dense`/`sparse` и разбиения единицы.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import conftest  # noqa: F401
import tp_common as C
from minimal_kan.core.lsq_fit import lsq_fit_edge
from minimal_kan.core.minimal_spline_basis import MinimalSplineBasis

# Канонические задачи на [0,1]
CANON = [("f = 1", lambda t: torch.ones_like(t), 1.0),
         ("f = x", lambda t: t, 0.5),
         ("f = x^2", lambda t: t * t, 1.0 / 3.0),
         ("f = x^3", lambda t: t ** 3, 0.25)]


def _gauss_nodes(a, b, n, npt=8):
    """Узлы/веса Гаусса-Лежандра по каждому из n интервалов [a,b]."""
    gx, gw = np.polynomial.legendre.leggauss(npt)
    h = (b - a) / n
    xs, ws = [], []
    for k in range(n):
        lo, hi = a + k * h, a + (k + 1) * h
        xs.append(0.5 * (hi - lo) * gx + 0.5 * (hi + lo))
        ws.append(0.5 * (hi - lo) * gw)
    return np.concatenate(xs), np.concatenate(ws)


# ======================================================================
#  S1. Интегрирование канонического набора через базис на [0,1]
# ======================================================================

@pytest.mark.parametrize("family", ["B", "T", "H"])
def test_smoke_integration_on_unit_interval(family):
    """Интегрирование f = 1, x, x^2, x^3 на [0,1] через минимальный сплайн.

    Схема: коэффициенты c получаются НК в базисе; интеграл считается как
    sum_j c_j * I_j, где I_j = integral omega_j по [0,1] найдены Гауссом
    (8 узлов на интервал). Для f = 1, x, x^2 при family='B' ожидается
    машинная точность; для f = x^3 — ошибка аппроксимации O(h^3).
    """
    n = 40
    if family == "B":
        cfg = C.BasisConfig("B", n=n, a=0.0, b=1.0)
    elif family == "T":
        cfg = C.BasisConfig("T", n=n, a=0.0, b=1.0, gamma=2.0 / (1.0 / n))
    else:
        cfg = C.BasisConfig("H", n=n, a=0.0, b=1.0, p=2.0 / (1.0 / n),
                            q=2.0 / (1.0 / n), shift=True)
    b = MinimalSplineBasis(cfg)

    tq, wq = _gauss_nodes(0.0, 1.0, n)
    Wq = C.W_impl(cfg, tq, basis=b)
    I_j = Wq.T @ wq                             # (n+2,) интегралы omega_j

    # sanity: sum_j I_j = длина отрезка = 1 (следствие разбиения единицы)
    assert abs(I_j.sum() - 1.0) < 1e-13, I_j.sum()

    print(f"\n[SMOKE {family}] интегрирование на [0,1], n={n}")
    print(f"{'f':>10s} {'exact':>20s} {'computed':>20s} {'abs err':>12s}")
    results = {}
    for label, f, exact in CANON:
        res = lsq_fit_edge(cfg, f, n_fit=4001, n_eval=8001, basis=b, gate=True)
        assert res.gate_ok, f"{family}: gate отверг рабочую конфигурацию"
        val = float(res.coef.numpy() @ I_j)
        err = abs(val - exact)
        results[label] = (val, err, res.rmse)
        print(f"{label:>10s} {exact:20.16f} {val:20.16f} {err:12.3e}")

    # f = 1: точно (разбиение единицы)
    assert results["f = 1"][1] < 1e-12, results["f = 1"]
    # f = x, x^2: точно ТОЛЬКО для B (лежат в span{1,t,t^2}).
    # Для T/H это НЕ дефект: x и x^2 не лежат в span{1,sin,cos} /
    # span{1,sh,ch}, поэтому остаётся ошибка аппроксимации. При
    # gamma*h = 2 (верх рабочего диапазона) и n=40 она измерена как ~2e-7;
    # порог взят с запасом одного порядка КАК РЕГРЕССИОННЫЙ, не как приёмка.
    if family == "B":
        assert results["f = x"][1] < 1e-12, results["f = x"]
        assert results["f = x^2"][1] < 1e-12, results["f = x^2"]
    else:
        assert results["f = x"][1] < 1e-5, results["f = x"]
        assert results["f = x^2"][1] < 1e-5, results["f = x^2"]
    # f = x^3: не лежит ни в одном из трёх пространств
    assert results["f = x^3"][1] < 1e-5, results["f = x^3"]


# ======================================================================
#  S2. Представимость и порядок сходимости
# ======================================================================

def test_smoke_exact_representation_of_polynomial_space():
    """f = 1, x, x^2 воспроизводятся ТОЧНО при family='B' (D10)."""
    cfg = C.BasisConfig("B", n=20, a=0.0, b=1.0)
    for label, f, _ in CANON[:3]:
        res = lsq_fit_edge(cfg, f, basis=MinimalSplineBasis(cfg))
        print(f"\n[SMOKE] B, {label}: rmse={res.rmse:.3e} linf={res.linf:.3e}")
        assert res.rmse < 1e-13, (label, res.rmse)


def test_smoke_convergence_order_cubic_target():
    """f = x^3 вне квадратичного пространства: наблюдаемый порядок ~ 3.

    Теоретический порядок аппроксимации квадратичным сплайном для гладкой f:
    O(h^3). Проверяется, что наблюдаемый порядок в пределах [2.5, 3.5].
    """
    errs, hs = [], []
    for n in (10, 20, 40, 80):
        cfg = C.BasisConfig("B", n=n, a=0.0, b=1.0)
        res = lsq_fit_edge(cfg, lambda t: t ** 3, basis=MinimalSplineBasis(cfg))
        errs.append(res.linf)
        hs.append(1.0 / n)
    orders = [np.log(errs[i] / errs[i + 1]) / np.log(hs[i] / hs[i + 1])
              for i in range(len(errs) - 1)]
    print(f"\n[SMOKE] f=x^3, B: linf={['%.3e' % e for e in errs]}, "
          f"наблюдаемый порядок={['%.3f' % o for o in orders]}")
    for o in orders:
        assert 2.5 <= o <= 3.5, orders


def test_smoke_convergence_order_matched_family():
    """Согласованная цель воспроизводится машинно при ЛЮБОМ n (потолок базиса).

    Это контрольный случай: sin(gamma*t) при family='T' с тем же gamma
    лежит в порождающем пространстве, поэтому ошибка не зависит от h.
    """
    for n in (5, 10, 20, 40):
        h = 1.0 / n
        gamma = 2.0 / h
        cfg = C.BasisConfig("T", n=n, a=0.0, b=1.0, gamma=gamma)
        res = lsq_fit_edge(cfg, lambda t: torch.sin(gamma * t) + 0.3,
                           basis=MinimalSplineBasis(cfg))
        print(f"\n[SMOKE] T согласованная, n={n}: rmse={res.rmse:.3e}")
        assert res.rmse < 1e-12, (n, res.rmse)


# ======================================================================
#  S3. Дымовые тесты каркаса
# ======================================================================

def test_smoke_forward_pass_all_families_all_dims():
    """Прямой проход не падает и даёт конечные числа для всех family и d."""
    from minimal_kan.core.kan_model import MinimalSplineKAN
    for name, cfg in C.all_families(10):
        for widths in ([1, 1], [2, 3, 1], [4, 5, 5, 1]):
            m = MinimalSplineKAN(widths, cfg)
            z = torch.rand(9, widths[0], dtype=torch.float64) * 2 - 1
            with torch.no_grad():
                out = m(z)
            assert out.shape == (9, widths[-1]) and torch.isfinite(out).all(), \
                (name, widths)


def test_smoke_clipping_outside_working_interval():
    """Вход вне [a,b] клиппируется; базис остаётся корректным (A6)."""
    for name, cfg in C.all_families(10):
        t = np.array([-5.0, -1.0, 0.0, 1.0, 7.0])
        W = C.W_impl(cfg, t)
        assert np.isfinite(W).all(), name
        assert float(np.abs(W.sum(-1) - 1.0).max()) < 1e-11, name
        # значение вне отрезка == значение на границе
        assert float(np.abs(W[0] - W[1]).max()) < 1e-15, name
        assert float(np.abs(W[4] - W[3]).max()) < 1e-15, name


def test_smoke_targets_matched_pairs_reach_machine_precision():
    """Разметка `match='exact'` в targets.py верна (тест предложен автором §5.4).

    Для каждой одномерной цели с match='exact' прямое НК при shape_hint
    обязано давать ошибку уровня машинной точности. Это ловит ошибку
    сопряжения областей, тихо превращающую диагональ матрицы в
    рассогласованную.
    """
    from minimal_kan.core.targets import TARGETS
    n = 10
    checked = 0
    for tgt in TARGETS.values():
        if tgt.d != 1:
            continue
        for fam in ("B", "T", "H"):
            if tgt.match_level(fam) != "exact":
                continue
            hint = tgt.shape_hint.get(fam)
            if fam == "B":
                cfg = C.cfg_B(n)
            elif fam == "T":
                cfg = C.BasisConfig("T", n=n, a=-1.0, b=1.0, gamma=hint)
            else:
                cfg = C.BasisConfig("H", n=n, a=-1.0, b=1.0, p=hint, q=hint)
            # цель определена на [0,1]^1, базис на [-1,1] -> u = 2x-1
            f = lambda u: tgt(((u + 1.0) / 2.0).unsqueeze(-1))
            res = lsq_fit_edge(cfg, f, basis=MinimalSplineBasis(cfg))
            print(f"\n[SMOKE] {tgt.name} x {fam}(hint={hint}): "
                  f"rmse={res.rmse:.3e}")
            assert res.rmse < 1e-12, \
                f"{tgt.name} помечена match='exact' для {fam}, но НК даёт " \
                f"{res.rmse:.3e} — ошибка сопряжения областей или разметки"
            checked += 1
    assert checked >= 5, f"проверено только {checked} согласованных пар"


def test_smoke_mismatched_pairs_are_not_exact():
    """Контроль остроты: рассогласованные пары НЕ дают машинной точности."""
    from minimal_kan.core.targets import get_target
    n = 10
    tgt = get_target("harm1d")
    res = lsq_fit_edge(C.cfg_B(n), lambda u: tgt(((u + 1) / 2).unsqueeze(-1)),
                       basis=MinimalSplineBasis(C.cfg_B(n)))
    print(f"\n[SMOKE] harm1d x B (рассогласованная): rmse={res.rmse:.3e}")
    assert res.rmse > 1e-6, "рассогласованная пара дала машинную точность"
