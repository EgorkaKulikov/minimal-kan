#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TP-1 .. TP-9: инварианты минимально-сплайнового базиса.

Независимые валидационные тесты.
Эталон требований — [внутр. документ] §6.

ПРИНЦИП. Тесты не переиспользуют внутренние величины реализации (кэш,
`_eval_core`, `diagnostics`). Величины d_j, a_j^N вычисляются заново в numpy
(`tp_common.d_and_aN`), классические B-сплайны — замкнутыми формулами
(`tp_common.wjB`), односторонние пределы — через `np.nextafter`, а НЕ через
служебный параметр `force_k` реализации (отступление O-4; отдельная проверка
в `test_deviations.py`).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import _helpers  # noqa: F401
import tp_common as C
from minimal_kan.core.minimal_spline_basis import (BasisConfig, MinimalSplineBasis,
                                  make_generating)

TOL_POU = 1e-11
TOL_SUPPORT = 1e-12
TOL_REPRO = 1e-11
TOL_C1 = 1e-11
TOL_D_AUTOGRAD = 1e-11
TOL_D_FD = 1e-7
TOL_BSPLINE = 1e-12
TOL_MODES = 1e-12
TOL_SHIFT = 1e-11


def _basis(cfg):
    with pytest.warns(None) if False else _nullctx():
        return MinimalSplineBasis(cfg)


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ======================================================================
#  Предварительно: сами порождающие (элементарная проверка перед всем)
# ======================================================================

def test_generating_functions_and_derivatives():
    """phi и phi' согласованы (аналитическая производная vs autograd)."""
    for cfg in (C.cfg_B(10), C.cfg_T(10, 2.0), C.cfg_Hpq(10, 1.0, 2.0)):
        gen = make_generating(cfg)
        t = torch.linspace(-1.0, 1.0, 37, dtype=torch.float64).requires_grad_(True)
        p = gen.phi(t, 0)
        d_an = gen.phi(t, 1)
        for i in range(3):
            g = torch.autograd.grad(p[:, i].sum(), t, retain_graph=True)[0]
            assert float((g - d_an[:, i]).abs().max()) < 1e-12, cfg.describe()


# ======================================================================
#  TP-1  разбиение единицы
# ======================================================================

@pytest.mark.parametrize("n", C.NS)
def test_tp1_partition_of_unity(n):
    """max_t |sum_j omega_j(t) - 1| <= 1e-11 для всех family.

    ВНИМАНИЕ (ложноположительный индикатор): этот тест выполняется
    автоматически при [phi]_0 == 1 и НЕ ловит разрушение базиса. Он
    оставлен только как обязательный пункт контракта; содержательные
    проверки — TP-3 и TP-9b.
    """
    for name, cfg in C.all_families(n) + C.stress_families(n):
        t = C.interior_points(cfg)
        W = C.W_impl(cfg, t)
        err = float(np.abs(W.sum(-1) - 1.0).max())
        assert err <= TOL_POU, f"{name} n={n}: pou_err={err:.3e}"


@pytest.mark.parametrize("n", (5, 20))
def test_tp1_at_nodes_and_right_end(n):
    """Разбиение единицы в узлах и в правом конце b (краевой случай D07-4)."""
    for name, cfg in C.all_families(n):
        nodes = C.uniform_nodes(cfg)
        t = nodes[(nodes >= cfg.a - 1e-15) & (nodes <= cfg.b + 1e-15)]
        W = C.W_impl(cfg, t)
        err = float(np.abs(W.sum(-1) - 1.0).max())
        assert err <= TOL_POU, f"{name} n={n} в узлах: {err:.3e}"


# ======================================================================
#  TP-2  носитель
# ======================================================================

@pytest.mark.parametrize("n", (5, 10, 20))
def test_tp2_support_outside_is_zero(n):
    """omega_j(t) = 0 при t вне [x_j, x_{j+3}] и ровно <= 3 ненулевых на точку."""
    for name, cfg in C.all_families(n) + C.stress_families(n):
        nodes = C.uniform_nodes(cfg)
        t = C.interior_points(cfg)
        W = C.W_impl(cfg, t)
        lo = nodes[np.arange(cfg.n + 2)]          # x_j
        hi = nodes[np.arange(cfg.n + 2) + 3]      # x_{j+3}
        outside = (t[:, None] < lo[None, :] - 1e-15) | (t[:, None] > hi[None, :] + 1e-15)
        err = float(np.abs(W * outside).max())
        assert err <= TOL_SUPPORT, f"{name} n={n}: вне носителя {err:.3e}"
        nnz = (np.abs(W) > TOL_SUPPORT).sum(-1)
        assert int(nnz.max()) <= 3, f"{name} n={n}: nnz_max={int(nnz.max())}"


@pytest.mark.parametrize("n", (5, 10, 20))
def test_tp2_support_endpoints_vanish(n):
    """omega_j(x_j) = 0 и omega_j(x_{j+3}^-) = 0 — проверка САМИХ формул.

    Правый конец берётся через np.nextafter (не через служебный force_k),
    поэтому проверка независима от внутреннего API реализации.
    """
    for name, cfg in C.all_families(n):
        nodes = C.uniform_nodes(cfg)
        worst = 0.0
        for jj in range(cfg.n + 2):
            xj, xj3 = nodes[jj], nodes[jj + 3]
            if cfg.a - 1e-15 <= xj <= cfg.b + 1e-15:
                v = C.W_impl(cfg, np.array([xj]))[0, jj]
                worst = max(worst, abs(float(v)))
            if cfg.a - 1e-15 <= xj3 <= cfg.b + 1e-15:
                tm = np.nextafter(xj3, -np.inf)
                v = C.W_impl(cfg, np.array([tm]))[0, jj]
                worst = max(worst, abs(float(v)))
        assert worst <= TOL_SUPPORT, f"{name} n={n}: концы носителя {worst:.3e}"


# ======================================================================
#  TP-3  воспроизведение компонент порождающей  (СОДЕРЖАТЕЛЬНЫЙ тест)
# ======================================================================

@pytest.mark.parametrize("n", C.NS)
def test_tp3_reproduction_of_generating_global(n):
    """max_i max_t |sum_j [a_j^N]_i omega_j(t) - [phi(t)]_i| / scale <= 1e-11.

    a_j^N вычисляется НЕЗАВИСИМО (numpy, формулы канона) в ГЛОБАЛЬНЫХ
    координатах. Это и есть тест, который ловит разрушение базиса, на
    которое разбиение единицы не реагирует.

    ОГРАНИЧЕНИЕ (дефект контракта D-12-1): только для конфигураций с
    умеренным АБСОЛЮТНЫМ параметром формы. Для H_{k,k} с k*|x| >> 1
    глобальные a_j^N в float64 не представимы (порядок e^{k|x|}) — см.
    `test_tp3_reproduction_local_coordinates`.
    """
    for name, cfg in C.all_families(n):
        gen = make_generating(cfg)
        nodes = C.uniform_nodes(cfg)
        _, AN, _, _ = C.d_and_aN(gen, nodes)          # (n+2, 3)
        t = C.interior_points(cfg)
        W = C.W_impl(cfg, t)                          # (T, n+2)
        got = W @ AN                                  # (T, 3)
        want = C.phi_np(gen, t, 0)                    # (T, 3)
        scale = max(1.0, float(np.abs(want).max()))
        err = float(np.abs(got - want).max()) / scale
        assert err <= TOL_REPRO, f"{name} n={n}: repro_err={err:.3e}"


@pytest.mark.parametrize("n", C.NS)
def test_tp3_reproduction_local_coordinates(n):
    """TP-3 в ЛОКАЛЬНЫХ координатах — форма, применимая ко ВСЕМУ
    рабочему диапазону, включая H_{k,k} с большим k.

    Для каждого интервала k и точки t из него:
        sum_{m=k-2}^{k} [a_m^{N,loc}]_i omega_m(t)  ==  [phi(t - x_k)]_i
    где a_m^{N,loc} посчитаны НЕЗАВИСИМО (numpy) в локальной координате
    u = t - x_k, той же, которую применяет реализация при shift=True.
    Коэффициенты берутся валидатором из своего расчёта, не из кэша.
    """
    h = C.h_of(n)
    for name, cfg in C.all_families(n) + C.stress_families(n):
        gen = make_generating(cfg)
        worst = 0.0
        for k in range(cfg.n):
            AN_loc, ck = C.local_aN(gen, cfg, k)          # (3,3), c_k
            t = cfg.a + h * (k + np.array([0.05, 0.3, 0.5, 0.77, 0.95]))
            W = C.W_impl(cfg, t)                          # (T, n+2)
            # ненулевые на интервале k: j = k-2, k-1, k  ->  jj = k, k+1, k+2
            vals = W[:, k:k + 3]                          # (T, 3)
            got = vals @ AN_loc                           # (T, 3)
            want = C.phi_np(gen, t - ck, 0)               # (T, 3)
            scale = max(1.0, float(np.abs(want).max()),
                        float(np.abs(AN_loc).max()))
            worst = max(worst, float(np.abs(got - want).max()) / scale)
        assert worst <= TOL_REPRO, f"{name} n={n}: repro_local={worst:.3e}"


# ======================================================================
#  TP-4  C^1-гладкость в узлах
# ======================================================================

@pytest.mark.parametrize("n", (5, 10, 20, 40))
def test_tp4_c1_continuity_at_nodes(n):
    """Скачок omega_j и omega_j' во внутренних узлах <= 1e-11 (относительно).

    Односторонние значения берутся в x_m и в np.nextafter(x_m, -inf):
    первое попадает в интервал m, второе — в интервал m-1, поэтому это
    ТОЧНЫЕ односторонние ветви с точностью до 1 ulp. Служебный параметр
    `force_k` реализации НЕ используется.
    """
    for name, cfg in C.all_families(n) + C.stress_families(n):
        nodes = C.uniform_nodes(cfg)
        inner = nodes[3:cfg.n + 2]                    # x_1 .. x_{n-1}
        left_pts = np.nextafter(inner, -np.inf)
        for dv in (0, 1):
            Wr = C.W_impl(cfg, inner, deriv=dv)
            Wl = C.W_impl(cfg, left_pts, deriv=dv)
            sc = np.maximum(1.0, np.maximum(np.abs(Wr), np.abs(Wl)))
            err = float((np.abs(Wr - Wl) / sc).max())
            assert err <= TOL_C1, f"{name} n={n} deriv={dv}: c1_jump={err:.3e}"


@pytest.mark.parametrize("n", (10, 20))
def test_tp4_second_derivative_jumps(n):
    """Контроль остроты TP-4: omega'' РАЗРЫВНА в узлах (иначе тест C^1 пуст).

    Если бы вторая производная была непрерывна, сплайн был бы C^2 и
    проверка C^1 ничего не различала бы. Здесь фиксируется, что скачок
    omega'' действительно есть — значит TP-4 нетривиален.
    """
    cfg = C.cfg_B(n)
    h = C.h_of(n)
    nodes = C.uniform_nodes(cfg)
    inner = nodes[3:cfg.n + 2]
    d = h * 1e-3
    Wl = C.W_impl(cfg, inner - d, deriv=1)
    Wl2 = C.W_impl(cfg, inner - 2 * d, deriv=1)
    Wr = C.W_impl(cfg, inner + d, deriv=1)
    Wr2 = C.W_impl(cfg, inner + 2 * d, deriv=1)
    dd_left = (Wl - Wl2) / d
    dd_right = (Wr2 - Wr) / d
    jump = float(np.abs(dd_right - dd_left).max())
    assert jump > 0.5 / h, f"omega'' не имеет скачка: {jump:.3e} (h={h:g})"


# ======================================================================
#  TP-5  производная
# ======================================================================

@pytest.mark.parametrize("n", (5, 10, 20, 40))
def test_tp5a_derivative_vs_autograd(n):
    """max |omega'^analyt - d/dt omega^autograd| <= 1e-11, поэлементно по j."""
    for name, cfg in C.all_families(n) + C.stress_families(n):
        b = MinimalSplineBasis(cfg)
        t = torch.as_tensor(C.interior_points(cfg), dtype=torch.float64
                            ).requires_grad_(True)
        W = b.basis(t)
        with torch.no_grad():
            Wd = b.basis(t.detach(), deriv=1)
        worst = 0.0
        for jj in range(cfg.n + 2):
            g = torch.autograd.grad(W[:, jj].sum(), t, retain_graph=True)[0]
            worst = max(worst, float((g - Wd[:, jj]).abs().max()))
        assert worst <= TOL_D_AUTOGRAD, f"{name} n={n}: autograd {worst:.3e}"


@pytest.mark.parametrize("n", (5, 10, 20))
def test_tp5b_derivative_vs_finite_differences(n):
    """Центральная разность eps=1e-6 вдали от узлов, допуск 1e-7."""
    eps = 1e-6
    for name, cfg in C.all_families(n) + C.stress_families(n):
        h = C.h_of(n)
        # точки в серединах интервалов: расстояние до узла >> eps
        k = np.arange(cfg.n)
        t = cfg.a + h * (k + 0.5)
        Wp = C.W_impl(cfg, t + eps)
        Wm = C.W_impl(cfg, t - eps)
        fd = (Wp - Wm) / (2.0 * eps)
        an = C.W_impl(cfg, t, deriv=1)
        err = float(np.abs(fd - an).max())
        assert err <= TOL_D_FD, f"{name} n={n}: fd {err:.3e}"


# ======================================================================
#  TP-6  совпадение с классическими квадратичными B-сплайнами
# ======================================================================

@pytest.mark.parametrize("n", C.NS)
def test_tp6_matches_classical_quadratic_bsplines(n):
    """family='B' даёт КЛАССИЧЕСКИЕ квадратичные B-сплайны (эталон wjB_*)."""
    cfg = C.cfg_B(n)
    t = C.interior_points(cfg)
    W = C.W_impl(cfg, t)
    Wref = C.wjB_matrix(t, cfg)
    err = float(np.abs(W - Wref).max())
    assert err <= TOL_BSPLINE, f"n={n}: |omega - omega^B| = {err:.3e}"


def test_tp6_reference_formulas_are_selfconsistent():
    """Эталон wjB сам корректен: сумма сдвигов == 1, значения в узлах 1/2."""
    t = np.linspace(0.0, 1.0, 401, endpoint=False)
    tot = sum(C.wjB(t, 0.0, 1.0 / 8, j) for j in range(-2, 8 + 2))
    assert float(np.abs(tot - 1.0).max()) < 1e-14
    # omega_j(x_{j+1}) = 1/2, omega_j(x_{j+2}) = 1/2 для квадратичного B-сплайна
    assert abs(float(C.wjB(np.array([1.0]), 0.0, 1.0, 0)[0]) - 0.5) < 1e-15
    assert abs(float(C.wjB(np.array([2.0]), 0.0, 1.0, 0)[0]) - 0.5) < 1e-15
    # максимум 3/4 в середине носителя
    assert abs(float(C.wjB(np.array([1.5]), 0.0, 1.0, 0)[0]) - 0.75) < 1e-15


# ======================================================================
#  TP-7  неотрицательность
# ======================================================================

@pytest.mark.parametrize("n", (5, 10, 20, 40))
def test_tp7_nonnegativity(n):
    """min omega_j >= -1e-12: H всегда; T при gamma*h < pi; B всегда."""
    cases = [("B", C.cfg_B(n)),
             ("T(gh=2)", C.cfg_T(n, 2.0)),
             ("T(gh=3)", C.cfg_T(n, 3.0)),
             ("H_kk(kh=2)", C.cfg_Hkk(n, 2.0)),
             ("H_kk(kh=3)", C.cfg_Hkk(n, 3.0)),
             ("H_pq(1,2)", C.cfg_Hpq(n, 1.0, 2.0))]
    for name, cfg in cases:
        t = C.interior_points(cfg, per_interval=np.linspace(0.0, 1.0, 25,
                                                            endpoint=False))
        W = C.W_impl(cfg, t)
        mn = float(W.min())
        assert mn >= -1e-12, f"{name} n={n}: min omega = {mn:.3e}"


def test_tp7_trig_threshold_independent_measurement():
    """Независимое измерение порога неотрицательности T_gamma (C-5 §4).

    Канон: gamma*h < pi необходимо и достаточно. Предварительный анализ зафиксировал
    4pi/3 ~ 4.18884. Здесь порог измеряется заново бисекцией.
    """
    n = 20

    def min_val(gh):
        cfg = C.cfg_T(n, gh)
        t = C.interior_points(cfg, per_interval=np.linspace(0, 1, 60,
                                                            endpoint=False))
        return float(C.W_impl(cfg, t).min())

    lo, hi = 3.0, 4.5
    assert min_val(lo) >= -1e-14
    assert min_val(hi) < -1e-6
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if min_val(mid) >= -1e-14:
            lo = mid
        else:
            hi = mid
    thr = 0.5 * (lo + hi)
    print(f"\n[TP-7] измеренный порог неотрицательности T: gamma*h = {thr:.6f}"
          f" = {thr/math.pi:.6f} * pi")
    # Достаточность условия канона (gamma*h < pi) подтверждается:
    assert thr > math.pi
    # Наблюдение предварительного анализа (4pi/3) воспроизводится:
    assert abs(thr - 4.0 * math.pi / 3.0) < 1e-3, thr


# ======================================================================
#  TP-8  dense == sparse (уровень базиса; уровень слоя — test_layer.py)
# ======================================================================

@pytest.mark.parametrize("n", (5, 20, 40))
def test_tp8_dense_equals_sparse_basis(n):
    """Плотный и разреженный выходы базиса согласованы, оба deriv."""
    for name, cfg in C.all_families(n) + C.stress_families(n):
        b = MinimalSplineBasis(cfg)
        t = torch.as_tensor(C.interior_points(cfg), dtype=torch.float64)
        for dv in (0, 1):
            with torch.no_grad():
                W = b.basis(t, deriv=dv)
                vals, idx = b.basis_sparse(t, deriv=dv)
                Wd = torch.zeros_like(W).scatter(-1, idx, vals)
            err = float((W - Wd).abs().max())
            assert err <= TOL_MODES, f"{name} n={n} deriv={dv}: {err:.3e}"


# ======================================================================
#  TP-9a / TP-9b  инвариантность к сдвигу и её нарушение
# ======================================================================

@pytest.mark.parametrize("n", (5, 10, 20))
def test_tp9a_shift_invariance(n):
    """shift=True и shift=False дают ОДИН базис для B, T_gamma, H_{k,k}."""
    cases = [("B", C.cfg_B(n, strict=False)),
             ("T(gh=2)", C.cfg_T(n, 2.0, strict=False)),
             ("H_kk(k=2)", BasisConfig("H", n=n, a=C.A, b=C.B, p=2.0, q=2.0,
                                       strict=False))]
    for name, base in cases:
        t = C.interior_points(base)
        W1 = C.W_impl(base.with_(shift=True), t)
        W0 = C.W_impl(base.with_(shift=False), t)
        err = float(np.abs(W1 - W0).max())
        assert err <= TOL_SHIFT, f"{name} n={n}: |shift-noshift| = {err:.3e}"


@pytest.mark.parametrize("pq", [(1.0, 2.0), (1.0, 3.0), (2.0, 5.0)])
def test_tp9b_shift_breaks_invariance_for_p_neq_q(pq):
    """H_{p,q}, p != q: сдвиг даёт ДРУГОЙ базис (расхождение > 1e-3).

    Это тест на то, что реализация НЕ маскирует ограничение семейства.
    Разбиение единицы при этом ОБЯЗАНО продолжать выполняться — что и
    делает его ложноположительным индикатором; фиксируем оба факта.
    """
    p, q = pq
    n = 10
    base = BasisConfig("H", n=n, a=C.A, b=C.B, p=p, q=q, strict=False)
    t = C.interior_points(base)
    W0 = C.W_impl(base.with_(shift=False), t)
    with pytest.warns(RuntimeWarning, match="W-3"):
        b1 = MinimalSplineBasis(base.with_(shift=True))
    W1 = C.W_impl(base.with_(shift=True), t, basis=b1)
    dev = float(np.abs(W1 - W0).max())
    pou1 = float(np.abs(W1.sum(-1) - 1.0).max())
    print(f"\n[TP-9b] p={p} q={q}: расхождение базисов {dev:.3e}, "
          f"pou при сдвиге {pou1:.3e}")
    assert dev > 1e-3, f"расхождение слишком мало: {dev:.3e}"
    # Ложноположительный индикатор: разбиение единицы проходит на ДРУГОМ базисе
    assert pou1 <= TOL_POU, f"pou при сдвиге {pou1:.3e}"


def test_tp9b_shifted_basis_fails_reproduction():
    """Дополнение к TP-9b: подменённый сдвигом базис ПРОВАЛИВАЕТ TP-3.

    Демонстрирует, что TP-3 действительно ловит молчаливую подмену базиса.
    """
    n = 10
    base = BasisConfig("H", n=n, a=C.A, b=C.B, p=1.0, q=2.0, strict=False)
    gen = make_generating(base)
    nodes = C.uniform_nodes(base)
    _, AN, _, _ = C.d_and_aN(gen, nodes)
    t = C.interior_points(base)
    with pytest.warns(RuntimeWarning):
        b1 = MinimalSplineBasis(base.with_(shift=True))
    W1 = C.W_impl(base.with_(shift=True), t, basis=b1)
    got = W1 @ AN
    want = C.phi_np(gen, t, 0)
    err = float(np.abs(got - want).max())
    print(f"\n[TP-9b/TP-3] repro_err подменённого базиса = {err:.3e}")
    assert err > 1e-3, f"TP-3 НЕ ловит подмену базиса: {err:.3e}"
