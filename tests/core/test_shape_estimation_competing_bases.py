#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Раунд 2, ЧАСТЬ A: независимая валидация нового кода.

Независимые валидационные тесты. Проверяются `src/shape_estimation.py` и
`src/competing_bases.py`. Заявленные автором числа НЕ используются как вход
вычислений — только как объект сверки.

Принцип (как в раунде 1): не переиспользуются внутренние величины
реализации; сверки ведутся собственным кодом валидатора. Линейные
функционалы с равными весами (Σ_j ω_j ≡ 1, Σ_t ω_j ≡ const) для проверки
градиента НЕПРИГОДНЫ — это установленные ложноположительные индикаторы.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import _helpers  # noqa: F401
import tp_common as C
from minimal_kan.core.competing_bases import (ChebyshevEdgeBasis, FourierEdgeBasis,
                             SineEdgeBasis, StructuredKAN, StructuredKANLayer,
                             equalize_budget)
from minimal_kan.core.kan_model import MinimalSplineKAN
from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis
from minimal_kan.core.shape_estimation import (BoundedShape, ShapeRange, TrainableShapeKAN,
                              make_reparam_generating, two_stage_estimate,
                              verify_gradient_path)

torch.set_default_dtype(torch.float64)


def _pts(cfg, per=(0.13, 0.37, 0.62, 0.88)):
    h = (cfg.b - cfg.a) / cfg.n
    k = np.arange(cfg.n)
    return torch.as_tensor(
        (cfg.a + h * (k[:, None] + np.array(per)[None, :])).ravel())


# ======================================================================
#  A1. ЦЕЛОСТНОСТЬ ГРАДИЕНТНОГО ПУТИ θ -> γ -> d_j -> a_j^N -> ω_j
# ======================================================================

@pytest.mark.parametrize("fam,init", [("T", 2.0), ("H", 2.0)])
def test_a1_gradient_path_autograd_vs_finite_differences(fam, init):
    """Сверка autograd с центральной разностью на Σ_{j,t} ω_j².

    Собственная реализация валидатора: θ смещается вручную, базис
    пересобирается с нуля, разность считается в float64. Функционал
    квадратичный — линейные вырождены (дефект D-12-6).
    """
    n, h = 20, 2.0 / 20
    cfg = (BasisConfig("T", n, gamma=init / h) if fam == "T"
           else BasisConfig("H", n, p=init / h, q=init / h))
    rng = ShapeRange()
    gen = make_reparam_generating(cfg.with_(trainable_shape=True), rng)
    b = MinimalSplineBasis(cfg.with_(trainable_shape=True), gen)
    t = _pts(cfg)

    F = (b.basis(t) ** 2).sum()
    theta = gen.bounded.theta
    g_auto = float(torch.autograd.grad(F, theta)[0])

    def val(delta):
        g2 = make_reparam_generating(cfg.with_(trainable_shape=True), rng)
        with torch.no_grad():
            g2.bounded.theta.copy_(theta.detach() + delta)
        b2 = MinimalSplineBasis(cfg.with_(trainable_shape=True), g2)
        with torch.no_grad():
            return float((b2.basis(t) ** 2).sum())

    eps = 1e-6
    fd = (val(eps) - val(-eps)) / (2 * eps)
    rel = abs(g_auto - fd) / max(abs(fd), 1e-300)
    print(f"\n[A1] {fam}: autograd={g_auto:.8e} ФР={fd:.8e} отн={rel:.3e}")
    assert abs(g_auto) > 1e-8, f"{fam}: градиент по θ нулевой — путь разорван"
    assert rel < 1e-5, f"{fam}: градиент неверен, отн={rel:.3e}"


@pytest.mark.parametrize("fam", ["T", "H"])
def test_a1_gradient_reaches_every_basis_function(fam):
    """Градиент по θ доходит до КАЖДОЙ ω_j по отдельности (не только агрегата).

    Ловит частичное отсоединение: агрегат может иметь ненулевой градиент,
    даже если часть слагаемых отцеплена.
    """
    n, h = 20, 2.0 / 20
    cfg = (BasisConfig("T", n, gamma=2.0 / h) if fam == "T"
           else BasisConfig("H", n, p=2.0 / h, q=2.0 / h))
    gen = make_reparam_generating(cfg.with_(trainable_shape=True), ShapeRange())
    b = MinimalSplineBasis(cfg.with_(trainable_shape=True), gen)
    W = b.basis(_pts(cfg))
    nz = 0
    for jj in range(cfg.n_basis):
        g = torch.autograd.grad((W[:, jj] ** 2).sum(), gen.bounded.theta,
                                retain_graph=True, allow_unused=True)[0]
        assert g is not None, f"{fam}: градиент не доходит до ω_{jj-2}"
        if abs(float(g)) > 1e-12:
            nz += 1
    print(f"\n[A1] {fam}: ненулевой градиент у {nz}/{cfg.n_basis} функций")
    assert nz == cfg.n_basis, f"{fam}: путь разорван на {cfg.n_basis-nz} функциях"


def test_a1_cache_is_inside_graph_not_buffers():
    """Кэш (d_j, a_j^N, знаменатели) пересобирается ВНУТРИ графа."""
    h = 2.0 / 20
    cfg = BasisConfig("T", 20, gamma=2.0 / h).with_(trainable_shape=True)
    gen = make_reparam_generating(cfg, ShapeRange())
    b = MinimalSplineBasis(cfg, gen)
    assert b.recompute_cache is True
    cch = b._cache()
    for key in ("D0", "Dm1", "Dp1", "inv_L", "inv_M", "MxM", "inv_R"):
        assert cch[key].requires_grad, f"кэш '{key}' ВНЕ графа — путь разорван"
    # контроль: при trainable_shape=False кэш обязан быть буферами
    b0 = MinimalSplineBasis(BasisConfig("T", 20, gamma=2.0 / h))
    assert b0.recompute_cache is False
    assert not b0._cache()["inv_L"].requires_grad


def test_a1_linear_functionals_are_degenerate_as_expected():
    """Контроль остроты: линейные функционалы дают НОЛЬ при корректном коде.

    Подтверждает, что тест A1 не прошёл бы на вырожденной проверке.
    """
    h = 2.0 / 20
    cfg = BasisConfig("T", 20, gamma=2.0 / h).with_(trainable_shape=True)
    gen = make_reparam_generating(cfg, ShapeRange())
    b = MinimalSplineBasis(cfg, gen)
    W = b.basis(_pts(cfg))
    g_lin = float(torch.autograd.grad(W.sum(), gen.bounded.theta,
                                      retain_graph=True)[0])
    g_sq = float(torch.autograd.grad((W ** 2).sum(), gen.bounded.theta)[0])
    print(f"\n[A1] Σ_j ω_j: grad={g_lin:.3e} (обязан ~0); "
          f"Σ ω_j²: grad={g_sq:.3e}")
    assert abs(g_lin) < 1e-9, "линейный функционал НЕ вырожден — странно"
    assert abs(g_sq) > 1e-8


def test_a1_author_verify_function_agrees_with_validator():
    """Функция автора `verify_gradient_path` согласуется с моей проверкой."""
    for fam, cfg in (("T", BasisConfig("T", 20, gamma=2.0 / (2.0 / 20))),
                     ("H", BasisConfig("H", 20, p=2.0 / (2.0 / 20),
                                       q=2.0 / (2.0 / 20)))):
        r = verify_gradient_path(cfg)
        print(f"\n[A1] verify_gradient_path({fam}) -> {r}")
        assert r["rel_err"] < 1e-5, (fam, r)
        assert abs(r["grad"]) > 1e-8, (fam, r)


# ======================================================================
#  A2. РЕПАРАМЕТРИЗАЦИЯ ПРОТИВ ВЫРОЖДЕНИЯ
# ======================================================================

def test_a2_degenerate_region_unreachable_by_construction():
    """При θ = ±10^4 значение равно ровно lo / hi и НИКОГДА не выходит из (lo,hi)."""
    rng = ShapeRange()
    bs = BoundedShape(2.0, rng)
    for theta, expect in ((-1e4, rng.lo), (1e4, rng.hi)):
        with torch.no_grad():
            bs.theta.fill_(theta)
        v = float(bs())
        print(f"\n[A2] θ={theta:+.0e} -> γh={v!r}")
        assert abs(v - expect) < 1e-12, f"θ={theta}: {v} != {expect}"
        assert rng.lo - 1e-15 <= v <= rng.hi + 1e-15
    # плотный скан
    for theta in np.linspace(-500, 500, 4001):
        with torch.no_grad():
            bs.theta.fill_(float(theta))
        v = float(bs())
        assert rng.lo <= v <= rng.hi, (theta, v)
        assert v < math.pi, f"θ={theta}: γh={v} достигло области вырождения"


def test_a2_range_forbids_pi():
    """ShapeRange запрещает диапазон, включающий γh = π."""
    with pytest.raises(ValueError, match="pi|π"):
        ShapeRange(lo=0.01, hi=3.5)
    with pytest.raises(ValueError):
        ShapeRange(lo=1.0, hi=0.5)


def test_a2_no_branching_on_shape_value():
    """D-1: нет ветвлений по ЗНАЧЕНИЮ параметра — отображение гладкое.

    Проверка: вторая разность по θ мала (функция C²), значит разрывов
    производной (признак ветвления) нет.
    """
    rng = ShapeRange()
    bs = BoundedShape(2.0, rng)
    worst = 0.0
    for th in np.linspace(-6, 6, 200):
        vals = []
        for d in (-1e-4, 0.0, 1e-4):
            with torch.no_grad():
                bs.theta.fill_(float(th + d))
            vals.append(float(bs()))
        second = abs(vals[0] - 2 * vals[1] + vals[2]) / 1e-8
        worst = max(worst, second)
    print(f"\n[A2] макс |вторая разность| = {worst:.3e} (гладко => ограничено)")
    assert worst < 1.0, "обнаружен разрыв производной — возможно ветвление"


def test_a2_gate_range_T_clean_H_marginal_band():
    """Ни одно достижимое значение не отвергается gate'ом."""
    from minimal_kan.core.gate import run_gate
    bad = []
    for n in (10, 20, 40):
        h = 2.0 / n
        for v in np.linspace(ShapeRange().lo, ShapeRange().hi, 25):
            for cfg in (BasisConfig("T", n, gamma=float(v) / h),
                        BasisConfig("H", n, p=float(v) / h, q=float(v) / h)):
                r = run_gate(cfg)
                if not r.ok:
                    bad.append((n, float(v), cfg.family,
                                r.metrics.get("repro_err", float("nan"))))
    byfam = {"T": [x for x in bad if x[2] == "T"],
             "H": [x for x in bad if x[2] == "H"]}
    print(f"\n[A2/D-14-1] отвергнуто T: {len(byfam['T'])}/75, "
          f"H: {len(byfam['H'])}/75")
    for n_, v_, f_, r_ in byfam["H"]:
        print(f"     H n={n_} kh={v_:.4f} kappa={v_/(2.0/n_):.3f} repro={r_:.3e}")
    assert not byfam["T"], f"gate отверг достижимые значения T: {byfam['T']}"
    if byfam["H"]:
        worst = max(x[3] for x in byfam["H"])
        assert worst < 1e-9, f"отказ H НЕ маргинален ({worst:.3e})"
        assert len(byfam["H"]) <= 5, f"полоса шире ожидаемой: {len(byfam['H'])}/75"


def test_a2_sigmoid_gradient_vanishes_at_edges_measured():
    """ЧЕСТНАЯ ЦЕНА варианта (в): затухание градиента у границ — измеряем.

    Это НЕ дефект, но обязано быть названо: у границ dvalue/dθ падает
    экспоненциально, поэтому «остановка» у границы может быть артефактом
    затухания, а не оптимумом.
    """
    rng = ShapeRange()
    bs = BoundedShape(2.0, rng)
    rows = []
    for th in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
        with torch.no_grad():
            bs.theta.fill_(th)
        v = bs()
        g = float(torch.autograd.grad(v, bs.theta)[0])
        rows.append((th, float(v), g, bs.edge_proximity()))
    print("\n[A2] затухание градиента sigmoid:")
    for th, v, g, ep in rows:
        print(f"     θ={th:5.1f}  γh={v:.6f}  dγh/dθ={g:.3e}  edge_prox={ep:.4f}")
    assert rows[0][2] > 0.7, "градиент в центре должен быть ~ (hi-lo)/4"
    assert rows[-1][2] < 1e-3, "градиент у границы обязан затухать"
    ratio = rows[0][2] / rows[-1][2]
    print(f"     падение градиента центр/край: {ratio:.3e}")
    assert ratio > 1e3


def test_a2_edge_fraction_is_logged():
    """Доля шагов у границы логируется (`ShapeTrajectory.edge_fraction`)."""
    from minimal_kan.core.shape_estimation import ShapeTrajectory
    tr = ShapeTrajectory()
    for i in range(10):
        tr.record(i, 2.0, 20.0, 0.99 if i < 7 else 0.1, 1e-3)
    ef = tr.edge_fraction(thr=0.95)
    print(f"\n[A2] edge_fraction = {ef}")
    assert abs(ef - 0.7) < 1e-12, ef


# ======================================================================
#  A3/A5. БЮДЖЕТ ПАРАМЕТРОВ
# ======================================================================

@pytest.mark.parametrize("n", [5, 10, 20, 40])
def test_a5_parameters_per_edge_is_n_plus_2(n):
    """КЛЮЧЕВАЯ ПРАВКА РУКОПИСИ: на ребро ровно n+2 при w^b == 0.

    При n=5 это 7, при n=10 — 12. Проверяется для минимального сплайна
    и для всех трёх конкурентов.
    """
    m = MinimalSplineKAN([1, 1], BasisConfig("B", n), use_base=False)
    assert m.n_trainable() == n + 2, (n, m.n_trainable())
    for kind in ("fourier", "sine", "chebyshev"):
        nb = equalize_budget(n, kind)
        assert nb == n + 2, (kind, n, nb)
        s = StructuredKAN([1, 1], kind, nb, use_base=False)
        assert s.n_trainable() == n + 2, (kind, n, s.n_trainable())
    print(f"\n[A5] n={n}: параметров на ребро = {n+2} у всех 4 параметризаций")


def test_a5_twelve_belongs_to_n_ten_not_n_five():
    """Явная проверка утверждения о правке: 12 <-> n=10, 7 <-> n=5."""
    assert MinimalSplineKAN([1, 1], BasisConfig("B", 10),
                            use_base=False).n_trainable() == 12
    assert MinimalSplineKAN([1, 1], BasisConfig("B", 5),
                            use_base=False).n_trainable() == 7
    # n — число сеточных ИНТЕРВАЛОВ: узлов на [a,b] ровно n+1
    b = MinimalSplineBasis(BasisConfig("B", 5))
    inside = [float(x) for x in b.x if -1 - 1e-12 <= float(x) <= 1 + 1e-12]
    assert len(inside) == 6, inside
    print(f"\n[A5] n=5: 7 параметров, {len(inside)} узлов на [a,b] "
          f"(=n+1) => n есть число ИНТЕРВАЛОВ")


def test_a3_budget_equal_across_all_four_parametrizations():
    """Бюджет одинаков у всех 4 параметризаций при любой топологии."""
    for widths in ([1, 1], [2, 3, 1]):
        for n in (5, 10, 20):
            exp = sum(widths[i + 1] * widths[i] * (n + 2)
                      for i in range(len(widths) - 1))
            got = {"minimal": MinimalSplineKAN(widths, BasisConfig("B", n),
                                               use_base=False).n_trainable()}
            for kind in ("fourier", "sine", "chebyshev"):
                got[kind] = StructuredKAN(widths, kind, equalize_budget(n, kind),
                                          use_base=False).n_trainable()
            assert set(got.values()) == {exp}, (widths, n, got)


def test_a3_sigma_normalization_equalizes_initial_function():
    """σ_c/sqrt(n_basis) уравнивает НАЧАЛЬНУЮ ФУНКЦИЮ, а не искажает сравнение.

    Проверяется, что std начальной edge-function сопоставима у всех
    параметризаций. Механизм: у минимального сплайна разбиение единицы
    (Σω=1, 3 ненулевых), у глобальных базисов сумма n_basis независимых
    слагаемых => амплитуда росла бы как sqrt(n_basis).
    """
    n, t = 10, torch.linspace(-1, 1, 2001)
    stds = {}
    m = MinimalSplineKAN([1, 1], BasisConfig("B", n), use_base=False)
    m.reset_parameters(torch.Generator().manual_seed(3))
    with torch.no_grad():
        stds["minimal"] = float(m.layers[0].edge_functions(t).std())
    for kind in ("fourier", "sine", "chebyshev"):
        s = StructuredKAN([1, 1], kind, equalize_budget(n, kind),
                          use_base=False)
        s.reset_parameters(torch.Generator().manual_seed(3))
        with torch.no_grad():
            stds[kind] = float(s.layers[0].edge_functions(t).std())
    print(f"\n[A3] std начальной edge-function: "
          + "  ".join(f"{k}={v:.4f}" for k, v in stds.items()))
    hi, lo = max(stds.values()), min(stds.values())
    assert hi / lo < 4.0, f"начальные амплитуды несопоставимы: {stds}"


def test_a3_without_normalization_amplitudes_would_diverge():
    """Контроль: БЕЗ деления на sqrt(n_basis) амплитуды разошлись бы.

    Подтверждает, что нормировка решает реальную проблему, а не косметику.
    """
    n, t = 10, torch.linspace(-1, 1, 2001)
    s = StructuredKAN([1, 1], "chebyshev", equalize_budget(n, "chebyshev"),
                      use_base=False)
    s.reset_parameters(torch.Generator().manual_seed(3))
    with torch.no_grad():
        norm_std = float(s.layers[0].edge_functions(t).std())
        s.layers[0].coef.mul_(float(s.layers[0].basis.n_basis) ** 0.5)
        raw_std = float(s.layers[0].edge_functions(t).std())
    print(f"\n[A3] chebyshev: с нормировкой std={norm_std:.4f}, "
          f"без неё std={raw_std:.4f} (рост {raw_std/norm_std:.2f}x)")
    assert raw_std / norm_std > 3.0


# ======================================================================
#  A4. КОРРЕКТНОСТЬ РЕАЛИЗАЦИИ КОНКУРЕНТОВ
# ======================================================================

def test_a4_fourier_frequencies_are_on_k_pi_grid():
    """Частоты Fourier фиксированы на сетке kπ (в переменной s = нормированной).

    Ключ к справедливости E9: если бы сетка была плотнее/подстраивалась,
    сравнение было бы нечестным в пользу Fourier.
    """
    nb = 12
    fb = FourierEdgeBasis(nb, -1.0, 1.0, torch.float64)
    t = torch.linspace(-1, 1, 4001)
    B = fb(t)
    assert B.shape[-1] == nb
    # НЕЗАВИСИМАЯ сверка: каждый столбец обязан совпасть с sin/cos(k*pi*s)
    matched = 0
    for col in range(nb):
        y = B[:, col]
        for k in range(nb):
            if (float((y - torch.cos(k * math.pi * t)).abs().max()) < 1e-12
                    or float((y - torch.sin(k * math.pi * t)).abs().max()) < 1e-12):
                matched += 1
                break
    print(f"\n[A4] Fourier n_basis={nb}: n_harm={fb.n_harm}, "
          f"const={fb.has_const}; столбцов на сетке kπ: {matched}/{nb}")
    assert matched == nb, f"только {matched}/{nb} столбцов на сетке kπ"


def test_a4_sin8x_is_off_the_fourier_grid():
    """sin(8x) НЕ попадает в сетку частот Fourier => E0 ~ 1e-1.

    Цель на [0,1] по x; edge-функция работает по u = 2x-1, значит
    sin(8x) = sin(4u + 4) — частота 4 по u. Сетка Fourier: k*pi/2 по u,
    то есть 1.571, 3.142, 4.712, ... — 4.0 между узлами сетки.
    """
    nb = 12
    fb = FourierEdgeBasis(nb, -1.0, 1.0, torch.float64)
    u = torch.linspace(-1, 1, 4001)
    y = torch.sin(8.0 * ((u + 1.0) / 2.0))
    A = fb(u)
    c = torch.linalg.lstsq(A, y.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
    ue = torch.linspace(-1, 1, 8001)
    res = fb(ue) @ c - torch.sin(8.0 * ((ue + 1.0) / 2.0))
    rmse = float((res ** 2).mean().sqrt())
    print(f"\n[A4] sin(8x) в базисе Fourier(n_basis=12): E0 = {rmse:.3e}")
    assert rmse > 1e-2, f"sin(8x) неожиданно попал в сетку Fourier: {rmse:.3e}"


def test_a4_each_competitor_is_exact_on_own_territory():
    """Каждый конкурент достигает машинного пола на «своей» цели.

    Fourier: cos(pi*s); Sine: sin(pi*(s+1)/2); Chebyshev: T_3(s).
    Это проверка КОРРЕКТНОСТИ реализации, а не сравнение.
    """
    nb = 12
    res = {}
    cases = {
        "fourier": (FourierEdgeBasis(nb, -1.0, 1.0, torch.float64),
                    lambda u: torch.cos(math.pi * u)),
        "sine": (SineEdgeBasis(nb, -1.0, 1.0, torch.float64),
                 lambda u: torch.sin(0.5 * math.pi * (u + 1.0))),
        "chebyshev": (ChebyshevEdgeBasis(nb, -1.0, 1.0, torch.float64),
                      lambda u: 4 * u ** 3 - 3 * u),
    }
    for kind, (bas, f) in cases.items():
        u = torch.linspace(-1, 1, 4001)
        A, y = bas(u), f(u)
        c = torch.linalg.lstsq(A, y.unsqueeze(-1),
                               driver="gelsd").solution.squeeze(-1)
        ue = torch.linspace(-1, 1, 8001)
        rmse = float(((bas(ue) @ c - f(ue)) ** 2).mean().sqrt())
        res[kind] = rmse
        print(f"\n[A4] {kind} на своей территории: E0 = {rmse:.3e}")
        assert rmse < 1e-13, f"{kind}: не достигает машинного пола ({rmse:.3e})"
    assert all(v < 1e-13 for v in res.values())


def test_a4_chebyshev_recurrence_correct():
    """Независимая сверка Чебышёва с numpy.polynomial.chebyshev."""
    nb = 10
    cb = ChebyshevEdgeBasis(nb, -1.0, 1.0, torch.float64)
    u = torch.linspace(-1, 1, 501)
    B = cb(u).numpy()
    for k in range(nb):
        coef = np.zeros(nb); coef[k] = 1.0
        ref = np.polynomial.chebyshev.chebval(u.numpy(), coef)
        err = float(np.abs(B[:, k] - ref).max())
        assert err < 1e-12, f"T_{k}: расхождение {err:.3e}"
    print(f"\n[A4] Чебышёв T_0..T_{nb-1}: совпадает с numpy <1e-12")


def test_a4_competitors_have_no_partition_of_unity():
    """Контроль: у глобальных базисов НЕТ разбиения единицы.

    Это обоснование деления σ_c на sqrt(n_basis) (см. A3).
    """
    u = torch.linspace(-1, 1, 501)
    for kind, bas in (("fourier", FourierEdgeBasis(12, -1.0, 1.0, torch.float64)),
                      ("sine", SineEdgeBasis(12, -1.0, 1.0, torch.float64)),
                      ("chebyshev", ChebyshevEdgeBasis(12, -1.0, 1.0, torch.float64))):
        s = bas(u).sum(-1)
        dev = float((s - 1.0).abs().max())
        nnz = int((bas(u).abs() > 1e-12).sum(-1).max())
        print(f"\n[A4] {kind}: |Σ - 1|max = {dev:.3e}, ненулевых на точку = {nnz}")
        assert dev > 1e-2, f"{kind}: неожиданно есть разбиение единицы"
        assert nnz > 3, f"{kind}: базис локален?"


# ======================================================================
#  Двухэтапная оценка: отбор по ВАЛИДАЦИИ (проверка на утечку)
# ======================================================================

def test_two_stage_signature_has_no_test_split():
    """КРИТИЧНО (уровень библиотеки): тестовая выборка недоступна.

    `two_stage_estimate` получает только `fit_fn`, возвращающую ошибку,
    и не имеет доступа ни к каким выборкам. Значит утечка возможна
    ТОЛЬКО на уровне вызывающего кода — проверяется отдельно в
    внутренние материалы проверки (анализ `run_e8_shape.py`).
    """
    import inspect
    params = set(inspect.signature(two_stage_estimate).parameters)
    assert not any("test" in p for p in params), params
    assert "fit_fn" in params
    src = inspect.getsource(two_stage_estimate)
    for bad in ("x_test", "y_test", "rmse_test"):
        assert bad not in src, f"в теле встречается {bad} — возможна утечка"
    print(f"\n[E8] сигнатура: {sorted(params)}; тестовой выборки нет")


def test_two_stage_recovers_true_shape_parameter():
    """Двухэтапная оценка восстанавливает истинный γ из данных.

    Мой собственный `fit_fn`: прямое НК на ОТДЕЛЬНОЙ валидационной
    сетке (тестовая не создаётся вовсе). Цель sin(4u) при n=10
    отвечает γh = 4*0.2 = 0.8.
    """
    from minimal_kan.core.lsq_fit import lsq_fit_edge
    n = 10
    for true_gh, f in ((0.8, lambda u: torch.sin(4.0 * u)),
                       (1.2, lambda u: torch.sin(6.0 * u))):
        def fit_fn(cfg, _f=f):
            return lsq_fit_edge(cfg, _f, n_fit=1201, n_eval=1607,
                               gate=True).rmse
        r = two_stage_estimate("T", n=n, fit_fn=fit_fn)
        dev = abs(r.best_value - true_gh) / true_gh
        print(f"\n[E8] истинное γh={true_gh}: оценка {r.best_value:.5f}, "
              f"отклонение {dev:.2%}, оценок {r.n_evals}")
        assert dev < 0.05, f"γh={true_gh}: отклонение {dev:.2%}"


def test_two_stage_result_depends_on_data_not_on_answer():
    """Оценка следует ЗА ДАННЫМИ: разные цели -> разные γh*."""
    from minimal_kan.core.lsq_fit import lsq_fit_edge
    vals = []
    for f in (lambda u: torch.sin(2.0 * u), lambda u: torch.sin(10.0 * u)):
        def fit_fn(cfg, _f=f):
            return lsq_fit_edge(cfg, _f, n_fit=1201, n_eval=1607,
                               gate=True).rmse
        vals.append(two_stage_estimate("T", n=10, fit_fn=fit_fn).best_value)
    print(f"\n[E8] γh* для sin(2u) и sin(10u): {vals[0]:.4f} и {vals[1]:.4f}")
    assert abs(vals[0] - vals[1]) > 0.1, "оценка не зависит от данных"
