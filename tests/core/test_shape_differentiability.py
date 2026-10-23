#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V3: проверка заявления о дефекте контракта D-4 + требования D-1..D-3.

Независимые валидационные тесты.

ЗАЯВЛЕНИЕ АВТОРА (`src/implementation-notes.md` §5.1): пункт контракта D-4
(«`torch.autograd.grad(omega.sum(), gamma)` возвращает конечное НЕНУЛЕВОЕ
значение») сформулирован некорректно, поскольку из разбиения единицы
sum_j omega_j == 1 при ЛЮБОМ gamma градиент точно нулевой.

Здесь заявление проверяется независимо, и предлагается корректный функционал.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import conftest  # noqa: F401
import tp_common as C
from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis


def _trainable(cfg):
    return MinimalSplineBasis(cfg.with_(trainable_shape=True))


def _grad(cfg, functional):
    """d functional(W) / d s для всех параметров формы s."""
    b = _trainable(cfg)
    t = torch.as_tensor(C.interior_points(cfg), dtype=torch.float64)
    W = b.basis(t)
    val = functional(W)
    ps = {k: v for k, v in b.gen.shape_params().items()}
    gs = torch.autograd.grad(val, list(ps.values()), allow_unused=True)
    return {k: (None if g is None else float(g)) for k, g in zip(ps, gs)}, \
        float(val)


# ======================================================================
#  D-4 в формулировке контракта: sum_j omega_j
# ======================================================================

def test_v3_d4_as_written_is_degenerate():
    """D-4 «как написано» ДЕЙСТВИТЕЛЬНО вырожден: градиент точно нулевой.

    Заявление автора ПОДТВЕРЖДАЕТСЯ, если grad(sum omega) по s == 0 с
    точностью машинного нуля, ХОТЯ базис корректен (TP-1/TP-3 проходят).
    """
    for name, cfg in (("T(gh=2)", C.cfg_T(20, 2.0)),
                      ("H_kk(k=3)", C.cfg_Hkk_abs(20, 3.0)),
                      ("H_pq(1,2)", C.cfg_Hpq(20, 1.0, 2.0))):
        g, val = _grad(cfg, lambda W: W.sum())
        print(f"\n[V3/D-4 как написано] {name}: sum_j omega = {val:.15f}, "
              f"grad = {g}")
        for k, v in g.items():
            assert v is not None, f"{name}: градиент по {k} не прошёл (None)"
            assert abs(v) < 1e-9, \
                f"{name}: grad по {k} = {v:.3e}, НЕ близок к нулю — " \
                f"тогда разбиение единицы зависит от s (дефект базиса!)"


def test_v3_pou_holds_for_all_s_hence_gradient_must_be_zero():
    """Механизм: sum_j omega_j == 1 при ЛЮБОМ s -> производная тождественно 0.

    Проверяется прямым сканированием: разбиение единицы выполняется на
    сетке значений параметра формы, следовательно функционал sum_j omega_j
    КОНСТАНТЕН по s и D-4 «как написано» логически невыполним.
    """
    vals = []
    for gh in np.linspace(0.2, 3.0, 15):
        cfg = C.cfg_T(20, float(gh))
        W = C.W_impl(cfg, C.interior_points(cfg))
        vals.append(float(np.abs(W.sum(-1) - 1.0).max()))
    print(f"\n[V3] sum_j omega == 1 для 15 значений gamma*h in [0.2, 3.0]: "
          f"худшее отклонение {max(vals):.3e}")
    assert max(vals) <= 1e-11, \
        "разбиение единицы зависит от gamma — тогда D-4 имел бы смысл"


# ======================================================================
#  Предлагаемая корректная замена D-4'
# ======================================================================

def test_v3_d4_prime_sum_of_squares_is_informative():
    """D-4' (предложение): функционал sum_j omega_j^2 НЕ инвариантен к s.

    Проверяется, что (i) градиент конечен, (ii) НЕнулевой, (iii) численно
    согласуется с конечной разностью по s — то есть проверяет не только
    проходимость графа, но и ПРАВИЛЬНОСТЬ градиента.
    """
    def F(W):
        return (W ** 2).sum()

    cases = [("T", C.cfg_T(20, 2.0), "gamma"),
             ("H_kk", C.cfg_Hkk_abs(20, 3.0), "p"),
             ("H_pq", C.cfg_Hpq(20, 1.0, 2.0), "q")]
    for name, cfg, key in cases:
        g, val = _grad(cfg, F)
        assert g[key] is not None and np.isfinite(g[key])
        assert abs(g[key]) > 1e-6, f"{name}: grad по {key} = {g[key]:.3e} ~ 0"

        # конечная разность по тому же параметру
        eps = 1e-6
        def bump(delta):
            kw = {}
            if cfg.family == "T":
                kw["gamma"] = cfg.gamma + delta
            elif key == "p":
                kw["p"] = cfg.p + delta
                kw["q"] = cfg.q + delta      # H_{k,k}: p == q обязательно
            else:
                kw["q"] = cfg.q + delta
            c2 = cfg.with_(**kw)
            W = C.W_impl(c2, C.interior_points(cfg))
            return float((W ** 2).sum())

        fd = (bump(eps) - bump(-eps)) / (2 * eps)
        an = g[key] if not (cfg.family == "H" and key == "p") else \
            g["p"] + g["q"]     # при p==q варьируем оба
        relerr = abs(fd - an) / max(1.0, abs(fd))
        print(f"\n[V3/D-4'] {name}: F=sum omega^2 = {val:.6f}, "
              f"grad_{key}(autograd)={an:.6e}, ФР={fd:.6e}, "
              f"отн. расх. {relerr:.3e}")
        assert relerr < 1e-5, f"{name}: градиент по {key} НЕВЕРЕН"


def test_v3_d4_prime_alternative_weighted_functional():
    """Альтернатива D-4': линейный функционал с фиксированными весами.

    F(s) = sum_j c_j omega_j(t) при фиксированных c — это буквально
    edge-function. Именно её зависимость от s содержательна для обучения s.
    """
    torch.manual_seed(0)
    cfg = C.cfg_T(20, 2.0)
    b = _trainable(cfg)
    t = torch.as_tensor(C.interior_points(cfg), dtype=torch.float64)
    c = torch.randn(cfg.n_basis, dtype=torch.float64)
    W = b.basis(t)
    F = ((W @ c) ** 2).mean()
    g = torch.autograd.grad(F, b.gen.gamma)[0]
    print(f"\n[V3/D-4' alt] F = mean((sum_j c_j omega_j)^2) = {float(F):.6f}, "
          f"dF/dgamma = {float(g):.6e}")
    assert np.isfinite(float(g)) and abs(float(g)) > 1e-6


# ======================================================================
#  D-1 .. D-3: остальные требования §7 контракта
# ======================================================================

def test_v3_d3_cache_is_built_inside_graph():
    """D-3: при trainable_shape=True кэш пересобирается ВНУТРИ графа."""
    cfg = C.cfg_T(20, 2.0)
    b = _trainable(cfg)
    assert b.recompute_cache is True
    cch = b._cache()
    assert cch["inv_L"].requires_grad, "кэш вне графа: D-3 нарушен"
    # и обратно: при trainable_shape=False кэш — буферы вне графа
    b0 = MinimalSplineBasis(cfg)
    assert b0.recompute_cache is False
    assert not b0._cache()["inv_L"].requires_grad


def test_v3_d2_no_detach_in_shape_chain():
    """D-2: цепочка s -> d_j -> a_j^N -> omega_j без .detach()/округлений.

    Операциональная проверка: градиент по s доходит до КАЖДОЙ базисной
    функции по отдельности (а не только до агрегата).

    НАХОДКА (V3-бонус, второй ложноположительный индикатор):
    функционал sum_t omega_j(t) тоже НЕ годится для проверки
    дифференцируемости: на равномерной сетке для ВСЕХ внутренних j
    он тождественно равен 4.0 независимо от gamma (измерено:
    raw/diag-d2-grad-per-basis.txt), поэтому градиент точно нулевой на
    18 из 22 функций ПРИ КОРРЕКТНОЙ реализации. Поэтому здесь
    используется квадратичный функционал.
    """
    cfg = C.cfg_T(20, 2.0)
    b = _trainable(cfg)
    t = torch.as_tensor(C.interior_points(cfg), dtype=torch.float64)
    W = b.basis(t)
    nonzero, linear_nonzero = 0, 0
    for jj in range(cfg.n_basis):
        g_lin = torch.autograd.grad(W[:, jj].sum(), b.gen.gamma,
                                    retain_graph=True, allow_unused=True)[0]
        g_sq = torch.autograd.grad((W[:, jj] ** 2).sum(), b.gen.gamma,
                                   retain_graph=True, allow_unused=True)[0]
        assert g_lin is not None and g_sq is not None, \
            f"градиент по gamma НЕ ДОХОДИТ до omega_{jj-2} (дефект D-2)"
        if abs(float(g_sq)) > 1e-12:
            nonzero += 1
        if abs(float(g_lin)) > 1e-12:
            linear_nonzero += 1
    print(f"\n[V3/D-2] градиент по gamma НЕнулевой: "
          f"для sum omega_j^2 — {nonzero}/{cfg.n_basis}; "
          f"для sum omega_j — только {linear_nonzero}/{cfg.n_basis} "
          f"(второй ложноположительный индикатор)")
    assert nonzero == cfg.n_basis, \
        f"градиент по s теряется на {cfg.n_basis - nonzero} функциях"
    assert linear_nonzero < cfg.n_basis, \
        "sum_t omega_j оказался информативен — находка не воспроизводится"


def test_v3_sum_over_t_of_each_omega_is_gamma_independent():
    """Находка V3-бонус: sum_t omega_j == 4.0 тождественно по gamma.

    Второй ложноположительный индикатор того же типа, что разбиение
    единицы. Причина: на равномерной сетке все внутренние omega_j —
    сдвиги одной функции, а сумма по j равна 1 при любом gamma,
    поэтому каждый слагаемый = (точек на интервал) * 1 и от gamma не
    зависит. Любой тест дифференцируемости, основанный на ЛИНЕЙНОМ
    функционале от omega с равными весами, будет вырожден.
    """
    for gh in (1.0, 1.5, 2.0, 2.5, 3.0):
        cfg = C.cfg_T(20, gh)
        W = C.W_impl(cfg, C.interior_points(cfg))
        # точек на интервал: 4 (per_interval по умолчанию), носитель 3
        for jj in range(4, cfg.n_basis - 4):
            assert abs(float(W[:, jj].sum()) - 4.0) < 1e-12, (gh, jj)


def test_v3_d1_no_branching_on_shape_value():
    """D-1: нет ветвлений по ЗНАЧЕНИЮ s.

    Операциональная проверка: omega_j как функция s гладка — центральная
    разность по s согласуется с autograd в нескольких точках (наличие
    ветвления по значению s дало бы разрыв).
    """
    for gh0 in (0.5, 1.0, 2.0, 2.9):
        cfg = C.cfg_T(20, gh0)
        b = _trainable(cfg)
        t = torch.as_tensor(C.interior_points(cfg), dtype=torch.float64)
        W = b.basis(t)
        F = (W ** 2).sum()
        an = float(torch.autograd.grad(F, b.gen.gamma)[0])
        eps = 1e-6
        f = lambda d: float((C.W_impl(cfg.with_(gamma=cfg.gamma + d),
                                      C.interior_points(cfg)) ** 2).sum())
        fd = (f(eps) - f(-eps)) / (2 * eps)
        assert abs(fd - an) / max(1.0, abs(fd)) < 1e-5, (gh0, fd, an)


def test_v3_gradient_wrt_input_flows():
    """Дополнительно: градиент по ВХОДУ t проходит (нужно для обучения сети)."""
    for name, cfg in C.all_families(20):
        b = MinimalSplineBasis(cfg)
        t = torch.as_tensor(C.interior_points(cfg),
                            dtype=torch.float64).requires_grad_(True)
        W = b.basis(t)
        g = torch.autograd.grad(W.sum(), t)[0]
        # sum_j omega_j == 1 => градиент по t тоже нулевой (тот же механизм!)
        assert torch.isfinite(g).all()
        # содержательный функционал:
        t2 = t.detach().clone().requires_grad_(True)
        W2 = b.basis(t2)
        g2 = torch.autograd.grad((W2 ** 2).sum(), t2)[0]
        assert float(g2.abs().max()) > 1e-6, name
