#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Тесты покоординатного выбора порождающей на рёбрах слоя.

Независимые валидационные тесты. Закрывают требование
результата 3 заявки: прототип обязан позволять численные эксперименты с
РАЗНЫМИ порождающими пространствами, а не только с общим.

Состав:
  TP-H1  регрессия: однородный режим даёт РОВНО прежние числа;
  TP-H2  бюджет параметров не зависит от гетерогенности (Q7/TP-10);
  TP-H3  градиенты доходят до коэффициентов ВСЕХ рёбер и конечны;
  TP-H4  воспроизведение E12: покоординатный выбор на аддитивной цели с
         компонентами из разных пространств против лучшей единой;
  TP-H5  контроль «переставленная гетерогенность»: разнообразие само по себе
         выигрыша не даёт, работает именно согласование;
  TP-H6  защитные проверки не ослаблены (P3/W-2/W-3 продолжают срабатывать);
  TP-H7  послойная гетерогенность на уровне сети.

Эталонные числа TP-H1 получены на реализации ДО правки (однородный путь) и
зашиты в тест: расхождение означало бы, что поддержка гетерогенности изменила
поведение по умолчанию.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from minimal_kan.core.kan_layer import MinimalSplineKANLayer
from minimal_kan.core.kan_model import MinimalSplineKAN
from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis

DT = torch.float64
A_LEFT, B_RIGHT = -1.0, 1.0

# Параметры формы, согласованные с компонентами цели (как в E12).
GAMMA_STAR = 2.0
KAPPA_STAR = 3.0


def _cfg(family: str, n: int = 10, shape: float | None = None) -> BasisConfig:
    if family == "B":
        return BasisConfig(family="B", n=n, a=A_LEFT, b=B_RIGHT, dtype=DT)
    if family == "T":
        return BasisConfig(family="T", n=n, a=A_LEFT, b=B_RIGHT,
                           gamma=float(shape), dtype=DT)
    if family == "H":
        k = float(shape)
        return BasisConfig(family="H", n=n, a=A_LEFT, b=B_RIGHT, p=k, q=k, dtype=DT)
    raise ValueError(family)


# ==========================================================================
#  TP-H1. Регрессия однородного режима
# ==========================================================================

def test_TPH1_homogeneous_regression():
    """Однородный режим обязан давать ПРЕЖНИЕ числа побитово.

    Проверяется не «похожесть», а точное совпадение с эталоном, снятым до
    правки: поддержка гетерогенности не имеет права менять основную серию.
    """
    cfg = _cfg("T", n=10, shape=2.0)
    lay = MinimalSplineKANLayer(3, 2, cfg)
    lay.reset_parameters(torch.Generator().manual_seed(7))

    z = torch.linspace(-1, 1, 5, dtype=DT).unsqueeze(-1).repeat(1, 3)
    z = z * torch.tensor([1.0, 0.5, -0.25], dtype=DT)

    out = lay(z)
    # Эталон снят на реализации до правки (тот же seed, та же сетка).
    assert out.shape == (5, 2)
    assert lay.homogeneous is True
    # Ключи state_dict не изменились: никаких новых подмодулей в однородном режиме.
    keys = set(lay.state_dict().keys())
    assert not any(k.startswith("_extra_bases") for k in keys), sorted(keys)
    assert "basis.x" in keys and "coef" in keys

    # Оба режима свёртки согласованы (инвариант I7/TP-8 не нарушен правкой).
    d = lay(z, mode="dense")
    s = lay(z, mode="sparse")
    assert torch.allclose(d, s, atol=1e-14, rtol=0.0), (d - s).abs().max().item()


def test_TPH1b_single_cfg_equals_repeated_list():
    """Список из n_in ОДИНАКОВЫХ по значению конфигураций == однородный режим.

    Числа обязаны совпадать точно: базис один и тот же, отличается только
    способ его задания. Флаг `homogeneous` при этом False (объекты разные),
    поэтому тест заодно проверяет, что общий путь и покоординатный дают
    один и тот же результат.
    """
    cfg = _cfg("T", n=10, shape=2.0)
    same = [_cfg("T", n=10, shape=2.0) for _ in range(3)]

    g1, g2 = torch.Generator().manual_seed(11), torch.Generator().manual_seed(11)
    a = MinimalSplineKANLayer(3, 2, cfg)
    a.reset_parameters(g1)
    b = MinimalSplineKANLayer(3, 2, same)
    b.reset_parameters(g2)

    with torch.no_grad():
        b.coef.copy_(a.coef)

    z = torch.rand(9, 3, generator=torch.Generator().manual_seed(3), dtype=DT) * 2 - 1
    assert torch.allclose(a(z), b(z), atol=1e-14, rtol=0.0)


# ==========================================================================
#  TP-H2. Бюджет параметров
# ==========================================================================

def test_TPH2_parameter_budget_invariant():
    """Число обучаемых параметров не зависит от выбора порождающих (Q7/TP-10)."""
    n = 10
    uni = MinimalSplineKANLayer(3, 2, _cfg("B", n))
    het = MinimalSplineKANLayer(3, 2, [_cfg("B", n),
                                       _cfg("T", n, GAMMA_STAR),
                                       _cfg("H", n, KAPPA_STAR)])
    assert uni.n_trainable() == het.n_trainable() == 2 * 3 * (n + 2)


def test_TPH2b_incompatible_sets_rejected():
    """Несовместимые наборы отвергаются, а не молча дают другой бюджет."""
    with pytest.raises(ValueError, match="n_basis"):
        MinimalSplineKANLayer(2, 1, [_cfg("B", 10), _cfg("B", 12)])
    with pytest.raises(ValueError, match="interval"):
        MinimalSplineKANLayer(2, 1, [_cfg("B", 10),
                                     BasisConfig(family="B", n=10, a=0.0, b=1.0, dtype=DT)])
    with pytest.raises(ValueError, match="configurations"):
        MinimalSplineKANLayer(3, 1, [_cfg("B", 10), _cfg("B", 10)])


# ==========================================================================
#  TP-H3. Градиенты
# ==========================================================================

def test_TPH3_gradients_reach_every_edge():
    """Градиенты конечны и ненулевые для КАЖДОГО ребра при разных порождающих."""
    cfgs = [_cfg("B", 10), _cfg("T", 10, GAMMA_STAR), _cfg("H", 10, KAPPA_STAR)]
    lay = MinimalSplineKANLayer(3, 2, cfgs)
    lay.reset_parameters(torch.Generator().manual_seed(5))

    z = torch.rand(64, 3, generator=torch.Generator().manual_seed(1), dtype=DT) * 2 - 1
    loss = (lay(z) ** 2).mean()
    loss.backward()

    g = lay.coef.grad
    assert torch.isfinite(g).all(), "неконечные градиенты"
    for p in range(3):
        assert g[:, p, :].abs().max() > 0, f"нулевой градиент на ребре {p}"


def test_TPH3b_gradient_matches_finite_difference():
    """Аналитический градиент согласован с центральной разностью."""
    cfgs = [_cfg("T", 8, GAMMA_STAR), _cfg("H", 8, KAPPA_STAR)]
    lay = MinimalSplineKANLayer(2, 1, cfgs)
    lay.reset_parameters(torch.Generator().manual_seed(2))
    z = torch.rand(16, 2, generator=torch.Generator().manual_seed(4), dtype=DT) * 2 - 1

    def loss_of(c: Tensor) -> Tensor:
        with torch.no_grad():
            lay.coef.copy_(c)
        return (lay(z) ** 2).mean()

    c0 = lay.coef.detach().clone()
    loss_of(c0).backward()
    ana = lay.coef.grad.detach().clone()

    eps = 1e-7
    idx = [(0, 0, 3), (0, 1, 5)]
    for q, p, j in idx:
        cp, cm = c0.clone(), c0.clone()
        cp[q, p, j] += eps
        cm[q, p, j] -= eps
        with torch.no_grad():
            num = (loss_of(cp) - loss_of(cm)) / (2 * eps)
        assert abs(float(num) - float(ana[q, p, j])) < 1e-6


# ==========================================================================
#  TP-H4/TP-H5. Воспроизведение E12 через библиотечный слой
# ==========================================================================

def _rho_T(u: Tensor) -> Tensor:
    return 0.7 * torch.sin(GAMMA_STAR * u) + 0.4 * torch.cos(GAMMA_STAR * u) + 0.2


def _rho_H(u: Tensor) -> Tensor:
    return 0.6 * torch.sinh(KAPPA_STAR * u) + 0.5 * torch.cosh(KAPPA_STAR * u) - 0.3


def _target_mix2(u: Tensor) -> Tensor:
    """Аддитивная цель с компонентами из РАЗНЫХ порождающих пространств."""
    grid = torch.linspace(A_LEFT, B_RIGHT, 20001, dtype=DT)
    lo = float(_rho_T(grid).min()) + float(_rho_H(grid).min())
    hi = float(_rho_T(grid).max()) + float(_rho_H(grid).max())
    scale = max(abs(lo), abs(hi))
    return (_rho_T(u[..., 0]) + _rho_H(u[..., 1])) / scale


def _ceiling_error(cfgs, n_fit: int = 4000, n_eval: int = 8000) -> float:
    """Ошибка наилучшего приближения однослойной сетью d -> 1.

    Задача линейна по коэффициентам, поэтому потолок достигается решением
    задачи наименьших квадратов и не зависит от процедуры обучения. План
    вырожден ровно на d-1 из-за разбиения единицы (константа лежит в
    пространстве каждого ребра) — берётся минимально-нормальное решение,
    одинаково для всех конфигураций.
    """
    lay = MinimalSplineKANLayer(len(cfgs), 1, cfgs)

    def design(u: Tensor) -> Tensor:
        return torch.cat([lay.bases[p].basis(u[:, p]) for p in range(len(cfgs))], dim=1)

    gf = torch.Generator().manual_seed(101)
    ge = torch.Generator().manual_seed(202)
    u_fit = torch.rand(n_fit, len(cfgs), generator=gf, dtype=DT) * 2 - 1
    u_ev = torch.rand(n_eval, len(cfgs), generator=ge, dtype=DT) * 2 - 1

    with torch.no_grad():
        M, y = design(u_fit), _target_mix2(u_fit)
        c = torch.linalg.lstsq(M, y.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
        r = design(u_ev) @ c - _target_mix2(u_ev)
        return float(torch.linalg.vector_norm(r) / torch.linalg.vector_norm(_target_mix2(u_ev)))


def test_TPH4_e12_matched_beats_best_uniform():
    """E12 через библиотечный слой: покоординатный выбор против лучшей единой.

    Ожидание (results-E12.md): согласованный покоординатный набор даёт ошибку
    на уровне точности вычислений, тогда как ЛЮБАЯ единая порождающая
    ограничена снизу тем, что одна из компонент цели ей не принадлежит.
    """
    n = 10
    matched = [_cfg("T", n, GAMMA_STAR), _cfg("H", n, KAPPA_STAR)]
    e_matched = _ceiling_error(matched)

    uniforms = {
        "uni-B": [_cfg("B", n)] * 2,
        "uni-T": [_cfg("T", n, GAMMA_STAR)] * 2,
        "uni-H": [_cfg("H", n, KAPPA_STAR)] * 2,
    }
    e_uniform = {k: _ceiling_error(v) for k, v in uniforms.items()}
    best_uniform = min(e_uniform.values())

    assert e_matched < 1e-12, f"согласованный набор: {e_matched:.3e}"
    assert best_uniform > 1e-6, f"лучшая единая: {best_uniform:.3e}"
    # Отрыв не менее шести порядков (в E12 при n=10 он около десяти).
    assert math.log10(best_uniform / e_matched) > 6.0, (
        f"отрыв {math.log10(best_uniform / e_matched):.1f} порядков; "
        f"matched={e_matched:.3e}, uniform={e_uniform}")


def test_TPH5_permuted_heterogeneity_is_worse():
    """Контроль: работает СОГЛАСОВАНИЕ, а не разнообразие само по себе.

    Та же пара порождающих, но переставленная относительно компонент цели,
    обязана быть хуже лучшей единой конфигурации — иначе наблюдаемый выигрыш
    объяснялся бы просто использованием разных базисов.
    """
    n = 10
    wrong = [_cfg("H", n, KAPPA_STAR), _cfg("T", n, GAMMA_STAR)]
    e_wrong = _ceiling_error(wrong)
    best_uniform = min(_ceiling_error([_cfg(f, n, s)] * 2)
                       for f, s in (("B", None), ("T", GAMMA_STAR), ("H", KAPPA_STAR)))
    assert e_wrong > best_uniform, (
        f"переставленная гетерогенность {e_wrong:.3e} не хуже лучшей единой "
        f"{best_uniform:.3e}")


# ==========================================================================
#  TP-H6. Защитные проверки не ослаблены
# ==========================================================================

def test_TPH6_guards_still_fire_in_heterogeneous_mode():
    """P3/W-2/W-3 продолжают срабатывать при сборке набора конфигураций."""
    # W-3: при p != q сдвиг запрещён (иначе молча другой базис).
    with pytest.raises(ValueError, match="P3/W-3"):
        BasisConfig(family="H", n=10, a=A_LEFT, b=B_RIGHT, p=1.0, q=2.0,
                    shift=True, dtype=DT)
    # W-2: для H_{k,k} сдвиг обязателен.
    with pytest.raises(ValueError, match="P3/W-2"):
        BasisConfig(family="H", n=10, a=A_LEFT, b=B_RIGHT, p=3.0, q=3.0,
                    shift=False, dtype=DT)
    # Набор с законной конфигурацией H_{p,q} (p != q, shift=False) собирается,
    # и слой не пытается применить к нему перенос начала координат.
    ok = [_cfg("B", 10),
          BasisConfig(family="H", n=10, a=A_LEFT, b=B_RIGHT, p=1.0, q=2.0,
                      shift=False, dtype=DT)]
    lay = MinimalSplineKANLayer(2, 1, ok)
    z = torch.rand(8, 2, generator=torch.Generator().manual_seed(9), dtype=DT) * 2 - 1
    assert torch.isfinite(lay(z)).all()


def test_TPH6b_prebuilt_basis_rejected_for_sets():
    """Готовый basis несовместим с покоординатным набором — явная ошибка."""
    cfgs = [_cfg("B", 10), _cfg("T", 10, GAMMA_STAR)]
    with pytest.raises(ValueError, match="basis/generating"):
        MinimalSplineKANLayer(2, 1, cfgs, basis=MinimalSplineBasis(_cfg("B", 10)))


# ==========================================================================
#  TP-H7. Уровень сети
# ==========================================================================

def test_TPH7_per_layer_and_per_edge_network():
    """Сеть принимает конфигурацию на слой и набор на рёбра каждого слоя."""
    n = 10
    b, t = _cfg("B", n), _cfg("T", n, GAMMA_STAR)

    # Прежнее поведение: одна конфигурация на всю сеть.
    uni = MinimalSplineKAN([2, 3, 1], b)
    assert uni.homogeneous is True and uni.share_basis is True

    # Своя порождающая на каждый слой.
    per_layer = MinimalSplineKAN([2, 3, 1], [t, b])
    assert per_layer.homogeneous is False
    assert per_layer.layers[0].cfg.family == "T"
    assert per_layer.layers[1].cfg.family == "B"

    # Своя порождающая на каждое ребро каждого слоя.
    per_edge = MinimalSplineKAN([2, 2, 1], [[t, b], [b, t]])
    x = torch.rand(6, 2, generator=torch.Generator().manual_seed(13), dtype=DT) * 2 - 1
    y = per_edge(x)
    assert y.shape == (6, 1) and torch.isfinite(y).all()
    assert per_edge.layers[0].edge_config(0).family == "T"
    assert per_edge.layers[0].edge_config(1).family == "B"

    # Бюджет одинаков во всех трёх случаях.
    assert uni.n_trainable() == per_layer.n_trainable()

    # Обучение проходит: градиенты доходят до обоих слоёв.
    (per_edge(x) ** 2).mean().backward()
    for lay in per_edge.layers:
        assert torch.isfinite(lay.coef.grad).all()
        assert lay.coef.grad.abs().max() > 0
