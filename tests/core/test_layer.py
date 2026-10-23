#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TP-8 (уровень слоя), TP-10 .. TP-14: слой, сеть, gate, воспроизводимость.

Независимые валидационные тесты.
Эталон требований — [внутр. документ] §6.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import conftest  # noqa: F401
import tp_common as C
from minimal_kan.core.gate import GateRejected, GateThresholds, run_gate
from minimal_kan.core.kan_layer import MinimalSplineKANLayer
from minimal_kan.core.kan_model import MinimalSplineKAN
from minimal_kan.core.minimal_spline_basis import (BasisConfig, MinimalSplineBasis,
                                  make_generating)
from minimal_kan.core.targets import get_target
from minimal_kan.core.training import TrainConfig, make_dataset, train_model


# ======================================================================
#  TP-8  dense == sparse на уровне слоя
# ======================================================================

@pytest.mark.parametrize("n", (5, 20, 40))
def test_tp8_layer_dense_equals_sparse(n):
    """Выход слоя не зависит от eval_mode ('dense' vs 'sparse')."""
    torch.manual_seed(0)
    for name, cfg in C.all_families(n):
        lay = MinimalSplineKANLayer(3, 2, cfg)
        z = torch.rand(17, 3, dtype=torch.float64) * 2 - 1
        with torch.no_grad():
            o_d = lay(z, mode="dense")
            o_s = lay(z, mode="sparse")
        err = float((o_d - o_s).abs().max())
        assert err <= 1e-12, f"{name} n={n}: dense-sparse {err:.3e}"


# ======================================================================
#  TP-10  бюджет параметров
# ======================================================================

@pytest.mark.parametrize("widths,n", [([1, 1], 10), ([2, 3, 1], 10),
                                      ([4, 5, 5, 1], 20)])
def test_tp10_parameter_budget_identical_across_families(widths, n):
    """Число обучаемых параметров = sum_l N_{l+1} N_l (n+2), одинаково для всех G."""
    expect = sum(widths[i + 1] * widths[i] * (n + 2) for i in range(len(widths) - 1))
    counts = {}
    for name, cfg in C.all_families(n):
        m = MinimalSplineKAN(widths, cfg, use_base=False)
        counts[name] = m.n_trainable()
        assert counts[name] == expect, f"{name}: {counts[name]} != {expect}"
    assert len(set(counts.values())) == 1, counts


def test_tp10_shape_params_are_not_trainable_in_round1():
    """A8: параметры формы s НЕ обучаемы по умолчанию (иначе бюджет разошёлся бы)."""
    for name, cfg in C.all_families(10):
        m = MinimalSplineKAN([1, 1], cfg)
        names = [k for k, p in m.named_parameters() if p.requires_grad]
        assert all("gamma" not in k and k.split(".")[-1] not in ("p", "q")
                   for k in names), (name, names)


def test_tp10_trainable_shape_adds_exactly_shape_params():
    """При trainable_shape=True добавляются РОВНО параметры формы (1 для T, 2 для H)."""
    n = 10
    base = C.cfg_T(n, 2.0)
    m0 = MinimalSplineKAN([1, 1], base, share_basis=True)
    m1 = MinimalSplineKAN([1, 1], base.with_(trainable_shape=True), share_basis=True)
    assert m1.n_trainable() - m0.n_trainable() == 1
    hb = C.cfg_Hpq(n, 1.0, 2.0)
    h0 = MinimalSplineKAN([1, 1], hb)
    h1 = MinimalSplineKAN([1, 1], hb.with_(trainable_shape=True))
    assert h1.n_trainable() - h0.n_trainable() == 2


# ======================================================================
#  TP-11  воспроизводимость по seed
# ======================================================================

def _train_once(family_cfg, seed, epochs=60):
    tcfg = TrainConfig(epochs=epochs, lr=2e-2, n_train=200, n_test=200,
                       init_seed=seed, log_every=0)
    tgt = get_target("harm1d")
    data = make_dataset(tgt, tcfg)
    model = MinimalSplineKAN([1, 1], family_cfg, use_base=False)
    return train_model(model, data, tcfg, init_seed=seed)


@pytest.mark.parametrize("n", (10,))
def test_tp11_bitwise_reproducibility_same_seed(n):
    """Два запуска с одним seed дают ПОБИТОВО одинаковый результат."""
    for name, cfg in C.all_families(n):
        r1 = _train_once(cfg, 7)
        r2 = _train_once(cfg, 7)
        assert r1.rmse_test.hex() == r2.rmse_test.hex(), \
            f"{name}: {r1.rmse_test!r} != {r2.rmse_test!r}"
        assert r1.linf_test == r2.linf_test


def test_tp11_different_seeds_give_different_results():
    """Контроль остроты TP-11: разные seed обязаны давать РАЗНЫЕ результаты.

    Иначе тест воспроизводимости прошёл бы и на реализации, игнорирующей seed.
    """
    cfg = C.cfg_B(10)
    r1, r2 = _train_once(cfg, 1), _train_once(cfg, 2)
    assert r1.rmse_test != r2.rmse_test


def test_tp11_dataset_does_not_depend_on_family():
    """A7 (однофакторность): выборка зависит только от data_seed."""
    tcfg = TrainConfig(n_train=64, n_test=64, log_every=0)
    tgt = get_target("harm1d")
    d1 = make_dataset(tgt, tcfg)
    d2 = make_dataset(tgt, tcfg)
    for a, b in zip(d1, d2):
        assert torch.equal(a, b)


def test_tp11_initialization_independent_of_call_order():
    """A7: инициализация зависит только от init_seed, не от истории RNG.

    Проверка: coef после reset_parameters(gen(seed)) идентичны независимо от
    того, сколько операций RNG выполнено ранее и в каком порядке перебираются
    семейства.
    """
    def coefs(cfg, seed, warmup):
        torch.manual_seed(999)
        for _ in range(warmup):
            torch.rand(13)
        m = MinimalSplineKAN([2, 1], cfg)
        m.reset_parameters(torch.Generator().manual_seed(seed))
        return m.layers[0].coef.detach().clone()

    for name, cfg in C.all_families(10):
        a = coefs(cfg, 5, 0)
        b = coefs(cfg, 5, 37)
        assert torch.equal(a, b), name
    # и сами коэффициенты одинаковы между семействами (единая схема)
    ref = coefs(C.cfg_B(10), 5, 0)
    for name, cfg in C.all_families(10):
        assert torch.equal(coefs(cfg, 5, 0), ref), name


# ======================================================================
#  TP-12  логирование доли клиппинга
# ======================================================================

def test_tp12_clip_fraction_is_logged_and_correct():
    """clip_fraction() не None, считается и численно верна."""
    cfg = C.cfg_B(10)
    m = MinimalSplineKAN([1, 1], cfg)
    m.reset_clip_stats()
    m.train()
    z = torch.tensor([[-3.0], [-0.5], [0.0], [0.5], [5.0]], dtype=torch.float64)
    m(z)
    fr = m.clip_fractions()
    assert fr is not None and "shared" in fr
    assert fr["shared"] is not None
    assert abs(fr["shared"] - 2.0 / 5.0) < 1e-12, fr


def test_tp12_clip_fraction_zero_before_any_call():
    """Никогда не None: до первой точки возвращается 0.0 (требование TP-12)."""
    m = MinimalSplineKAN([1, 1], C.cfg_B(10))
    m.reset_clip_stats()
    assert m.clip_fractions()["shared"] == 0.0


def test_tp12_clip_fraction_reported_in_train_result():
    """TrainResult несёт clip_fractions (иначе логирование бесполезно)."""
    r = _train_once(C.cfg_B(10), 3, epochs=5)
    assert r.clip_fractions and all(v is not None
                                    for v in r.clip_fractions.values())


# ======================================================================
#  TP-13  gate отвергает вырожденное
# ======================================================================

@pytest.mark.parametrize("mult", (1, 2, 3, 4))
def test_tp13_gate_rejects_trig_degenerate(mult):
    """gamma*h = m*pi отвергается gate'ом (m = 1..4)."""
    n = 20
    cfg = C.cfg_T(n, mult * math.pi)
    rep = run_gate(cfg)
    print(f"\n[TP-13] gamma*h={mult}*pi: {rep}")
    assert not rep.ok, f"gate ПРОПУСТИЛ gamma*h={mult}*pi: {rep}"


def test_tp13_gate_rejects_hyperbolic_without_shift():
    """H_{k,k} без сдвига при большом k отвергается (W-2)."""
    n = 40
    for k in (10, 20):
        cfg = BasisConfig("H", n=n, a=C.A, b=C.B, p=k, q=k, shift=False,
                          strict=False)
        rep = run_gate(cfg)
        print(f"\n[TP-13] H_{{{k},{k}}} shift=False: ok={rep.ok} "
              f"pou={rep.metrics.get('pou_err')}")
        assert not rep.ok, f"gate ПРОПУСТИЛ H_{k},{k} без сдвига: {rep}"


def test_tp13_gate_never_raises_on_failure_modes():
    """gate обязан выносить вердикт REJECT, а не падать исключением (F1/F2)."""
    for gh in (2 * math.pi, 4 * math.pi):
        rep = run_gate(C.cfg_T(20, gh))     # F1: nan
        assert not rep.ok


@pytest.mark.parametrize("pq", [(1.0, 2.0), (1.0, 3.0), (2.0, 5.0)])
def test_tp13_gate_rejects_shift_substituted_basis(pq):
    """Молчаливая подмена базиса сдвигом (H_{p,q}, p!=q) отсеивается gate'ом.

    ДЕФЕКТ D-12-2 ИСПРАВЛЕН (проверено валидатором, второй проход).
    Прежняя версия Q4 перевычисляла a_m^N в ТЕХ ЖЕ ЛОКАЛЬНЫХ
    координатах, что и сам базис (беря начало из кэша), и давала ~1e-15
    на подменённом базисе — то есть была близка к тавтологии, а отбраковка
    держалась исключительно на Q6. Теперь a_j^N строятся в ГЛОБАЛЬНЫХ
    координатах из узлов сетки, без кэша реализации.

    Проверяется: (i) gate отвергает; (ii) Q4 теперь СРАБАТЫВАЕТ и
    присутствует среди причин; (iii) его значение согласуется с НЕЗАВИСИМЫМ
    repro валидатора (глобальные координаты, собственный расчёт);
    (iv) разбиение единицы всё равно проходит (ложноположительный индикатор).
    Evidence: внутренние материалы проверки
    """
    p, q = pq
    cfg = BasisConfig("H", n=10, a=C.A, b=C.B, p=p, q=q, shift=True,
                      strict=False)
    with pytest.warns(RuntimeWarning):
        b = MinimalSplineBasis(cfg)
    rep = run_gate(cfg, basis=b)

    # НЕЗАВИСИМЫЙ repro валидатора (глобальные координаты, свой расчёт)
    gen = make_generating(cfg)
    _, AN, _, _ = C.d_and_aN(gen, C.uniform_nodes(cfg))
    t = C.interior_points(cfg)
    W = C.W_impl(cfg, t, basis=b)
    want = C.phi_np(gen, t, 0)
    sc = max(1.0, float(np.abs(want).max()), float(np.abs(AN).max()))
    indep = float(np.abs(W @ AN - want).max()) / sc

    print(f"\n[TP-13] H_({p},{q}) shift=True (подмена): gate.repro_err="
          f"{rep.metrics['repro_err']:.3e}, независимый repro={indep:.3e}")
    assert not rep.ok, "gate НЕ поймал молчаливую подмену базиса сдвигом"
    # (iv) ложноположительный индикатор по-прежнему проходит
    assert rep.metrics["pou_err"] <= 1e-11
    # (ii) D-12-2 исправлен: Q4 теперь ловит подмену
    assert rep.metrics["repro_err"] > 1e-3, \
        f"регрессия D-12-2: Q4 снова не ловит подмену базиса сдвигом"
    assert any("Q4" in r for r in rep.reasons), rep.reasons
    # (iii) значение gate согласуется с независимым расчётом валидатора
    assert abs(rep.metrics["repro_err"] - indep) / max(indep, 1e-300) < 0.05, \
        f"gate.repro_err={rep.metrics['repro_err']:.3e} расходится с " \
        f"независимым {indep:.3e}"
    # Q6 продолжает работать как второй, независимый барьер
    assert rep.metrics["c1_jump"] > 1e-3
    assert any("Q6" in r for r in rep.reasons), rep.reasons


# ======================================================================
#  TP-14  gate пропускает рабочее
# ======================================================================

def _working_range_configs():
    """Конфигурации §6 [внутр. документ] (рабочие диапазоны)."""
    out = []
    for n in (5, 10, 20, 40, 80):
        out.append((f"B n={n}", C.cfg_B(n)))
        for gh in (1e-2, 0.5, 1.0, 2.0, 3.0):
            out.append((f"T gh={gh} n={n}", C.cfg_T(n, gh)))
        for kh in (1e-2, 0.5, 1.0, 2.0, 3.0):
            out.append((f"H_kk kh={kh} n={n}", C.cfg_Hkk(n, kh)))
    for (p, q) in ((1.0, 5.0), (1.0, 2.0), (2.0, 5.0), (0.5, 3.0)):
        for n in (10, 20):
            out.append((f"H_pq({p},{q}) n={n}", C.cfg_Hpq(n, p, q)))
    return out


def test_tp14_gate_passes_all_working_range_configs():
    """Все конфигурации рабочего диапазона проходят gate."""
    bad = []
    for name, cfg in _working_range_configs():
        rep = run_gate(cfg)
        if not rep.ok:
            bad.append((name, rep.reasons, rep.metrics))
    for b in bad:
        print("\n[TP-14] REJECT:", b)
    assert not bad, f"gate отверг {len(bad)} рабочих конфигураций: " \
                    f"{[b[0] for b in bad]}"


def test_tp14_gate_symmetric_across_families():
    """проектное решение: gate применяется одинаково; для 'B' всегда проходит."""
    for n in (5, 20, 80):
        rep = run_gate(C.cfg_B(n))
        assert rep.ok and "pou_err" in rep.metrics and "repro_err" in rep.metrics


def test_tp14_gate_reject_is_actionable():
    """Отвергнутая конфигурация исключается из сравнения, а не «чинится»."""
    cfg = C.cfg_T(20, math.pi)
    rep = run_gate(cfg)
    assert not rep.ok
    with pytest.raises(GateRejected):
        rep.raise_if_rejected()


# ======================================================================
#  Дополнительно: однофакторность на уровне сети
# ======================================================================

def test_single_factor_only_generating_differs():
    """A7: два семейства при одном cfg отличаются ТОЛЬКО порождающей.

    Проверка: имена и формы всех обучаемых тензоров совпадают побайтово по
    структуре, а начальные значения — численно.
    """
    n = 10
    ms = {}
    for name, cfg in C.all_families(n):
        m = MinimalSplineKAN([2, 3, 1], cfg)
        m.reset_parameters(torch.Generator().manual_seed(11))
        ms[name] = m
    ref = ms["B"]
    ref_sig = [(k, tuple(p.shape)) for k, p in ref.named_parameters()]
    for name, m in ms.items():
        sig = [(k, tuple(p.shape)) for k, p in m.named_parameters()]
        assert sig == ref_sig, (name, sig, ref_sig)
        for (k1, p1), (k2, p2) in zip(m.named_parameters(),
                                      ref.named_parameters()):
            assert torch.equal(p1, p2), (name, k1)
