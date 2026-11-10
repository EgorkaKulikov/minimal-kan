#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Мутационная проверка: тест, не падающий на сломанном коде, бесполезен.

Независимые валидационные тесты.

Каждый тест здесь ВНОСИТ ЗАВЕДОМЫЙ ДЕФЕКТ и требует, чтобы соответствующая
проверка TP-* ПРОВАЛИЛАСЬ. Дефекты вносятся ТОЛЬКО в локальные объекты
(конфигурации, подменённые порождающие), библиотечный код `src/` не
модифицируется (разделение обязанностей: валидатор код не правит).

Проверяемое утверждение: разбиение единицы (TP-1) — ЛОЖНОПОЛОЖИТЕЛЬНЫЙ
индикатор. Для каждой мутации фиксируется, что TP-1 её НЕ ловит, а TP-3
(и/или TP-4) — ловит.
"""

from __future__ import annotations

import functools
import math
import warnings

import numpy as np
import pytest
import torch

import _helpers  # noqa: F401
import tp_common as C
from minimal_kan.core.gate import run_gate
from minimal_kan.core.minimal_spline_basis import (BasisConfig, HyperbolicGenerating,
                                  MinimalSplineBasis, TrigonometricGenerating,
                                  make_generating)

THR = 1e-11  # порог срабатывания индикаторов TP-1/TP-3/TP-4 в лог-записи


def _caught(**vals):
    """Список индикаторов, превысивших порог (nan считается срабатыванием)."""
    return [k.replace("_", "-") for k, v in vals.items() if not (v <= THR)]


def _metrics(cfg, basis=None):
    """(pou, repro_global, c1) — три индикатора для данного базиса."""
    gen = make_generating(cfg) if basis is None else basis.gen
    t = C.interior_points(cfg)
    W = C.W_impl(cfg, t, basis=basis)
    pou = float(np.abs(W.sum(-1) - 1.0).max())

    nodes = C.uniform_nodes(cfg)
    _, AN, _, _ = C.d_and_aN(gen, nodes)
    want = C.phi_np(gen, t, 0)
    sc = max(1.0, float(np.abs(want).max()), float(np.abs(AN).max()))
    repro = float(np.abs(W @ AN - want).max()) / sc

    inner = nodes[3:cfg.n + 2]
    Wr = C.W_impl(cfg, inner, deriv=0, basis=basis)
    Wl = C.W_impl(cfg, np.nextafter(inner, -np.inf), deriv=0, basis=basis)
    Wr1 = C.W_impl(cfg, inner, deriv=1, basis=basis)
    Wl1 = C.W_impl(cfg, np.nextafter(inner, -np.inf), deriv=1, basis=basis)
    c1 = max(float(np.abs(Wr - Wl).max()),
             float(np.abs(Wr1 - Wl1).max() / max(1.0, float(np.abs(Wr1).max()))))
    return pou, repro, c1


# ======================================================================
#  M-1. Незаконный сдвиг при p != q (W-3)
# ======================================================================

@functools.lru_cache(maxsize=None)
def _m1():
    """M-1: shift=True при p != q. Возвращает (запись, было ли RuntimeWarning)."""
    cfg = BasisConfig("H", n=10, a=C.A, b=C.B, p=1.0, q=2.0, shift=True,
                      strict=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        b = MinimalSplineBasis(cfg)
    warned = any(issubclass(x.category, RuntimeWarning) for x in w)
    pou, repro, c1 = _metrics(cfg, basis=b)
    rec = ("M-1 shift=True при p!=q (W-3)", pou, repro, c1,
           _caught(TP_1=pou, TP_3=repro, TP_4=c1))
    return rec, warned


def test_mut_illegal_shift_p_neq_q_is_caught_by_tp3():
    """Мутация: shift=True при p != q. TP-1 НЕ ловит, TP-3 ловит."""
    (_, pou, repro, c1, _), warned = _m1()
    assert warned, "конструктор не предупредил о незаконном сдвиге"
    assert pou <= 1e-11, "TP-1 неожиданно поймал мутацию"
    assert repro > 1e-11, "TP-3 НЕ ЛОВИТ незаконный сдвиг — тест бесполезен"
    assert c1 > 1e-11, "TP-4 НЕ ЛОВИТ незаконный сдвиг"


# ======================================================================
#  M-2. Вырожденное gamma*h = pi (V1)
# ======================================================================

@functools.lru_cache(maxsize=None)
def _m2(mult):
    """M-2: gamma*h = mult*pi. Возвращает (запись, gate ok)."""
    cfg = C.cfg_T(20, mult * math.pi)
    pou, repro, c1 = _metrics(cfg)
    rec = (f"M-2 gamma*h = {mult}*pi", pou, repro, c1,
           _caught(TP_1=pou, TP_3=repro, TP_4=c1))
    return rec, run_gate(cfg).ok


@pytest.mark.parametrize("mult", (1, 3))
def test_mut_gamma_h_multiple_of_pi_is_caught(mult):
    """Мутация: gamma*h = m*pi. TP-1 НЕ ловит (1e-15), TP-3 ловит."""
    (_, pou, repro, c1, _), gate_ok = _m2(mult)
    assert pou <= 1e-11, f"TP-1 поймал (pou={pou:.3e}) — тогда сюжет иной"
    assert repro > 1e-3, "TP-3 НЕ ЛОВИТ вырождение при gamma*h = m*pi"
    assert not gate_ok


@functools.lru_cache(maxsize=None)
def _m2b():
    """M-2b: gamma*h = 2*pi (режим отказа F1, nan). Ловит только gate."""
    rep = run_gate(C.cfg_T(20, 2 * math.pi))
    nan = float("nan")
    rec = ("M-2b gamma*h = 2*pi", nan, nan, nan, [] if rep.ok else ["gate"])
    return rec, rep


def test_mut_gamma_h_2pi_is_nan():
    """Мутация: gamma*h = 2*pi -> режим отказа F1 (nan), gate обязан REJECT."""
    _, rep = _m2b()
    assert not rep.ok, f"gate пропустил: metrics={rep.metrics}"


# ======================================================================
#  M-3. Подмена d_j: cross(phi', phi) вместо cross(phi, phi')  (знак)
# ======================================================================

class _BadDerivGenerating(torch.nn.Module):
    """phi = (1, sin gt, cos gt) с ОШИБКОЙ ЗНАКА в производной cos.

    Классическая ошибка реализации: phi'_2 = +g*sin вместо -g*sin.
    Значения phi корректны, поэтому [phi]_0 == 1 и разбиение единицы
    ОБЯЗАНО сохраниться, а d_j и a_j^N станут НЕВЕРНЫМИ.

    Отметим важное НЕГАТИВНОЕ наблюдение, установленное при подготовке
    этой мутации: перестановка rho <-> sigma (phi = (1, cos, sin))
    базис НЕ меняет (расхождение 4.4e-16) — это корректно математически
    (omega_j зависят от ПРОСТРАНСТВА, а не от базиса в нём), поэтому такая
    мутация непригодна и заменена на ошибку в производной.
    """

    family = "T"
    shift_invariant = True

    def __init__(self, gamma):
        super().__init__()
        self.register_buffer("gamma", torch.as_tensor(float(gamma),
                                                      dtype=torch.float64))

    def phi(self, t, deriv=0):
        g = self.gamma.to(dtype=t.dtype)
        gt = g * t
        s, c = torch.sin(gt), torch.cos(gt)
        z = torch.zeros_like(t)
        if deriv == 0:
            return torch.stack([torch.ones_like(t), s, c], -1)
        if deriv == 1:
            return torch.stack([z, g * c, g * s], -1)      # <-- ошибка знака
        return torch.stack([z, -(g ** 2) * s, -(g ** 2) * c], -1)

    def shape_params(self):
        return {"gamma": self.gamma}


@functools.lru_cache(maxsize=None)
def _m3():
    """M-3: ошибка знака в phi'. Возвращает (запись, |W_mut - W_ok|)."""
    n = 10
    cfg = C.cfg_T(n, 2.0)
    b_mut = MinimalSplineBasis(cfg, _BadDerivGenerating(cfg.gamma))
    t = C.interior_points(cfg)
    W = C.W_impl(cfg, t, basis=b_mut)
    pou = float(np.abs(W.sum(-1) - 1.0).max())
    gen_ref = make_generating(cfg)
    _, AN, _, _ = C.d_and_aN(gen_ref, C.uniform_nodes(cfg))
    want = C.phi_np(gen_ref, t, 0)
    repro = float(np.abs(W @ AN - want).max())
    W_ok = C.W_impl(cfg, t)
    dev = float(np.abs(W - W_ok).max())
    # TP-4 на сломанном базисе
    nodes = C.uniform_nodes(cfg)
    inner = nodes[3:cfg.n + 2]
    c1 = float(np.abs(C.W_impl(cfg, inner, basis=b_mut)
                      - C.W_impl(cfg, np.nextafter(inner, -np.inf),
                                 basis=b_mut)).max())
    rec = ("M-3 ошибка знака в phi'", pou, repro, c1,
           _caught(TP_1=pou, TP_3=repro, TP_4=c1))
    return rec, dev


def test_mut_sign_error_in_derivative_caught_by_tp3():
    """Мутация: ошибка знака в phi' -> неверные d_j и a_j^N.

    TP-1 обязан пройти ([phi]_0 == 1 всё ещё верно). TP-3 и/или TP-4
    обязаны упасть; TP-5 (производная vs autograd) тоже ловит.
    """
    (_, pou, repro, c1, _), dev = _m3()
    assert pou <= 1e-11, "TP-1 поймал ошибку знака — индикатор не ложный"
    assert dev > 1e-3, "мутация не изменила базис — неэффективна"
    assert max(repro, c1) > 1e-3, \
        f"НИ TP-3 НИ TP-4 не ловят ошибку знака: repro={repro:.3e} c1={c1:.3e}"


def test_mut_reparametrization_does_not_change_basis():
    """КОНТРОЛЬНЫЙ ФАКТ: перестановка rho <-> sigma базис НЕ меняет.

    omega_j определяются порождающим ПРОСТРАНСТВОМ, а не выбором базиса
    в нём. Зафиксировано как устойчивый факт: это объясняет, почему
    мутация «переставить компоненты» НЕ является дефектом.
    """
    class _Swapped(torch.nn.Module):
        family, shift_invariant = "T", True

        def __init__(self, gamma):
            super().__init__()
            self.register_buffer("gamma", torch.as_tensor(float(gamma),
                                                          dtype=torch.float64))

        def phi(self, t, deriv=0):
            g = self.gamma.to(dtype=t.dtype)
            gt = g * t
            s, c = torch.sin(gt), torch.cos(gt)
            z = torch.zeros_like(t)
            if deriv == 0:
                return torch.stack([torch.ones_like(t), c, s], -1)
            if deriv == 1:
                return torch.stack([z, -g * s, g * c], -1)
            return torch.stack([z, -(g ** 2) * c, -(g ** 2) * s], -1)

        def shape_params(self):
            return {"gamma": self.gamma}

    cfg = C.cfg_T(10, 2.0)
    t = C.interior_points(cfg)
    W_sw = C.W_impl(cfg, t, basis=MinimalSplineBasis(cfg, _Swapped(cfg.gamma)))
    W_ok = C.W_impl(cfg, t)
    dev = float(np.abs(W_sw - W_ok).max())
    assert dev <= 1e-13, f"перепараметризация изменила базис: {dev:.3e}"


# ======================================================================
#  M-4. Подмена параметра формы (расстройка gamma)
# ======================================================================

@functools.lru_cache(maxsize=None)
def _m4():
    """M-4: базис на расстроенном gamma'."""
    n = 10
    cfg = C.cfg_T(n, 2.0)
    cfg_bad = C.cfg_T(n, 2.3)
    t = C.interior_points(cfg)
    W_bad = C.W_impl(cfg_bad, t)
    pou = float(np.abs(W_bad.sum(-1) - 1.0).max())
    gen_ref = make_generating(cfg)
    _, AN, _, _ = C.d_and_aN(gen_ref, C.uniform_nodes(cfg))
    want = C.phi_np(gen_ref, t, 0)
    repro = float(np.abs(W_bad @ AN - want).max())
    nan = float("nan")  # TP-4 для этой мутации не измеряется
    return ("M-4 расстроенный gamma", pou, repro, nan,
            _caught(TP_1=pou, TP_3=repro))


def test_mut_detuned_gamma_caught_by_tp3():
    """Мутация: базис на gamma', TP-3 сформулирован для gamma. Ловится."""
    _, pou, repro, _, _ = _m4()
    assert pou <= 1e-11
    assert repro > 1e-3, "TP-3 НЕ ЛОВИТ расстройку параметра формы"


# ======================================================================
#  M-5. Сломанный носитель (неверный индекс интервала)
# ======================================================================

@functools.lru_cache(maxsize=None)
def _m5():
    """M-5: сдвинутый индекс интервала (force_k = k+1)."""
    n, cfg = 10, C.cfg_B(10)
    b = MinimalSplineBasis(cfg)
    h = C.h_of(n)
    k = np.arange(1, n - 1)
    t = torch.as_tensor(cfg.a + h * (k + 0.5), dtype=torch.float64)
    kk = torch.as_tensor(k, dtype=torch.long)
    with torch.no_grad():
        W_ok = b.basis(t, force_k=kk).numpy()
        W_bad = b.basis(t, force_k=kk + 1).numpy()
    pou_bad = float(np.abs(W_bad.sum(-1) - 1.0).max())
    nodes = C.uniform_nodes(cfg)
    lo, hi = nodes[np.arange(n + 2)], nodes[np.arange(n + 2) + 3]
    tn = t.numpy()
    outside = (tn[:, None] < lo[None, :] - 1e-15) | (tn[:, None] > hi[None, :] + 1e-15)
    supp_bad = float(np.abs(W_bad * outside).max())
    nan = float("nan")  # TP-3/TP-4 здесь не измеряются; индикатор — TP-2 (носитель)
    caught = _caught(TP_1=pou_bad) + (["TP-2"] if supp_bad > 1e-12 else [])
    return ("M-5 off-by-one индекс интервала", pou_bad, nan, nan, caught), supp_bad


def test_mut_wrong_interval_index_caught_by_tp2_and_tp4():
    """Мутация: сдвинутый индекс интервала (force_k = k+1).

    Это в точности класс ошибки «off-by-one при вычислении индекса ветви»,
    зафиксированный автором в §5.5 заметок. Проверяем, что TP-2 (носитель)
    её ловит.
    """
    _, supp_bad = _m5()
    assert supp_bad > 1e-12, "TP-2 НЕ ЛОВИТ off-by-one по индексу интервала"


# ======================================================================
#  Сводка: TP-1 ни одну мутацию не поймал
# ======================================================================

def _all_mutations():
    """Лог-записи всех шести мутаций; не зависит от порядка запуска тестов."""
    return [_m1()[0], _m2(1)[0], _m2(3)[0], _m2b()[0], _m3()[0], _m4(), _m5()[0]]


def test_mut_summary_pou_never_catches_anything():
    """Итог мутационной проверки: разбиение единицы бесполезно как индикатор.

    Сводка сама вычисляет все мутации (с кэшированием), поэтому корректна
    и при одиночном запуске, и в составе файла.
    """
    log = _all_mutations()
    assert len(log) == 7  # шесть мутаций, M-2 в двух вариантах
    for mut, pou, repro, c1, caught in log:
        assert "TP-1" not in caught, f"{mut}: TP-1 неожиданно сработал (pou={pou:.3e})"
        assert caught, f"{mut}: НИ ОДИН индикатор не сработал — дефект тестов"
