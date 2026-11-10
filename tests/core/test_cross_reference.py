#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Перекрёстная проверка двух НЕЗАВИСИМЫХ реализаций базиса.

Независимые валидационные тесты.

Сравниваются:
  * `src/minimal_spline_basis.py`   -- реализация библиотечный код (src/) (torch, по интервалам,
                                       со стабилизацией сдвигом);
  * `reference/core_basis.py`  -- независимый эталон (numpy, по функциям,
                                       БЕЗ сдвига).

Реализации написаны отдельно и не переиспользуют код друг друга. Совпадение
их выходов — сильнейшая из доступных улик; расхождение — сигнал дефекта в
одной из них.

Побочный эффект: совпадение при shift=True (реализация) против отсутствия
сдвига (эталон) есть НЕЗАВИСИМОЕ подтверждение инвариантности к сдвигу для
B / T_gamma / H_{k,k} (статус L-2 в контракте — `pending`).
"""

from __future__ import annotations

import numpy as np
import pytest

import _helpers  # noqa: F401
import core_basis as REF
import tp_common as C

# cross-check against the independent reference implementation reference/core_basis.py
pytestmark = pytest.mark.reference

TOL = 1e-11


def _ref_basis(cfg):
    grid = REF.uniform_grid(cfg.a, cfg.b, cfg.n)
    if cfg.family == "B":
        f, d1 = REF.gen_B()
    elif cfg.family == "T":
        f, d1 = REF.gen_T(cfg.gamma)
    else:
        f, d1 = REF.gen_H(cfg.p, cfg.q)
    return REF.MinimalSplineBasis(grid, f, d1)


@pytest.mark.parametrize("n", (5, 10, 20))
def test_values_agree_with_independent_reference(n):
    """omega_j совпадают между двумя независимыми реализациями."""
    for name, cfg in C.all_families(n):
        t = C.interior_points(cfg)
        W = C.W_impl(cfg, t)
        Wr = _ref_basis(cfg).eval(t)
        err = float(np.abs(W - Wr).max())
        assert err <= TOL, f"{name} n={n}: расхождение реализаций {err:.3e}"


@pytest.mark.parametrize("n", (5, 10, 20))
def test_derivatives_agree_with_independent_reference(n):
    """omega_j' совпадают между двумя независимыми реализациями."""
    for name, cfg in C.all_families(n):
        t = C.interior_points(cfg)
        W = C.W_impl(cfg, t, deriv=1)
        Wr = _ref_basis(cfg).eval(t, deriv=1)
        err = float(np.abs(W - Wr).max())
        assert err <= 1e-9, f"{name} n={n}: расхождение производных {err:.3e}"


def test_reference_implementation_own_invariants():
    """Эталон сам проходит свои инварианты (иначе сравнение бессмысленно)."""
    for n in (5, 20):
        for name, cfg in C.all_families(n):
            rb = _ref_basis(cfg)
            assert rb.pou_err() <= 1e-11, f"{name} n={n} REF pou"
            assert rb.repro_err() <= 1e-10, f"{name} n={n} REF repro"


def test_shift_invariance_confirmed_across_implementations():
    """L-2 (`pending`): shift=True реализации == без сдвига в эталоне.

    Проверяется для B, T_gamma, H_{k,k}: это независимое численное
    подтверждение легальности стабилизации сдвигом (не доказательство).

    Для H взято УМЕРЕННОЕ АБСОЛЮТНОЕ k=3: при k*|x| >> 1 эталон без
    сдвига сам разрушается (это и есть W-2), поэтому там сравнивать
    нечего — см. `test_hyperbolic_catastrophic_cancellation_without_shift`.
    """
    n = 20
    for name, cfg in (("B", C.cfg_B(n)),
                      ("T(gh=2)", C.cfg_T(n, 2.0)),
                      ("H_kk(k=3)", C.cfg_Hkk_abs(n, 3.0))):
        t = C.interior_points(cfg)
        W = C.W_impl(cfg.with_(shift=True), t)
        Wr = _ref_basis(cfg).eval(t)          # эталон сдвига НЕ применяет
        err = float(np.abs(W - Wr).max())
        assert err <= TOL, f"{name}: shift vs no-shift {err:.3e}"


def test_hyperbolic_catastrophic_cancellation_without_shift():
    """W-2: без сдвига H_{k,k} разрушается при росте k — воспроизводим.

    Эталон `core_basis.py` сдвига не применяет, поэтому именно на нём
    механизм катастрофического сокращения виден в чистом виде.

    Сравнивается три точки: реализация со сдвигом обязана давать pou на
    уровне машинной точности, любой вариант без сдвига — разрушаться.
    """
    n, results = 40, {}
    for k in (3, 5, 10, 20):
        cfg = C.cfg_Hkk_abs(n, k)
        try:
            results[k] = _ref_basis(cfg).pou_err()
        except (ZeroDivisionError, FloatingPointError):
            results[k] = float("inf")     # полный отказ без сдвига
        W = C.W_impl(cfg.with_(shift=True), C.interior_points(cfg))
        pou_shift = float(np.abs(W.sum(-1) - 1.0).max())
        print(f"\n[W-2] k={k}: эталон без сдвига pou={results[k]:.3e}, "
              f"реализация со сдвигом pou={pou_shift:.3e}")
        assert pou_shift <= 1e-11, f"со сдвигом k={k}: {pou_shift:.3e}"
    assert results[3] <= 1e-11, "эталон неисправен даже при k=3"
    assert results[20] > 1e-11, \
        f"без сдвига при k=20 разрушения нет: {results[20]:.3e}"
    assert results[10] > results[5] > results[3], "деградация не монотонна"
