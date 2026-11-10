#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V1: разрешение спора о вырождении тригонометрического семейства T_gamma.

Независимые валидационные тесты. Пункт валидации выделен отдельно.

СПОР (три позиции, зафиксированные в артефактах):
  (a) предварительный анализ: численный отказ при gamma*h кратном pi;
  (b) доменный эксперт (07):    d_j^T a_j^N = -4*gamma*sin^2(gamma*h/2),
                                нули при gamma*h in 2*pi*Z;
  (c) математический анализ: верно gamma*h НЕ IN pi*Z, поскольку
                                знаменатель alpha_{j+1} = gamma^2*sin(gamma*h)
                                обращается в ноль при gamma*h in pi*Z, а
                                a_j^N строится через alpha.

Здесь ОБЕ величины считаются заново (независимо от всех трёх позиций) при
gamma*h = pi/2, pi, 3pi/2, 2pi, и при каждом значении измеряются: разбиение
единицы, воспроизведение порождающих компонент, C^1-гладкость, ||a_j^N||.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch

import _helpers  # noqa: F401
import tp_common as C
from minimal_kan.core.gate import run_gate
from minimal_kan.core.minimal_spline_basis import make_generating

N = 20
CASES = [("pi/2", 0.5), ("pi", 1.0), ("3pi/2", 1.5), ("2pi", 2.0),
         ("2.0 (рабочее)", 2.0 / math.pi)]


def _measure(mult_of_pi):
    """Полный набор величин при gamma*h = mult_of_pi * pi."""
    gh = mult_of_pi * math.pi
    cfg = C.cfg_T(N, gh)
    gen = make_generating(cfg, stable=False)  # formulas below are for (1, sin, cos)
    nodes = C.uniform_nodes(cfg)
    gamma, h = cfg.gamma, C.h_of(N)

    out = {"gh": gh, "gamma": gamma, "h": h}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # ---- аналитические величины спора -----------------------------
        # (c) знаменатель alpha_{j+1} = d_{j+2}^T phi'_{j+1}
        _, AN, alpha, den_alpha = C.d_and_aN(gen, nodes)
        out["den_alpha_analytic"] = gamma ** 2 * math.sin(gh)
        out["den_alpha_measured"] = float(np.abs(den_alpha).min())
        # (b) d_j^T a_j^N
        D = np.cross(C.phi_np(gen, nodes, 0), C.phi_np(gen, nodes, 1))
        dTa = np.array([D[jj] @ AN[jj] for jj in range(N + 2)])
        out["dTa_analytic"] = -4.0 * gamma * math.sin(gh / 2.0) ** 2
        out["dTa_measured"] = float(np.abs(dTa).min())
        out["aN_norm"] = float(np.linalg.norm(AN, axis=-1).max())
        out["alpha_max"] = float(np.abs(alpha).max())

        # ---- прямые инварианты ---------------------------------------
        # runtime-проверка реализации бросает FloatingPointError на nan
        # (режим отказа F1) — перехватываем и фиксируем как отказ.
        t = C.interior_points(cfg)
        try:
            W = C.W_impl(cfg, t)
            out["finite"] = bool(np.isfinite(W).all())
        except FloatingPointError as exc:
            W = None
            out["finite"] = False
            out["failure_mode"] = "F1 (nan/inf)"
        out["pou"] = (float(np.abs(W.sum(-1) - 1.0).max())
                      if out["finite"] else float("nan"))
        if out["finite"] and np.isfinite(AN).all() and W is not None:
            want = C.phi_np(gen, t, 0)
            sc = max(1.0, float(np.abs(want).max()), float(np.abs(AN).max()))
            out["repro"] = float(np.abs(W @ AN - want).max()) / sc
        else:
            out["repro"] = float("nan")
        inner = nodes[3:N + 2]
        try:
            if not out["finite"]:
                raise FloatingPointError("F1")
            Wr = C.W_impl(cfg, inner)
            Wl = C.W_impl(cfg, np.nextafter(inner, -np.inf))
            Wr1 = C.W_impl(cfg, inner, deriv=1)
            Wl1 = C.W_impl(cfg, np.nextafter(inner, -np.inf), deriv=1)
            sc1 = max(1.0, float(np.abs(Wr1).max()))
            out["c1"] = max(float(np.abs(Wr - Wl).max()),
                            float(np.abs(Wr1 - Wl1).max()) / sc1)
        except Exception as exc:
            out["c1"] = float("nan")
            out["c1_exc"] = repr(exc)
        out["gate_ok"] = run_gate(cfg).ok
    return out


def test_v1_dispute_resolution_table():
    """Печать полной таблицы и проверка ключевых утверждений спора."""
    res = {}
    print("\n" + "=" * 100)
    print("V1. Вырождение T_gamma: независимое измерение (n=20, [-1,1], float64)")
    print("=" * 100)
    print(f"{'gamma*h':>14s} {'gamma':>9s} {'den_alpha':>12s} {'dTa':>12s} "
          f"{'|aN|max':>10s} {'pou':>10s} {'repro':>10s} {'C1':>10s} {'gate':>6s}")
    for label, mult in CASES:
        r = _measure(mult)
        res[label] = r
        print(f"{label:>14s} {r['gamma']:9.4f} {r['den_alpha_measured']:12.3e} "
              f"{r['dTa_measured']:12.3e} {r['aN_norm']:10.3e} "
              f"{r['pou']:10.3e} {r['repro']:10.3e} {r['c1']:10.3e} "
              f"{'PASS' if r['gate_ok'] else 'REJ':>6s}")
    print("-" * 100)
    for label, mult in CASES:
        r = res[label]
        print(f"{label:>14s}  аналит.: den_alpha = gamma^2 sin(gh) = "
              f"{r['den_alpha_analytic']:12.4e};  "
              f"d^T a^N = -4 gamma sin^2(gh/2) = {r['dTa_analytic']:12.4e}")
    print("=" * 100)

    # ---- ПОЗИЦИЯ (b): d^T a^N = -4 gamma sin^2(gh/2), нули при gh in 2pi Z ----
    for label, mult in CASES:
        r = res[label]
        if r["finite"] and np.isfinite(r["dTa_measured"]):
            pass  # значения выведены; проверка формулы отдельным тестом ниже

    # ---- ПОЗИЦИЯ (c): знаменатель alpha == 0 при gh in pi Z -------------
    # при gh = pi: sin(pi) = 0
    assert abs(res["pi"]["den_alpha_analytic"]) < 1e-9 * res["pi"]["gamma"] ** 2
    # при gh = 2pi: sin(2pi) = 0
    assert abs(res["2pi"]["den_alpha_analytic"]) < 1e-8 * res["2pi"]["gamma"] ** 2
    # при gh = pi/2, 3pi/2: знаменатель НЕ ноль
    assert abs(res["pi/2"]["den_alpha_analytic"]) > 1.0
    assert abs(res["3pi/2"]["den_alpha_analytic"]) > 1.0

    # ---- ФАКТ: при gh = pi базис НЕПРИГОДЕН (repro/C1 разрушены) --------
    assert res["pi"]["pou"] <= 1e-11, "разбиение единицы при gh=pi нарушено?"
    assert res["pi"]["repro"] > 1e-3, \
        f"при gh=pi воспроизведение НЕ разрушено: {res['pi']['repro']:.3e}"
    assert not res["pi"]["gate_ok"]

    # ---- ФАКТ: при gh = 3pi/2 (не кратно pi) базис ИСПРАВЕН -------------
    r = res["3pi/2"]
    assert r["pou"] <= 1e-11 and r["repro"] <= 1e-11 and r["c1"] <= 1e-11, r
    assert r["gate_ok"], "gh=3pi/2 не должно отвергаться"

    # ---- ФАКТ: при gh = pi/2 базис ИСПРАВЕН ----------------------------
    r = res["pi/2"]
    assert r["pou"] <= 1e-11 and r["repro"] <= 1e-11 and r["c1"] <= 1e-11, r

    # ---- ФАКТ: при gh = 2pi полный отказ (nan) ------------------------
    assert not res["2pi"]["gate_ok"]


def test_v1_formula_dTa_verified_symbolically_numerically():
    """Формула эксперта (07): d_j^T a_j^N = -4*gamma*sin^2(gamma*h/2).

    Проверяется на СЕТКЕ значений gamma*h вне вырождения, для всех j.
    """
    worst = 0.0
    for gh in (0.3, 0.7, 1.0, 1.6, 2.0, 2.5, 3.0, 0.5 * math.pi,
               1.5 * math.pi, 2.5):
        cfg = C.cfg_T(N, gh)
        gen = make_generating(cfg, stable=False)  # formulas below are for (1, sin, cos)
        nodes = C.uniform_nodes(cfg)
        _, AN, _, _ = C.d_and_aN(gen, nodes)
        D = np.cross(C.phi_np(gen, nodes, 0), C.phi_np(gen, nodes, 1))
        dTa = np.array([D[jj] @ AN[jj] for jj in range(N + 2)])
        pred = -4.0 * cfg.gamma * math.sin(gh / 2.0) ** 2
        rel = float(np.abs(dTa - pred).max()) / max(1.0, abs(pred))
        worst = max(worst, rel)
    print(f"\n[V1] формула d^T a^N = -4 gamma sin^2(gh/2): макс. отн. "
          f"расхождение {worst:.3e}")
    assert worst < 1e-12, f"формула эксперта не подтверждается: {worst:.3e}"


def test_v1_alpha_denominator_formula():
    """Знаменатель alpha_{j+1} = d_{j+2}^T phi'_{j+1} = gamma^2 * sin(gamma*h).

    Проверяется формула позиции (c) — той, которая объясняет отказ при pi.
    """
    worst = 0.0
    for gh in (0.3, 1.0, 1.6, 2.0, 3.0, 0.5 * math.pi, 1.5 * math.pi):
        cfg = C.cfg_T(N, gh)
        gen = make_generating(cfg, stable=False)  # formulas below are for (1, sin, cos)
        nodes = C.uniform_nodes(cfg)
        _, _, _, den = C.d_and_aN(gen, nodes)
        pred = cfg.gamma ** 2 * math.sin(gh)
        rel = float(np.abs(den - pred).max()) / max(1.0, abs(pred))
        worst = max(worst, rel)
    print(f"\n[V1] формула den(alpha) = gamma^2 sin(gh): макс. отн. "
          f"расхождение {worst:.3e}")
    assert worst < 1e-12, f"формула знаменателя не подтверждается: {worst:.3e}"


def test_v1_applicability_condition_is_gh_not_in_pi_Z():
    """ВЕРДИКТ V1: применимость = gamma*h НЕ IN pi*Z (позиция математического анализа).

    Проверяется на сетке: (i) все кратные pi (m=1..4) непригодны;
    (ii) все проверенные НЕкратные pi значения на (0, 4pi) исправны, включая
    3pi/2 и 5pi/2, где условие 2pi*Z (позиция 07) их бы пропустило.
    """
    bad_multiples, good_non_multiples = [], []
    for m in (1, 2, 3, 4):
        cfg = C.cfg_T(N, m * math.pi)
        ok = run_gate(cfg).ok
        bad_multiples.append((m, ok))
        assert not ok, f"gamma*h = {m}*pi ПРОШЛО gate — условие pi*Z неверно"

    # неотрицательность вне (0, 4pi/3) не гарантирована, но КОНСТРУКЦИЯ
    # (pou/repro/C1) обязана быть исправна — это и есть предмет применимости
    for frac in (0.25, 0.5, 0.75, 0.9, 1.1, 1.25, 1.5, 1.75, 1.9,
                 2.25, 2.5, 2.75, 3.5):
        gh = frac * math.pi
        cfg = C.cfg_T(N, gh)
        gen = make_generating(cfg, stable=False)  # formulas below are for (1, sin, cos)
        nodes = C.uniform_nodes(cfg)
        _, AN, _, _ = C.d_and_aN(gen, nodes)
        t = C.interior_points(cfg)
        W = C.W_impl(cfg, t)
        pou = float(np.abs(W.sum(-1) - 1.0).max())
        want = C.phi_np(gen, t, 0)
        sc = max(1.0, float(np.abs(want).max()), float(np.abs(AN).max()))
        repro = float(np.abs(W @ AN - want).max()) / sc
        good_non_multiples.append((frac, pou, repro))
        assert pou <= 1e-11 and repro <= 1e-10, \
            f"gamma*h = {frac}*pi (НЕ кратно pi) сломано: pou={pou:.3e} " \
            f"repro={repro:.3e}"
    print("\n[V1] ВЕРДИКТ: условие применимости = gamma*h НЕ IN pi*Z.")
    print(f"     кратные pi (m=1..4): все отвергнуты -> {bad_multiples}")
    print(f"     некратные (13 значений на (0,3.5pi)): все исправны; "
          f"худший repro = "
          f"{max(r for _, _, r in good_non_multiples):.3e}")
    print("     позиция агента 07 (нули только при 2pi*Z) ОПРОВЕРГНУТА: "
          "при gamma*h = pi и 3pi конструкция непригодна.")
