#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E5b, измерение 1: цена непредставимости тождества — АНАЛИТИЧЕСКАЯ часть.

Измеряется прямым НК приближения g(t) = t в каждом базисе, то есть БЕЗ
какого-либо обучения. Это делает результат характеристикой БАЗИСА (логика
проектное решение): оптимизация исключена по построению.

Проверяются два фальсифицируемых предсказания L5d (статус `conjecture`):
  1. затухание по n: eps_rel = O(h^3);
  2. рост по gamma:  eps_rel ~ gamma^2.

КРИТЕРИЙ ОПРОВЕРЖЕНИЯ (задан заранее, см. план): если штраф НЕ убывает при
измельчении сетки, объяснение через L5 несостоятельно.

ВАЖНО: величина есть цена в константе и в числе узлов, а НЕ барьер.
Формулировки о принципиальной невозможности запрещены.
"""
from __future__ import annotations

import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
from common_e56 import MinimalSplineBasis, cubic_basis_for, identity_cost
from minimal_kan.core.minimal_spline_basis import BasisConfig
from minimal_kan.core.gate import run_gate

NS = [5, 10, 20, 40, 80, 160]
GAMMAS = [2.0, 4.0, 6.0, 8.0, 12.0]
KAPPAS = [1.5, 3.0, 4.5]


def _cost(cfg: BasisConfig) -> float:
    b = MinimalSplineBasis(cfg)
    return identity_cost(lambda t: b.basis(t), cfg.a, cfg.b)


def _slope(xs, ys) -> float:
    """Наклон log(y) по log(x) методом наименьших квадратов."""
    pts = [(math.log(x), math.log(y)) for x, y in zip(xs, ys)
           if y is not None and y > 1e-13 and not math.isnan(y)]
    if len(pts) < 2:
        return float("nan")
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den if den > 0 else float("nan")


def main() -> None:
    print("=" * 84)
    print("E5b/1 -- ЦЕНА НЕПРЕДСТАВИМОСТИ ТОЖДЕСТВА (прямое НК, без обучения)")
    print("=" * 84)
    print("eps_rel = ||t - P t||_2 / ||t||_2 на [-1,1];  P -- проектор на S(X).")
    print()

    # ---------------------------------------------------------------- B
    print("-" * 84)
    print("Контроль: полиномиальное семейство (t лежит в V_phi точно, L5/L3)")
    print("-" * 84)
    print(f"{'n':>6} | {'B (мин.сплайн)':>16} | {'кубический ориентир':>20}")
    for n in NS:
        cb = cubic_basis_for(n)
        c_cub = identity_cost(lambda t: cb(t.unsqueeze(-1)).squeeze(-2))
        print(f"{n:6d} | {_cost(BasisConfig('B', n)):16.3e} | {c_cub:20.3e}")
    print("Ожидание: машинный ноль при всех n. Тождество представимо ТОЧНО.")
    print()

    # ------------------------------------------------- T: затухание по n
    print("-" * 84)
    print("Предсказание 1 -- ЗАТУХАНИЕ ПО n. Тригонометрическое семейство")
    print("-" * 84)
    hdr = f"{'n':>6} | " + " | ".join(f"g={g:<6g}" for g in GAMMAS)
    print(hdr)
    tab_T = {}
    for n in NS:
        row = []
        for g in GAMMAS:
            cfg = BasisConfig("T", n, gamma=g)
            v = _cost(cfg) if run_gate(cfg).ok else float("nan")
            tab_T[(n, g)] = v
            row.append(f"{v:8.2e}")
        print(f"{n:6d} | " + " | ".join(row))
    print()
    print("Наблюдаемый порядок по h (наклон log eps по log h; ожидание 3.0):")
    for g in GAMMAS:
        ys = [tab_T[(n, g)] for n in NS]
        hs = [2.0 / n for n in NS]
        print(f"   gamma={g:<5g}  порядок = {_slope(hs, ys):.3f}")
    print()

    # ----------------------------------------------- T: рост по gamma
    print("-" * 84)
    print("Предсказание 2 -- РОСТ ПО gamma (ожидание: показатель 2.0)")
    print("-" * 84)
    for n in NS:
        ys = [tab_T[(n, g)] for g in GAMMAS]
        print(f"   n={n:<4d}  показатель по gamma = {_slope(GAMMAS, ys):.3f}")
    print()

    print("-" * 84)
    print("Совместная проверка закона eps_rel ~ C*gamma^2*h^3 (C ~ 0.0099)")
    print("-" * 84)
    print("Величина eps_rel/(gamma^2 h^3) должна быть ПОСТОЯННОЙ:")
    vals = []
    for n in NS:
        row = []
        for g in GAMMAS:
            h = 2.0 / n
            v = tab_T[(n, g)]
            c = v / (g * g * h ** 3) if v > 1e-13 else float("nan")
            if not math.isnan(c):
                vals.append(c)
            row.append(f"{c:8.4f}")
        print(f"   n={n:<4d} | " + " | ".join(row))
    if vals:
        print(f"\n   C: min={min(vals):.4f}  max={max(vals):.4f}  "
              f"среднее={sum(vals)/len(vals):.4f}  "
              f"разброс={(max(vals)/min(vals)-1)*100:.1f}%")
    print()

    # ---------------------------------------------------------------- H
    print("-" * 84)
    print("Гиперболическое семейство")
    print("-" * 84)
    print(f"{'n':>6} | " + " | ".join(f"k={k:<6g}" for k in KAPPAS))
    tab_H = {}
    for n in NS:
        row = []
        for k in KAPPAS:
            cfg = BasisConfig("H", n, p=k, q=k)
            v = _cost(cfg) if run_gate(cfg).ok else float("nan")
            tab_H[(n, k)] = v
            row.append(f"{v:8.2e}")
        print(f"{n:6d} | " + " | ".join(row))
    print()
    print("Порядок по h:")
    for k in KAPPAS:
        ys = [tab_H[(n, k)] for n in NS]
        hs = [2.0 / n for n in NS]
        print(f"   kappa={k:<5g}  порядок = {_slope(hs, ys):.3f}")
    print("Показатель по kappa:")
    for n in NS:
        ys = [tab_H[(n, k)] for k in KAPPAS]
        print(f"   n={n:<4d}  показатель = {_slope(KAPPAS, ys):.3f}")
    print()

    # ------------------------------------------- практический перевод
    print("-" * 84)
    print("ПРАКТИЧЕСКИЙ ПЕРЕВОД: сколько узлов нужно для точности eps на тождестве")
    print("-" * 84)
    print("(для B -- любое n; ниже -- минимальное n из сетки NS для T/H)")
    for eps in (1e-3, 1e-4, 1e-5):
        parts = []
        for g in (4.0, 8.0):
            need = next((n for n in NS if tab_T[(n, g)] <= eps), None)
            parts.append(f"T(g={g:g}): {need if need else '>160'}")
        for k in (3.0,):
            need = next((n for n in NS if tab_H[(n, k)] <= eps), None)
            parts.append(f"H(k={k:g}): {need if need else '>160'}")
        print(f"   eps={eps:.0e}  " + "   ".join(parts))
    print()
    print("=" * 84)
    print("ИТОГ. Статус величин -- численное наблюдение (не теорема).")
    print("=" * 84)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    main()
