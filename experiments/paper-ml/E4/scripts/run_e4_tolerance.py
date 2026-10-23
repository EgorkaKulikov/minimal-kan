#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E4-допуск — насколько точно нужно угадать параметр формы, чтобы сохранить выигрыш.

ПОЧЕМУ НУЖЕН ОТДЕЛЬНЫЙ ПРОГОН
-----------------------------
В основном прогоне E4 (`raw/e4-shape.txt`) метрика «ширина минимума по уровню
10x от минимума» оказалась ВЫРОЖДЕННОЙ: при точном согласовании ошибка падает
до машинной точности (~1e-15), а при расстройке всего на 5% составляет уже
~2.4e-4. Отношение — 11 порядков, поэтому «диапазон, где ошибка <= 10x
минимума» стягивается в точку [1.00, 1.00] и ничего не сообщает о практике.

Причина содержательная: при ТОЧНОМ согласовании цель лежит в порождающем
пространстве V_phi и воспроизводится ТОЧНО (утверждение L4); при любой
расстройке она из V_phi выходит, и ошибка определяется обычной
аппроксимационной способностью сплайна. Минимум является ОСОБОЙ ТОЧКОЙ, а не
гладкой впадиной. Формулировка «широкий/узкий минимум» к нему неприменима.

ПРАКТИЧЕСКИ ОСМЫСЛЕННЫЙ ВОПРОС
------------------------------
Не «насколько широк минимум», а: **при какой расстройке согласованный базис
перестаёт превосходить полиномиальный базлайн?** Именно это определяет,
нужно ли априорное знание точной частоты, или достаточно грубой оценки.

Отчётная метрика — ДОПУСК: множество множителей расстройки, при которых
неполиномиальный базис всё ещё точнее базлайна B при том же бюджете.
Дополнительно — величина выигрыша как функция расстройки.
"""

from __future__ import annotations

import json
import math
import os

import torch

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
from common_e347 import (EPS_FLOOR, GAMMA_BASIS, KAPPA_BASIS, Tee,
                         default_train_cfg, edge_target, machine_info,
                         normalize_target, safe_ratio)
from minimal_kan.core.gate import run_gate
from minimal_kan.core.kan_model import MinimalSplineKAN
from minimal_kan.core.lsq_fit import lsq_fit_edge
from minimal_kan.core.minimal_spline_basis import BasisConfig
from minimal_kan.core.targets import get_target
from minimal_kan.core.training import make_dataset, train_model

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")
SEEDS = (1, 2, 3)

# Плотная сетка множителей: важна окрестность 1, где происходит переход.
MULTS = [0.4, 0.6, 0.75, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995,
         1.0, 1.005, 1.01, 1.02, 1.05, 1.1, 1.2, 1.35, 1.6, 2.0, 2.5]


def errors(bcfg, t, f_edge):
    """(E0, E1) для одной конфигурации."""
    rep = run_gate(bcfg)
    if not rep.ok:
        return float("nan"), float("nan")
    e0 = lsq_fit_edge(bcfg, f_edge).rmse
    cfg = default_train_cfg()
    data = make_dataset(t, cfg)
    errs = []
    for sd in SEEDS:
        m = MinimalSplineKAN([1, 1], bcfg)
        errs.append(train_model(m, data, cfg, init_seed=sd,
                                gate_report=rep).rmse_test)
    return e0, sorted(errs)[len(errs) // 2]


def main() -> None:
    print("=" * 78)
    print("E4-допуск: при какой расстройке теряется преимущество над базлайном")
    print("=" * 78)
    print(json.dumps(machine_info(), ensure_ascii=False, indent=2))
    print("\nВыигрыш G = E(базлайн B) / E(согласованное семейство).")
    print("G > 1 означает, что неполиномиальный базис точнее базлайна.")
    print(f"Порог машинной точности: {EPS_FLOOR:g} (A10).\n")

    rows = []
    for family, tname, matched in (("T", "harm1d", GAMMA_BASIS),
                                   ("H", "exp1d", KAPPA_BASIS)):
        t = normalize_target(get_target(tname), 1.0)
        f_edge = edge_target(t)
        for n in (10, 20, 40):
            # Базлайн: тот же код при phi^B, тот же бюджет (n+2 параметра).
            b_cfg = BasisConfig("B", n=n)
            b0, b1 = errors(b_cfg, t, f_edge)

            print("-" * 78)
            print(f"{family} на {tname}, n={n}, согласованное = {matched:g}; "
                  f"базлайн B: E0={b0:.3e} E1={b1:.3e}")
            print("-" * 78)
            print(f"{'множ.':>7} {'параметр':>9} | {'E0':>11} {'E1':>11} | "
                  f"{'G(E0)':>10} {'G(E1)':>10} | лучше B?")
            for mult in MULTS:
                val = matched * mult
                bc = (BasisConfig("T", n=n, gamma=val) if family == "T"
                      else BasisConfig("H", n=n, p=val, q=val))
                e0, e1 = errors(bc, t, f_edge)
                g0, f0 = safe_ratio(b0, e0)
                g1, f1 = safe_ratio(b1, e1)
                better = math.isfinite(e1) and e1 < b1
                rows.append(dict(family=family, target=tname, n=n, mult=mult,
                                 value=val, e0=e0, e1=e1, base_e0=b0, base_e1=b1,
                                 gain_e0=g0, gain_e1=g1, floored=f0 or f1,
                                 better=better))
                if math.isfinite(e0):
                    print(f"{mult:7.3f} {val:9.4f} | {e0:11.3e} {e1:11.3e} | "
                          f"{g0:10.2e} {g1:10.2e} | {'ДА' if better else 'нет'}")
                else:
                    print(f"{mult:7.3f} {val:9.4f} | {'gate REJECT':>11} "
                          f"{'-':>11} | {'-':>10} {'-':>10} | -")

            good = [r["mult"] for r in rows
                    if r["family"] == family and r["n"] == n and r["better"]]
            if good:
                print(f"  ДОПУСК (точнее базлайна): множитель в "
                      f"[{min(good):.3f}, {max(good):.3f}]  "
                      f"= расстройка от {(min(good)-1)*100:+.1f}% до {(max(good)-1)*100:+.1f}%")
            else:
                print("  ДОПУСК: преимущества нет ни при какой расстройке")
            print()

    # ---------------- сводка ----------------
    print("=" * 78)
    print("СВОДКА: допустимая расстройка параметра формы")
    print("=" * 78)
    print(f"{'сем.':>6} {'цель':>8} {'n':>4} | {'допуск (множитель)':>24} | "
          f"{'выигрыш при точном':>18} | {'выигрыш при +10%':>17}")
    summary = []
    for family, tname in (("T", "harm1d"), ("H", "exp1d")):
        for n in (10, 20, 40):
            sub = [r for r in rows if r["family"] == family and r["n"] == n]
            good = [r["mult"] for r in sub if r["better"]]
            exact = [r for r in sub if abs(r["mult"] - 1.0) < 1e-9]
            p10 = [r for r in sub if abs(r["mult"] - 1.1) < 1e-9]
            rng = (f"[{min(good):.3f}, {max(good):.3f}]" if good else "нет")
            ge = f"{exact[0]['gain_e1']:18.2e}" if exact else f"{'-':>18}"
            g10 = f"{p10[0]['gain_e1']:17.2e}" if p10 else f"{'-':>17}"
            summary.append(dict(family=family, target=tname, n=n,
                                lo=min(good) if good else None,
                                hi=max(good) if good else None,
                                gain_exact=exact[0]["gain_e1"] if exact else None,
                                gain_10pct=p10[0]["gain_e1"] if p10 else None))
            print(f"{family:>6} {tname:>8} {n:4d} | {rng:>24} | {ge} | {g10}")

    print("\nЗАМЕЧАНИЕ О ХАРАКТЕРЕ МИНИМУМА. При точном согласовании цель лежит")
    print("в V_phi и воспроизводится точно (L4), поэтому ошибка падает до")
    print("машинной точности. Это ОСОБАЯ ТОЧКА, а не гладкая впадина: метрика")
    print("«ширина минимума» к ней неприменима, содержательна лишь граница")
    print("сохранения преимущества над базлайном.")

    with open(os.path.join(RAW, "e4-tolerance.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(rows=rows, summary=summary), fh, ensure_ascii=False, indent=1)
    print(f"\n[сохранено] raw/e4-tolerance.json ({len(rows)} строк)")


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    with Tee(os.path.join(RAW, "e4-tolerance.txt")):
        main()
