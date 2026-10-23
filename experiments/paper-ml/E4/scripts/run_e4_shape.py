#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E4 — чувствительность к параметрам формы (RQ7).

Основание плана — утверждение L8 ([внутр. документ], статус `draft`):
на равномерной сетке базис зависит от (gamma, h) только через безразмерное
произведение gamma*h. Поэтому план строится по gamma*h.

ОГОВОРКА L8c: утверждение о свойствах БАЗИСА, не о результате ОБУЧЕНИЯ
(число параметров n+2 меняется с n). Поэтому прогон ведётся при нескольких n,
и устойчивость вывода по n проверяется, а не предполагается.

Главный практический вопрос: НАСКОЛЬКО ТОЧНО нужно угадать параметр формы.
Отчётная метрика — множитель расстройки, при котором ошибка вырастает в 10
раз относительно минимума. Широкий минимум => метод практичен; узкий =>
требует априорного знания.

Кривая строится ДВАЖДЫ:
  * E0-режим (прямое НК, без обучения) — чистое свойство базиса;
  * E1-режим (обучение) — то, что видно на практике.
Расхождение между ними разделяет «свойство базиса» и «свойство оптимизации».
"""

from __future__ import annotations

import json
import math
import os

import torch

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
from common_e347 import (EPS_FLOOR, GAMMA_BASIS, KAPPA_BASIS, Tee,
                         default_train_cfg, e0_ceiling, edge_target,
                         machine_info, normalize_target)
from minimal_kan.core.gate import run_gate
from minimal_kan.core.kan_model import MinimalSplineKAN
from minimal_kan.core.lsq_fit import lsq_fit_edge
from minimal_kan.core.minimal_spline_basis import BasisConfig
from minimal_kan.core.targets import get_target
from minimal_kan.core.training import make_dataset, train_model

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")

SEEDS = (1, 2, 3)
# Множители расстройки относительно согласованного параметра.
DETUNE = [0.25, 0.5, 0.7, 0.85, 0.95, 1.0, 1.05, 1.15, 1.3, 1.6, 2.0, 3.0, 4.0]


def train_err(bcfg: BasisConfig, t, epochs: int = 2000) -> float:
    """Медианная по seed ошибка обучения (единый протокол A7)."""
    rep = run_gate(bcfg)
    if not rep.ok:
        return float("nan")
    cfg = default_train_cfg(epochs=epochs)
    data = make_dataset(t, cfg)
    errs = []
    for sd in SEEDS:
        m = MinimalSplineKAN([1, 1], bcfg)
        errs.append(train_model(m, data, cfg, init_seed=sd,
                                gate_report=rep).rmse_test)
    return sorted(errs)[len(errs) // 2]


def width_at_10x(curve) -> tuple:
    """Ширина минимума: диапазон множителей, где ошибка <= 10 * минимума.

    curve — список (множитель, ошибка). Возвращает (lo, hi, factor_lo, factor_hi),
    где lo/hi — границы диапазона по множителю расстройки.
    """
    ok = [(f, e) for f, e in curve if math.isfinite(e)]
    if not ok:
        return (float("nan"),) * 4
    emin = min(e for _, e in ok)
    thr = 10.0 * max(emin, EPS_FLOOR)
    good = [f for f, e in ok if e <= thr]
    if not good:
        return (float("nan"),) * 4
    return (min(good), max(good), min(good), max(good))


def scan_family(family: str, tname: str, n: int, matched: float):
    """Скан по параметру формы для одного семейства и одного n."""
    t = normalize_target(get_target(tname), 1.0)
    f_edge = edge_target(t)
    rows = []
    for mult in DETUNE:
        val = matched * mult
        if family == "T":
            bcfg = BasisConfig("T", n=n, gamma=val)
        else:
            bcfg = BasisConfig("H", n=n, p=val, q=val)

        rep = run_gate(bcfg)
        if rep.ok:
            r0 = lsq_fit_edge(bcfg, f_edge)
            e0 = r0.rmse if r0.gate_ok else float("nan")
            e1 = train_err(bcfg, t)
        else:
            e0 = e1 = float("nan")

        sh = bcfg.shape_scale
        rows.append(dict(family=family, target=tname, n=n, mult=mult,
                         value=val, shape_scale=sh, e0=e0, e1=e1,
                         gate_ok=rep.ok,
                         reasons="; ".join(rep.reasons) if not rep.ok else ""))
    return rows


def main() -> None:
    print("=" * 78)
    print("E4 — чувствительность к параметрам формы (RQ7)")
    print("=" * 78)
    print(json.dumps(machine_info(), ensure_ascii=False, indent=2))
    print(f"\nseeds={SEEDS}; цели нормированы sup|f|=1 (D-S14);")
    print("E0 = прямое НК (без обучения); E1 = обучение 2000 эпох.\n")

    all_rows = []
    widths = []

    for family, tname, matched in (("T", "harm1d", GAMMA_BASIS),
                                   ("H", "exp1d", KAPPA_BASIS)):
        for n in (10, 20, 40):
            rows = scan_family(family, tname, n, matched)
            all_rows += rows
            h = 2.0 / n
            print("-" * 78)
            print(f"{family} на цели {tname}, n={n}, h={h:.4f}, "
                  f"согласованное значение = {matched:g}")
            print("-" * 78)
            print(f"{'множ.':>7} {'параметр':>9} {'X*h':>7} | "
                  f"{'E0 (НК)':>11} {'E1 (обуч.)':>11} | gate")
            for r in rows:
                g = "PASS" if r["gate_ok"] else "REJECT"
                e0 = f"{r['e0']:11.3e}" if math.isfinite(r["e0"]) else f"{'-':>11}"
                e1 = f"{r['e1']:11.3e}" if math.isfinite(r["e1"]) else f"{'-':>11}"
                print(f"{r['mult']:7.2f} {r['value']:9.3f} "
                      f"{r['shape_scale']:7.3f} | {e0} {e1} | {g}")

            c0 = [(r["mult"], r["e0"]) for r in rows]
            c1 = [(r["mult"], r["e1"]) for r in rows]
            w0 = width_at_10x(c0)
            w1 = width_at_10x(c1)
            widths.append(dict(family=family, target=tname, n=n,
                               e0_lo=w0[0], e0_hi=w0[1],
                               e1_lo=w1[0], e1_hi=w1[1]))
            print(f"  ширина минимума (ошибка <= 10x минимума):")
            print(f"    E0: множитель в [{w0[0]:.2f}, {w0[1]:.2f}]")
            print(f"    E1: множитель в [{w1[0]:.2f}, {w1[1]:.2f}]")
            print()

    # ---------------- границы рабочего диапазона ----------------
    print("=" * 78)
    print("Эмпирическая проверка границ рабочего диапазона gamma*h")
    print("=" * 78)
    print("Доказано (L2): вырождение при gamma*h in pi*Z. Проверяем окрестности")
    print("и малые gamma*h (вычислительное вырождение).\n")
    t = normalize_target(get_target("harm1d"), 1.0)
    f_edge = edge_target(t)
    bnd = []
    n = 20
    h = 2.0 / n
    for gh in (1e-3, 1e-2, 0.1, 0.5, 1.0, 2.0, 3.0, 3.1,
               math.pi - 1e-3, math.pi, math.pi + 1e-2, 4.0, 2 * math.pi):
        bcfg = BasisConfig("T", n=n, gamma=gh / h)
        rep = run_gate(bcfg)
        if rep.ok:
            r0 = lsq_fit_edge(bcfg, f_edge)
            e0 = r0.rmse
            e1 = train_err(bcfg, t)
        else:
            e0 = e1 = float("nan")
        bnd.append(dict(gh=gh, gamma=gh / h, gate_ok=rep.ok, e0=e0, e1=e1,
                        reasons="; ".join(rep.reasons)))
        g = "PASS" if rep.ok else "REJECT"
        e0s = f"{e0:11.3e}" if math.isfinite(e0) else f"{'-':>11}"
        e1s = f"{e1:11.3e}" if math.isfinite(e1) else f"{'-':>11}"
        print(f"  gamma*h={gh:8.4f} (gamma={gh/h:8.2f}) | E0={e0s} E1={e1s} | {g}"
              + (f"  <- {rep.reasons[0][:44]}" if not rep.ok and rep.reasons else ""))

    # ---------------- проверка L8: устойчивость по n ----------------
    print("\n" + "=" * 78)
    print("Проверка L8c: зависит ли ОШИБКА только от gamma*h (в отличие от базиса)")
    print("=" * 78)
    print("Базис по L8 зависит только от gamma*h. Но число параметров n+2")
    print("меняется с n, поэтому ошибка обучения совпадать НЕ обязана.\n")
    print(f"{'gamma*h':>9} | " + " | ".join(f"{f'n={n}':>22}" for n in (10, 20, 40)))
    print(f"{'':>9} | " + " | ".join(f"{'E0':>10} {'E1':>11}" for _ in (10, 20, 40)))
    l8 = []
    for gh in (0.5, 1.0, 2.0):
        cells = []
        for n_ in (10, 20, 40):
            h_ = 2.0 / n_
            bcfg = BasisConfig("T", n=n_, gamma=gh / h_)
            rep = run_gate(bcfg)
            if rep.ok:
                e0 = lsq_fit_edge(bcfg, f_edge).rmse
                e1 = train_err(bcfg, t)
            else:
                e0 = e1 = float("nan")
            l8.append(dict(gh=gh, n=n_, e0=e0, e1=e1))
            cells.append(f"{e0:10.3e} {e1:11.3e}")
        print(f"{gh:9.2f} | " + " | ".join(cells))

    with open(os.path.join(RAW, "e4-shape.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(scan=all_rows, widths=widths, boundary=bnd, l8=l8),
                  fh, ensure_ascii=False, indent=1)
    print(f"\n[сохранено] raw/e4-shape.json ({len(all_rows)} строк скана)")


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    with Tee(os.path.join(RAW, "e4-shape.txt")):
        main()
