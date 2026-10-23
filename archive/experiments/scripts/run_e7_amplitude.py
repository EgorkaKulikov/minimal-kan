#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E7 — эффект амплитуды цели (проектное решение).

Реализатор обнаружил, что при фиксированном бюджете оптимизации достигаемая
ошибка определяется АМПЛИТУДОЙ цели сильнее, чем выбором базиса. Здесь это
проверяется контролируемо.

Схема:
  * цель берётся на СВОЕЙ согласованной территории (harm1d x T, exp1d x H,
    poly1d x B), чтобы эффект амплитуды не смешивался с рассогласованием;
  * амплитуда нормируется на 0.1 / 1 / 10 / 100;
  * отчётная величина — НЕДОБОР = rmse(обучение) / rmse(потолок E0),
    т.е. во сколько раз обучение не дотягивает до аппроксимационного предела
    того же базиса при той же цели;
  * бюджет обучения 2000 и 20000 эпох — спасает ли увеличение бюджета.

Ключевой вопрос: растёт ли недобор с амплитудой ОДИНАКОВО для всех семейств?
Если да — эффект не является свойством базиса, и сравнения базисов без
контроля амплитуды некорректны.
"""

from __future__ import annotations

import json
import os

import torch

from common_e347 import (EPS_FLOOR, Tee, default_train_cfg, e0_ceiling,
                         machine_info, normalize_target, safe_ratio)
from gate import run_gate
from kan_model import MinimalSplineKAN
from minimal_spline_basis import BasisConfig
from targets import get_target
from training import make_dataset, train_model

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")

# Согласованные пары «цель — базис» (диагональ матрицы E1).
PAIRS = [
    ("poly1d", BasisConfig("B", n=10)),
    ("harm1d", BasisConfig("T", n=10, gamma=4.0)),
    ("exp1d",  BasisConfig("H", n=10, p=3.0, q=3.0)),
]

AMPLITUDES = [0.1, 1.0, 10.0, 100.0]
BUDGETS = [2000, 20000]
SEEDS = (1, 2, 3)


def main() -> None:
    print("=" * 78)
    print("E7 — эффект амплитуды цели (D-S14)")
    print("=" * 78)
    print(json.dumps(machine_info(), ensure_ascii=False, indent=2))
    print(f"\nEPS_FLOOR = {EPS_FLOOR:g}; seeds = {SEEDS}")
    print("Недобор = rmse(обучение) / rmse(потолок E0) на ТОЙ ЖЕ цели и базисе.\n")

    rows = []
    for tname, bcfg in PAIRS:
        rep = run_gate(bcfg)
        print(f"\n{'-' * 78}\nЦЕЛЬ {tname}  БАЗИС {bcfg.describe()}")
        print(f"  gate: {'PASS' if rep.ok else 'REJECT'}")
        if not rep.ok:
            print("  " + "; ".join(rep.reasons))
            continue

        t_raw = get_target(tname)
        for amp in AMPLITUDES:
            t = normalize_target(t_raw, amp)
            ceil = e0_ceiling(bcfg, t)

            for ep in BUDGETS:
                cfg = default_train_cfg(epochs=ep)
                data = make_dataset(t, cfg)
                errs = []
                secs = []
                for sd in SEEDS:
                    m = MinimalSplineKAN([1, 1], bcfg)
                    r = train_model(m, data, cfg, init_seed=sd, gate_report=rep)
                    errs.append(r.rmse_test)
                    secs.append(r.seconds)
                err = sorted(errs)[len(errs) // 2]          # медиана по seed
                sec = sorted(secs)[len(secs) // 2]
                short, floored = safe_ratio(err, ceil)

                rows.append(dict(target=tname, family=bcfg.family, amp=amp,
                                 epochs=ep, e0=ceil, e1=err,
                                 shortfall=short, floored=floored,
                                 seconds=sec, spread=max(errs) / max(min(errs), EPS_FLOOR)))
                flag = " [пол]" if floored else ""
                print(f"  A={amp:6g}  ep={ep:5d} | E0 ={ceil:.3e}  "
                      f"E1 ={err:.3e}  недобор ={short:.3e}{flag}  "
                      f"разброс(seed) ={rows[-1]['spread']:.2f}x  t={sec:.2f}s")

    # ---------------- сводка ----------------
    print("\n" + "=" * 78)
    print("СВОДКА: недобор (обучение / потолок E0) при 2000 эпох")
    print("=" * 78)
    print(f"{'амплитуда':>10} | " + " | ".join(f"{t:>12}" for t, _ in PAIRS))
    for amp in AMPLITUDES:
        cells = []
        for tname, _ in PAIRS:
            v = [r for r in rows if r["target"] == tname and r["amp"] == amp
                 and r["epochs"] == 2000]
            cells.append(f"{v[0]['shortfall']:12.3e}" if v else f"{'-':>12}")
        print(f"{amp:10g} | " + " | ".join(cells))

    print("\nСВОДКА: во сколько раз рост бюджета 2000 -> 20000 сокращает недобор")
    print(f"{'амплитуда':>10} | " + " | ".join(f"{t:>12}" for t, _ in PAIRS))
    for amp in AMPLITUDES:
        cells = []
        for tname, _ in PAIRS:
            a = [r for r in rows if r["target"] == tname and r["amp"] == amp
                 and r["epochs"] == 2000]
            b = [r for r in rows if r["target"] == tname and r["amp"] == amp
                 and r["epochs"] == 20000]
            if a and b and b[0]["e1"] > 0:
                cells.append(f"{a[0]['e1'] / max(b[0]['e1'], EPS_FLOOR):12.2f}")
            else:
                cells.append(f"{'-':>12}")
        print(f"{amp:10g} | " + " | ".join(cells))

    with open(os.path.join(RAW, "e7-amplitude.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=1)
    print(f"\n[сохранено] raw/e7-amplitude.json ({len(rows)} строк)")


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    with Tee(os.path.join(RAW, "e7-amplitude.txt")):
        main()
