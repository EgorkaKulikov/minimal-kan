#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E3 — контроль ПОРЯДКА ИЗМЕРЕНИЯ для различия overhead между T и H.

ЗАЧЕМ
-----
Реплико-основанный замер (`run_e3_cost_v3.py`) дал устойчивое различие:
eta_T = +0.054 +- 0.057, eta_H = +0.129 +- 0.066 (объединённо, 72 реплики),
то есть H дороже T примерно на 0.075 при SE ~ 0.01. Формально это различие
разрешимо и означало бы, что предсказание (L7c) («overhead T = overhead H,
так как оба делают ровно два трансцендентных вызова») НЕВЕРНО.

Но прежде чем это утверждать, нужно исключить АРТЕФАКТ ПОРЯДКА: внутри
реплики задачи вызываются по кругу в фиксированном порядке
(B, T, H, B_ctrl). Если позиция в цикле систематически влияет на время
(кэш, тепловой режим, планировщик), то различие T и H может создаваться
порядком, а не семейством.

МЕТОД
-----
Тот же замер прогоняется при НЕСКОЛЬКИХ ПЕРЕСТАНОВКАХ порядка вызова.
Если eta_H > eta_T сохраняется при всех перестановках — эффект реален.
Если знак различия следует за порядком — это артефакт.

Дополнительно измеряется прямая стоимость самих трансцендентных функций
(torch.sin/cos против torch.sinh/cosh) на тех же данных: она объясняет
или опровергает механизм. Это прямая проверка пробела G-L7-4 модели L7
(«стоимость трансцендентного вызова принята постоянной»).
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time

import torch

from common_e347 import Tee, machine_info
from minimal_spline_basis import BasisConfig, MinimalSplineBasis, runtime_checks

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")

R = 12
INNER = 9
WARMUP = 3

ORDERS = {
    "B,T,H":  ("B", "T", "H"),
    "B,H,T":  ("B", "H", "T"),
    "H,T,B":  ("H", "T", "B"),
    "T,H,B":  ("T", "H", "B"),
}


def cfg_for(family: str, n: int) -> BasisConfig:
    h = 2.0 / n
    if family == "B":
        return BasisConfig("B", n=n)
    if family == "T":
        return BasisConfig("T", n=n, gamma=1.0 / h)
    return BasisConfig("H", n=n, p=1.0 / h, q=1.0 / h)


def summarize(vals) -> dict:
    m = statistics.fmean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else float("nan")
    return dict(mean=m, sd=sd, se=sd / math.sqrt(len(vals)) if len(vals) > 1
                else float("nan"), n=len(vals))


def replicate(order, n: int, batch: int) -> dict:
    """Одна реплика с заданным порядком обхода семейств."""
    x = torch.rand(batch, dtype=torch.float64) * 2 - 1
    objs = {f: MinimalSplineBasis(cfg_for(f, n)) for f in ("B", "T", "H")}
    tasks = [(f, (lambda _b=objs[f]: _b.basis(x))) for f in order]

    for _ in range(WARMUP):
        for _, fn in tasks:
            fn()
    acc = {f: [] for f in order}
    for _ in range(INNER):
        for f, fn in tasks:
            t0 = time.perf_counter()
            fn()
            acc[f].append(time.perf_counter() - t0)
    t = {f: min(v) for f, v in acc.items()}
    return dict(eta_T=(t["T"] - t["B"]) / t["B"],
                eta_H=(t["H"] - t["B"]) / t["B"],
                diff=((t["H"] - t["B"]) / t["B"]) - ((t["T"] - t["B"]) / t["B"]))


def main() -> None:
    print("=" * 78)
    print("E3 — контроль порядка измерения для различия overhead T против H")
    print("=" * 78)
    print(json.dumps(machine_info(), ensure_ascii=False, indent=2))
    print(f"\n{R} реплик x {INNER} внутренних повторов на каждую перестановку,")
    print("батч 16384, n=16, float64, CPU.\n")

    out = dict(machine=machine_info(), orders={}, transcendental={})

    with runtime_checks(False):
        print("-" * 78)
        print(f"{'порядок':>10} | {'eta_T':>16} {'eta_H':>16} | "
              f"{'eta_H - eta_T':>16} | H дороже T?")
        print("-" * 78)
        for label, order in ORDERS.items():
            reps = [replicate(order, 16, 16384) for _ in range(R)]
            st = summarize([r["eta_T"] for r in reps])
            sh = summarize([r["eta_H"] for r in reps])
            sd_ = summarize([r["diff"] for r in reps])
            out["orders"][label] = dict(eta_T=st, eta_H=sh, diff=sd_, raw=reps)
            verdict = ("ДА" if sd_["mean"] > 3 * sd_["se"] else
                       ("НЕТ (T дороже)" if sd_["mean"] < -3 * sd_["se"]
                        else "не разрешимо"))
            print(f"{label:>10} | {st['mean']:+7.3f}+-{st['sd']:6.3f} "
                  f"{sh['mean']:+7.3f}+-{sh['sd']:6.3f} | "
                  f"{sd_['mean']:+8.3f}+-{sd_['se']:6.3f} | {verdict}")

        signs = [out["orders"][l]["diff"]["mean"] > 0 for l in ORDERS]
        print()
        if all(signs):
            print("ВЫВОД: eta_H > eta_T при ВСЕХ перестановках порядка ⇒")
            print("различие НЕ является артефактом порядка измерения.")
        elif not any(signs):
            print("ВЫВОД: eta_H < eta_T при всех перестановках (обратный знак).")
        else:
            print("ВЫВОД: знак различия ЗАВИСИТ от порядка ⇒ АРТЕФАКТ замера,")
            print("реального различия между T и H не установлено.")

        # ------------------------------------------------------------------
        # Прямая стоимость трансцендентных функций (пробел G-L7-4)
        # ------------------------------------------------------------------
        print("\n" + "=" * 78)
        print("Прямая стоимость трансцендентных вызовов (пробел G-L7-4)")
        print("=" * 78)
        print("Модель L7 принимает стоимость трансцендентного вызова")
        print("ПОСТОЯННОЙ. Проверяем это напрямую на тех же данных.\n")
        x = torch.rand(16384, dtype=torch.float64) * 2 - 1
        pairs = {
            "sin+cos": (lambda: (torch.sin(x), torch.cos(x))),
            "sinh+cosh": (lambda: (torch.sinh(x), torch.cosh(x))),
            "t, t*t (полином)": (lambda: (x, x * x)),
        }
        for _ in range(WARMUP):
            for fn in pairs.values():
                fn()
        acc = {k: [] for k in pairs}
        for _ in range(R * INNER):
            for k, fn in pairs.items():
                t0 = time.perf_counter()
                fn()
                acc[k].append(time.perf_counter() - t0)
        res = {k: summarize(v) for k, v in acc.items()}
        out["transcendental"] = res
        base = res["t, t*t (полином)"]["mean"]
        print(f"{'операция':>20} | {'время, мкс':>14} | {'/ полином':>10}")
        for k, s in res.items():
            print(f"{k:>20} | {s['mean']*1e6:8.3f}+-{s['sd']*1e6:5.3f} | "
                  f"{s['mean']/base:10.2f}")
        rt = res["sin+cos"]["mean"]
        rh = res["sinh+cosh"]["mean"]
        print(f"\n  sinh+cosh / sin+cos = {rh/rt:.3f}")
        if rh > rt:
            print("  ⇒ гиперболические вызовы ДОРОЖЕ тригонометрических, то есть")
            print("    допущение L7c о равной стоимости двух вызовов неточно")
            print("    (это ровно пробел G-L7-4 модели).")
        else:
            print("  ⇒ различие стоимости самих вызовов не объясняет расхождение.")

    with open(os.path.join(RAW, "e3-order-control.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n[сохранено] raw/e3-order-control.json")


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    with Tee(os.path.join(RAW, "e3-order-control.txt")):
        main()
