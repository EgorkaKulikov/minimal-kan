#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E7-диагностика — почему рост бюджета обучения УХУДШАЕТ результат при малой амплитуде.

АНОМАЛИЯ, обнаруженная в основном прогоне E7 (`raw/e7-amplitude.txt`):
при амплитуде 0.1 и 1 переход 2000 -> 20000 эпох ухудшает ошибку
(например, harm1d x T, A=0.1: 1.39e-17 -> 6.09e-05, то есть на 12 порядков).
При амплитуде 10 и 100 тот же переход, наоборот, УЛУЧШАЕТ результат в
тысячи раз.

Это противоречит монотонности сходимости и обязано быть объяснено, прежде
чем публиковать зависимость «недобор vs амплитуда». Иначе вывод E7 может
оказаться артефактом.

Проверяемые гипотезы:
  H1. Дивергенция на поздних эпохах: кривая обучения уходит вверх после
      достижения минимума (накопление ошибок округления при loss ~ 1e-32).
  H2. Достижение машинного пола: при A=0.1 loss = rmse^2 ~ 1e-34 упирается
      в денормализованные числа, градиент становится шумом.
  H3. Разброс по seed: медиана по 3 seed неустойчива (в основном прогоне
      наблюдался разброс до 4e5 раз между seed).

Метод: полная кривая обучения с логированием, отслеживание ЛУЧШЕЙ
достигнутой ошибки, а не только финальной.
"""

from __future__ import annotations

import json
import math
import os

import torch

from common_e347 import (EPS_FLOOR, Tee, default_train_cfg, e0_ceiling,
                         machine_info, normalize_target)
from gate import run_gate
from kan_model import MinimalSplineKAN
from minimal_spline_basis import BasisConfig
from targets import get_target
from training import make_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")

PAIRS = [
    ("poly1d", BasisConfig("B", n=10)),
    ("harm1d", BasisConfig("T", n=10, gamma=4.0)),
    ("exp1d",  BasisConfig("H", n=10, p=3.0, q=3.0)),
]
SEEDS = (1, 2, 3)


def train_with_curve(bcfg, t, epochs, seed):
    """Обучение с полной кривой; возвращает финальную и ЛУЧШУЮ ошибку."""
    cfg = default_train_cfg(epochs=epochs)
    x_tr, y_tr, x_te, y_te = make_dataset(t, cfg)
    torch.manual_seed(seed)
    m = MinimalSplineKAN([1, 1], bcfg)
    gen = torch.Generator().manual_seed(seed)
    m.reset_parameters(gen)
    opt = torch.optim.Adam(m.parameters(), lr=cfg.lr)

    curve = []
    best, best_ep = float("inf"), -1
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = ((m(x_tr).squeeze(-1) - y_tr) ** 2).mean()
        loss.backward()
        opt.step()
        if ep % max(1, epochs // 40) == 0 or ep == epochs - 1:
            with torch.no_grad():
                e = float(torch.sqrt(((m(x_te).squeeze(-1) - y_te) ** 2).mean()))
            curve.append((ep, e))
            if e < best:
                best, best_ep = e, ep
    with torch.no_grad():
        final = float(torch.sqrt(((m(x_te).squeeze(-1) - y_te) ** 2).mean()))
    return final, best, best_ep, curve


def main() -> None:
    print("=" * 78)
    print("E7-ДИАГНОСТИКА: немонотонность обучения при малой амплитуде")
    print("=" * 78)
    print(json.dumps(machine_info(), ensure_ascii=False, indent=2))
    print()

    rows = []
    for tname, bcfg in PAIRS:
        rep = run_gate(bcfg)
        if not rep.ok:
            continue
        t_raw = get_target(tname)
        print("-" * 78)
        print(f"ЦЕЛЬ {tname}  БАЗИС {bcfg.family}")
        print("-" * 78)
        print(f"{'A':>7} {'эпох':>7} {'seed':>5} | {'финал':>11} {'ЛУЧШЕЕ':>11} "
              f"{'эпоха лучш.':>12} | {'финал/лучш.':>12}")
        for amp in (0.1, 1.0, 10.0, 100.0):
            t = normalize_target(t_raw, amp)
            for epochs in (2000, 20000):
                for sd in SEEDS:
                    fin, best, bep, curve = train_with_curve(bcfg, t, epochs, sd)
                    ratio = fin / max(best, EPS_FLOOR)
                    rows.append(dict(target=tname, family=bcfg.family, amp=amp,
                                     epochs=epochs, seed=sd, final=fin,
                                     best=best, best_epoch=bep, ratio=ratio,
                                     curve=curve))
                    print(f"{amp:7g} {epochs:7d} {sd:5d} | {fin:11.3e} {best:11.3e} "
                          f"{bep:12d} | {ratio:12.3e}")
        print()

    # ---------------- сводка по гипотезам ----------------
    print("=" * 78)
    print("ПРОВЕРКА ГИПОТЕЗ")
    print("=" * 78)

    print("\nH1 (дивергенция после минимума): доля прогонов, где финальная")
    print("ошибка ХУЖЕ лучшей достигнутой более чем в 10 раз:")
    print(f"{'A':>7} {'эпох':>7} | {'доля':>8} | {'медиана финал/лучш.':>22}")
    for amp in (0.1, 1.0, 10.0, 100.0):
        for ep in (2000, 20000):
            sub = [r for r in rows if r["amp"] == amp and r["epochs"] == ep]
            if not sub:
                continue
            frac = sum(1 for r in sub if r["ratio"] > 10) / len(sub)
            med = sorted(r["ratio"] for r in sub)[len(sub) // 2]
            print(f"{amp:7g} {ep:7d} | {frac:8.2f} | {med:22.3e}")

    print("\nH1 подтверждается, если при БОЛЬШОМ числе эпох доля высока:")
    print("это означает, что оптимизатор уходит от найденного минимума.\n")

    print("H3 (разброс по seed): отношение max/min ЛУЧШЕЙ ошибки по seed")
    print(f"{'цель':>10} {'A':>7} {'эпох':>7} | {'разброс(лучш.)':>16} "
          f"{'разброс(финал)':>16}")
    for tname, _ in PAIRS:
        for amp in (0.1, 1.0, 10.0, 100.0):
            for ep in (2000, 20000):
                sub = [r for r in rows if r["target"] == tname
                       and r["amp"] == amp and r["epochs"] == ep]
                if not sub:
                    continue
                bs = [r["best"] for r in sub]
                fs = [r["final"] for r in sub]
                print(f"{tname:>10} {amp:7g} {ep:7d} | "
                      f"{max(bs)/max(min(bs), EPS_FLOOR):16.3e} "
                      f"{max(fs)/max(min(fs), EPS_FLOOR):16.3e}")

    # ---------------- пересчёт E7 по ЛУЧШЕЙ ошибке ----------------
    print("\n" + "=" * 78)
    print("ПЕРЕСЧЁТ E7 ПО ЛУЧШЕЙ ДОСТИГНУТОЙ ОШИБКЕ (устойчивая метрика)")
    print("=" * 78)
    print("Недобор = ЛУЧШАЯ достигнутая ошибка / потолок E0.")
    print("Эта метрика не зависит от того, ушёл ли оптимизатор с минимума.\n")
    print(f"{'амплитуда':>10} | " + " | ".join(f"{t:>12}" for t, _ in PAIRS))
    summary = []
    for amp in (0.1, 1.0, 10.0, 100.0):
        cells = []
        for tname, bcfg in PAIRS:
            t = normalize_target(get_target(tname), amp)
            ceil = e0_ceiling(bcfg, t)
            sub = [r for r in rows if r["target"] == tname and r["amp"] == amp]
            if sub and math.isfinite(ceil):
                bb = sorted(r["best"] for r in sub)[len(sub) // 2]
                sh = bb / max(ceil, EPS_FLOOR)
                summary.append(dict(target=tname, amp=amp, e0=ceil,
                                    best=bb, shortfall=sh))
                cells.append(f"{sh:12.3e}")
            else:
                cells.append(f"{'-':>12}")
        print(f"{amp:10g} | " + " | ".join(cells))

    print("\nТо же, нормированное на амплитуду (недобор ОТНОСИТЕЛЬНОЙ ошибки):")
    print(f"{'амплитуда':>10} | " + " | ".join(f"{t:>12}" for t, _ in PAIRS))
    for amp in (0.1, 1.0, 10.0, 100.0):
        cells = []
        for tname, _ in PAIRS:
            s = [x for x in summary if x["target"] == tname and x["amp"] == amp]
            cells.append(f"{s[0]['best']/amp:12.3e}" if s else f"{'-':>12}")
        print(f"{amp:10g} | " + " | ".join(cells))

    with open(os.path.join(RAW, "e7-diag.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(rows=[{k: v for k, v in r.items() if k != "curve"}
                             for r in rows], summary=summary),
                  fh, ensure_ascii=False, indent=1)
    print(f"\n[сохранено] raw/e7-diag.json ({len(rows)} прогонов)")


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    with Tee(os.path.join(RAW, "e7-diag.txt")):
        main()
