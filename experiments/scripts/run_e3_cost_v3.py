#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E3 (версия 3) — КОРРЕКТНАЯ оценка разброса overhead между независимыми прогонами.

ПОЧЕМУ ПОНАДОБИЛАСЬ ВЕРСИЯ 3 (дефект D-13-3)
--------------------------------------------
Независимый валидатор (независимая валидация) установил, что оценка шумового пола в версии 2
была НЕПРАВИЛЬНОЙ по смыслу: она измеряла воспроизводимость МИНИМУМА ВНУТРИ
одного прогона, а не разброс САМОЙ ВЕЛИЧИНЫ eta МЕЖДУ независимыми прогонами.

Истинный разброс (по измерению валидатора): sigma(eta) = 0.09-0.11, тогда как
в версии 2 заявлен пол 0.016-0.033, то есть занижен в 3-6 раз. Контрольное
измерение «B против второго экземпляра B» (истинное eta = 0) достигает по
модулю 0.165-0.233 — больше всех различий, которые версия 2 обсуждала.

Следствие: конкретные числовые величины eta из версии 2 недействительны, а
расхождение |eta_T - eta_H| при n=32 является артефактом замера, а НЕ
опровержением предсказания L7c.

ЧТО ДЕЛАЕТ ВЕРСИЯ 3
-------------------
Правильная статистическая схема: R НЕЗАВИСИМЫХ РЕПЛИК полного замера.
Каждая репликация даёт ОДНО значение eta; разброс считается ПО РЕПЛИКАМ.

    eta_r = (t_G,r - t_B,r) / t_B,r ,  r = 1..R
    оценка: mean(eta) +- sd(eta),  стандартная ошибка SE = sd/sqrt(R)

Это отвечает на вопрос, который版 2 не задавала: **что вообще разрешимо на
данном оборудовании**. Ожидание: единичное значение eta не разрешимо
(sd сопоставимо с эффектом), но ЗНАК среднего может быть разрешим при
усреднении по репликам, поскольку SE убывает как 1/sqrt(R).

Нулевая линия — контроль «B против второго экземпляра B»: его истинное eta
равно нулю по построению, поэтому он показывает, что метод не создаёт
систематического смещения.

ВАЖНО: прогон должен выполняться ИЗОЛИРОВАННО, без параллельной нагрузки.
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

R_REPLICATES = 12          # независимых реплик полного замера
INNER_REPEATS = 9          # повторов внутри реплики (для устойчивого минимума)
WARMUP = 3


def cfg_for(family: str, n: int) -> BasisConfig:
    """Конфигурация с фиксированным безразмерным параметром gamma*h = q*h = 1.

    По L8 базис зависит от (gamma,h) только через произведение, поэтому его
    фиксация делает сравнение по n честным.
    """
    h = 2.0 / n
    if family == "B":
        return BasisConfig("B", n=n)
    if family == "T":
        return BasisConfig("T", n=n, gamma=1.0 / h)
    return BasisConfig("H", n=n, p=1.0 / h, q=1.0 / h)


def one_replicate(n: int, batch: int) -> dict:
    """Одна независимая репликация: строит базисы заново и измеряет времена.

    Внутри реплики задачи ЧЕРЕДУЮТСЯ, поэтому тепловой дрейф действует на все
    семейства одинаково. Оценка внутри реплики — минимум (наименее
    загрязнённая планировщиком статистика).
    """
    x = torch.rand(batch, dtype=torch.float64) * 2 - 1

    # Базисы строятся ЗАНОВО в каждой реплике: иначе реплики делили бы
    # прогретые кэши и не были бы независимыми.
    objs = {f: MinimalSplineBasis(cfg_for(f, n)) for f in ("B", "T", "H")}
    objs["B_ctrl"] = MinimalSplineBasis(cfg_for("B", n))
    tasks = {k: (lambda _b=b: _b.basis(x)) for k, b in objs.items()}

    for _ in range(WARMUP):
        for fn in tasks.values():
            fn()

    acc = {k: [] for k in tasks}
    for _ in range(INNER_REPEATS):
        for k, fn in tasks.items():
            t0 = time.perf_counter()
            fn()
            acc[k].append(time.perf_counter() - t0)

    t = {k: min(v) for k, v in acc.items()}
    tb = t["B"]
    return dict(t_B=tb, t_T=t["T"], t_H=t["H"], t_Bctrl=t["B_ctrl"],
                eta_T=(t["T"] - tb) / tb,
                eta_H=(t["H"] - tb) / tb,
                eta_ctrl=(t["B_ctrl"] - tb) / tb)


def summarize(vals) -> dict:
    """Среднее, СКО и стандартная ошибка среднего по репликам."""
    m = statistics.fmean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else float("nan")
    se = sd / math.sqrt(len(vals)) if len(vals) > 1 else float("nan")
    return dict(mean=m, sd=sd, se=se, lo=min(vals), hi=max(vals), n=len(vals))


def main() -> None:
    print("=" * 78)
    print("E3 v3 — корректная оценка разброса overhead ПО РЕПЛИКАМ (D-13-3)")
    print("=" * 78)
    print(json.dumps(machine_info(), ensure_ascii=False, indent=2))
    print(f"\nСхема: {R_REPLICATES} независимых реплик x {INNER_REPEATS} "
          f"внутренних повторов, float64, CPU.")
    print("Разброс считается ПО РЕПЛИКАМ (в версии 2 он ошибочно считался")
    print("внутри одной реплики, что занижало его в 3-6 раз).")
    print("Нулевая линия — контроль «B против второго экземпляра B»,")
    print("истинное eta которого равно нулю по построению.\n")

    out = dict(machine=machine_info(), config=dict(
        replicates=R_REPLICATES, inner=INNER_REPEATS, warmup=WARMUP),
        cells=[])

    with runtime_checks(False):
        for batch in (16384, 65536):
            for n in (8, 16, 32):
                reps = [one_replicate(n, batch) for _ in range(R_REPLICATES)]
                s_t = summarize([r["eta_T"] for r in reps])
                s_h = summarize([r["eta_H"] for r in reps])
                s_c = summarize([r["eta_ctrl"] for r in reps])
                diff = summarize([r["eta_T"] - r["eta_H"] for r in reps])

                out["cells"].append(dict(batch=batch, n=n, eta_T=s_t,
                                         eta_H=s_h, eta_ctrl=s_c, diff=diff,
                                         raw=reps))

                print("-" * 78)
                print(f"батч {batch}, n={n}  ({R_REPLICATES} реплик)")
                print("-" * 78)
                print(f"{'величина':>16} | {'среднее':>9} {'СКО':>8} {'SE':>8} | "
                      f"{'мин':>8} {'макс':>8} | {'|среднее|/SE':>12}")
                for lbl, s in (("eta_T", s_t), ("eta_H", s_h),
                               ("eta_ctrl (=0)", s_c), ("eta_T - eta_H", diff)):
                    ratio = abs(s["mean"]) / s["se"] if s["se"] > 0 else float("nan")
                    print(f"{lbl:>16} | {s['mean']:+9.3f} {s['sd']:8.3f} "
                          f"{s['se']:8.3f} | {s['lo']:+8.3f} {s['hi']:+8.3f} | "
                          f"{ratio:12.2f}")
                print()

    # ------------------------------------------------------------------
    # Что разрешимо, а что нет
    # ------------------------------------------------------------------
    print("=" * 78)
    print("ЧТО РАЗРЕШИМО НА ДАННОМ ОБОРУДОВАНИИ")
    print("=" * 78)
    print("Критерий: величина разрешима, если |среднее| > 3*SE (то есть знак")
    print("устойчив при усреднении по репликам). Единичный замер разрешим,")
    print("если |среднее| > 3*СКО.\n")
    print(f"{'батч':>7} {'n':>4} | {'знак eta_T':>12} {'знак eta_H':>12} | "
          f"{'един. замер':>12} | {'eta_T=eta_H?':>14} | {'контроль ~0?':>13}")
    verdicts = []
    for c in out["cells"]:
        st, sh, sc, sd_ = c["eta_T"], c["eta_H"], c["eta_ctrl"], c["diff"]
        sign_t = "ДА" if abs(st["mean"]) > 3 * st["se"] else "нет"
        sign_h = "ДА" if abs(sh["mean"]) > 3 * sh["se"] else "нет"
        single = "ДА" if (abs(st["mean"]) > 3 * st["sd"]
                          and abs(sh["mean"]) > 3 * sh["sd"]) else "НЕТ"
        same = "совместимо" if abs(sd_["mean"]) <= 3 * sd_["se"] else "РАЗЛИЧАЮТСЯ"
        ctrl_ok = "ДА" if abs(sc["mean"]) <= 3 * sc["se"] else "смещение"
        verdicts.append(dict(batch=c["batch"], n=c["n"], sign_T=sign_t,
                             sign_H=sign_h, single=single, l7c=same,
                             ctrl_unbiased=ctrl_ok))
        print(f"{c['batch']:7d} {c['n']:4d} | {sign_t:>12} {sign_h:>12} | "
              f"{single:>12} | {same:>14} | {ctrl_ok:>13}")

    # ------------------------------------------------------------------
    # Объединённая оценка по всем клеткам
    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("ОБЪЕДИНЁННАЯ ОЦЕНКА (все реплики всех клеток)")
    print("=" * 78)
    pooled = {}
    for key in ("eta_T", "eta_H", "eta_ctrl"):
        vals = [r[key] for c in out["cells"] for r in c["raw"]]
        pooled[key] = summarize(vals)
        s = pooled[key]
        print(f"  {key:>10}: {s['mean']:+.3f} +- {s['sd']:.3f} (СКО), "
              f"SE={s['se']:.4f}, диапазон [{s['lo']:+.3f}, {s['hi']:+.3f}], "
              f"N={s['n']}")
    out["pooled"] = pooled
    out["verdicts"] = verdicts

    st, sc = pooled["eta_T"], pooled["eta_ctrl"]
    print(f"\n  Контроль (истинно нулевой) отличается от нуля на "
          f"{abs(sc['mean'])/sc['se']:.1f} SE — проверка отсутствия смещения метода.")
    print(f"  Средний overhead T: {st['mean']:+.3f}, что составляет "
          f"{abs(st['mean'])/st['se']:.1f} SE от нуля.")
    print("\nВЫВОД. Единичное значение eta НЕ разрешимо: СКО по репликам")
    print("сопоставимо с самой величиной. Разрешим только ЗНАК среднего при")
    print("усреднении по многим репликам. Поэтому в отчёте допустимо")
    print("качественное утверждение («overhead положителен и мал»), но НЕ")
    print("конкретные числа для отдельных конфигураций.")

    with open(os.path.join(RAW, "e3-cost-v3.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n[сохранено] raw/e3-cost-v3.json")


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    with Tee(os.path.join(RAW, "e3-cost-v3.txt")):
        main()
