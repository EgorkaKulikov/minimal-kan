#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E16, дополнительный прогон: строки для L = 2 на РАСШИРЕННОМ наборе seeds.

Причина прогона (дефект D-16-1). В исходном прогоне E16 строки для двух слоёв
считались по трём seeds и приводились одним числом (медианой). Разброс ВНУТРИ
одного варианта базиса при L = 2 превосходит разброс МЕЖДУ вариантами, поэтому
одиночная медиана по трём запускам не характеризует ни базис, ни задачу: она
воспроизводит выбор seeds. Здесь то же измерение выполняется на десяти seeds, и
результат приводится медианой ВМЕСТЕ с разбросом (мин--макс и межквартильный
размах).

При L >= 2 сеть нелинейна по коэффициентам, потолка не существует, поэтому все
величины ниже характеризуют пару «базис + процедура оптимизации», а не базис.

Протокол обучения, сетка, нормировка и профиль ширин совпадают с
`run_e16_structure.py`; изменён ТОЛЬКО набор seeds.
"""
from __future__ import annotations

import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
import run_e16_structure as e16
from common_e56 import basis_configs_md, make_model, run_training, safe_ratio

SEEDS10 = tuple(range(1, 11))
LABELS = e16.LABELS
TARGETS_L2 = e16.TARGETS_L2


def stats_of(vals):
    """Медиана, мин, макс, межквартильный размах и внутренний разброс."""
    v = sorted(vals)
    q1, _, q3 = statistics.quantiles(v, n=4, method="inclusive")
    return {"median": statistics.median(v), "min": v[0], "max": v[-1],
            "q1": q1, "q3": q3,
            "spread_within": safe_ratio(v[-1], v[0]),
            "iqr_ratio": safe_ratio(q3, q1), "values": v}


def main() -> None:
    print("=" * 100)
    print("E16 / L=2 -- ПЕРЕСЧЁТ НА 10 SEEDS (дефект D-16-1)")
    print("=" * 100)
    print(f"seeds = {SEEDS10}, n = {e16.N}, профиль ширин [d,2,1]")
    print(f"Протокол обучения: {e16.TRAIN.describe()}")
    print("При L>=2 потолка не существует: величины характеризуют пару")
    print("«базис + процедура оптимизации», а не базис.")
    print()

    store = {}
    for name in TARGETS_L2:
        tgt = e16.target_of(name)
        widths = [tgt.d, 2, 1]
        rec = {}
        for lab, cfg in basis_configs_md(e16.N):
            vals = [run_training(make_model(lab, cfg, widths, e16.USE_BASE,
                                            e16.N), tgt, e16.TRAIN, seed=s)["rmse"]
                    for s in SEEDS10]
            rec[lab] = stats_of(vals)
        vals = [run_training(make_model("cubic", None, widths, e16.USE_BASE,
                                        e16.N), tgt, e16.TRAIN, seed=s)["rmse"]
                for s in SEEDS10]
        rec["cubic"] = stats_of(vals)
        store[name] = rec

        meds = [rec[l]["median"] for l in LABELS]
        between = safe_ratio(max(meds), min(meds))
        within = max(rec[l]["spread_within"] for l in LABELS)
        store[name]["_summary"] = {
            "spread_between_medians": between,
            "max_spread_within": within,
            "distinguishable": bool(between > within),
        }

        print("-" * 100)
        print(f"{name}  ({tgt.structure}, d={tgt.d})")
        print(f"{'базис':<10} {'медиана':>11} {'мин':>11} {'макс':>11} "
              f"{'IQR':>21} {'макс/мин':>9}")
        for lab in LABELS:
            s = rec[lab]
            print(f"{lab:<10} {s['median']:11.2e} {s['min']:11.2e} "
                  f"{s['max']:11.2e} "
                  f"{s['q1']:9.2e}..{s['q3']:9.2e} {s['spread_within']:9.2f}")
        print(f"  разброс МЕЖДУ вариантами (по медианам): {between:.2f}")
        print(f"  максимальный разброс ВНУТРИ варианта   : {within:.2f}")
        print(f"  вывод: варианты {'различимы' if between > within else 'НЕРАЗЛИЧИМЫ'}"
              f" на фоне разброса по seed")
        print()

    print("=" * 100)
    print("СВОДКА: различимы ли варианты базиса при L = 2")
    print("=" * 100)
    print(f"{'цель':<14} {'между (медианы)':>17} {'внутри (макс)':>15} "
          f"{'внутри/между':>13}  вердикт")
    n_indist = 0
    for name in TARGETS_L2:
        s = store[name]["_summary"]
        b, w = s["spread_between_medians"], s["max_spread_within"]
        if not s["distinguishable"]:
            n_indist += 1
        print(f"{name:<14} {b:17.2f} {w:15.2f} {safe_ratio(w, b):13.2f}  "
              f"{'различимы' if s['distinguishable'] else 'НЕРАЗЛИЧИМЫ'}")
    print()
    print(f"Неразличимо на {n_indist} из {len(TARGETS_L2)} целей.")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "raw", "E16-l2-seeds.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"seeds": list(SEEDS10), "n": e16.N, "labels": LABELS,
                   "train": e16.TRAIN.describe(), "widths": "[d,2,1]",
                   "data": store}, fh, ensure_ascii=False, indent=1,
                  default=str)
    print("JSON записан: raw/E16-l2-seeds.json")


if __name__ == "__main__":
    main()
