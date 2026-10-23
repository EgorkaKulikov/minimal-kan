#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E7 — проверка устойчивости вывода к ПРАВИЛУ АГРЕГИРОВАНИЯ (дефект D-13-2).

ЗАМЕЧАНИЕ ВАЛИДАТОРА
--------------------
В §E7.2 отчёта правило агрегирования не было указано, а вывод «эффект
одинаков для всех семейств в пределах 2-3x» ломается при агрегировании по
минимуму: расхождение между семействами достигает 3.7e6 при A=100.

Фактически применённое правило (восстановлено по коду `run_e7_diag.py`):
    медиана величины `best` по 3 seed x 2 бюджета (2000 и 20000 эпох),
    затем деление на амплитуду.

Здесь вывод пересчитывается при ЧЕТЫРЁХ правилах агрегирования, чтобы
показать, какая часть вывода устойчива, а какая — нет:
    (1) медиана по seed и бюджетам (фактически применённое);
    (2) минимум по seed и бюджетам (самый благоприятный случай);
    (3) медиана по seed при ФИКСИРОВАННОМ бюджете 2000 эпох;
    (4) максимум по seed и бюджетам (самый неблагоприятный).

Разделяются ДВА утверждения:
  (A) «относительная достижимая ошибка растёт с амплитудой на много порядков»
      — главный вывод E7;
  (B) «эффект одинаков для всех трёх семейств в пределах 2-3x»
      — вспомогательное утверждение о РАВЕНСТВЕ семейств.
Устойчивость проверяется для каждого отдельно.

Скрипт НЕ выполняет новых прогонов обучения: он пересчитывает агрегаты по
уже сохранённым сырым данным `raw/e7-diag.json` (72 прогона), поэтому
полностью детерминирован и прослеживаем.
"""

from __future__ import annotations

import json
import math
import os
import statistics

from common_e347 import EPS_FLOOR, Tee

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")

PAIRS = [("poly1d", "B"), ("harm1d", "T"), ("exp1d", "H")]
AMPS = [0.1, 1.0, 10.0, 100.0]

RULES = {
    "медиана (seed x бюджет)": lambda v: statistics.median(v),
    "минимум (seed x бюджет)": min,
    "медиана, только 2000 эпох": None,      # обрабатывается отдельно
    "максимум (seed x бюджет)": max,
}


def main() -> None:
    with open(os.path.join(RAW, "e7-diag.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    rows = d["rows"]

    print("=" * 78)
    print("E7 — устойчивость вывода к правилу агрегирования (D-13-2)")
    print("=" * 78)
    print(f"Источник: raw/e7-diag.json, {len(rows)} прогонов обучения.")
    print("Новых прогонов не выполняется — только пересчёт агрегатов.")
    print("Метрика: ЛУЧШАЯ достигнутая ошибка, делённая на амплитуду")
    print("(относительная ошибка). Пары «цель x базис» согласованы.\n")

    out = {}
    for rule_name in RULES:
        print("-" * 78)
        print(f"ПРАВИЛО: {rule_name}")
        print("-" * 78)
        print(f"{'амплитуда':>10} | " + " | ".join(f"{t:>12}" for t, _ in PAIRS)
              + " | макс/мин между семействами")
        table = {}
        for amp in AMPS:
            cells, vals = [], []
            for tname, fam in PAIRS:
                sub = [r for r in rows if r["target"] == tname and r["amp"] == amp]
                if rule_name == "медиана, только 2000 эпох":
                    sub = [r for r in sub if r["epochs"] == 2000]
                    agg = statistics.median([r["best"] for r in sub])
                else:
                    agg = RULES[rule_name]([r["best"] for r in sub])
                rel = agg / amp
                vals.append(rel)
                cells.append(f"{rel:12.3e}")
                table[(tname, amp)] = rel
            spread = max(vals) / max(min(vals), EPS_FLOOR / 100)
            print(f"{amp:10g} | " + " | ".join(cells) + f" | {spread:11.2e}")
        out[rule_name] = {f"{t}|{a}": v for (t, a), v in table.items()}

        # (A) главный вывод: рост с амплитудой
        growth = []
        for tname, _ in PAIRS:
            lo = table[(tname, 0.1)]
            hi = table[(tname, 100.0)]
            growth.append(hi / max(lo, EPS_FLOOR / 100))
        print(f"  (A) рост относительной ошибки при A: 0.1 -> 100 : "
              + ", ".join(f"{g:.2e}" for g in growth))
        print()

    # ------------------------------------------------------------------
    print("=" * 78)
    print("УСТОЙЧИВОСТЬ ДВУХ РАЗНЫХ УТВЕРЖДЕНИЙ")
    print("=" * 78)

    print("\n(A) ГЛАВНЫЙ ВЫВОД: относительная достижимая ошибка растёт с")
    print("    амплитудой на много порядков.")
    print(f"{'правило':>28} | {'мин. рост':>12} {'макс. рост':>12} | вывод сохраняется?")
    a_ok = True
    for rule_name, tbl in out.items():
        gr = []
        for tname, _ in PAIRS:
            lo = tbl[f"{tname}|0.1"]
            hi = tbl[f"{tname}|100.0"]
            gr.append(hi / max(lo, EPS_FLOOR / 100))
        ok = min(gr) > 1e6
        a_ok = a_ok and ok
        print(f"{rule_name:>28} | {min(gr):12.2e} {max(gr):12.2e} | "
              f"{'ДА' if ok else 'НЕТ'}")
    print(f"\n  => Утверждение (A) {'УСТОЙЧИВО' if a_ok else 'НЕ устойчиво'} "
          f"ко всем четырём правилам.")

    print("\n(B) ВСПОМОГАТЕЛЬНОЕ: эффект одинаков для всех трёх семейств")
    print("    (расхождение между семействами при одной амплитуде).")
    print(f"{'правило':>28} | " + " | ".join(f"{f'A={a:g}':>11}" for a in AMPS)
          + " | в пределах 3x?")
    b_ok_all = True
    for rule_name, tbl in out.items():
        spreads, cells = [], []
        for amp in AMPS:
            vals = [tbl[f"{t}|{amp}"] for t, _ in PAIRS]
            sp = max(vals) / max(min(vals), EPS_FLOOR / 100)
            spreads.append(sp)
            cells.append(f"{sp:11.2e}")
        ok = max(spreads) <= 3.0
        b_ok_all = b_ok_all and ok
        print(f"{rule_name:>28} | " + " | ".join(cells) + f" | "
              f"{'ДА' if ok else 'НЕТ'}")
    print(f"\n  => Утверждение (B) {'устойчиво' if b_ok_all else 'НЕ УСТОЙЧИВО'} "
          f"к выбору правила.")

    # ------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("ПРИЧИНА НЕУСТОЙЧИВОСТИ (B)")
    print("=" * 78)
    print("При малых амплитудах ошибка стоит на МАШИННОМ ПОЛУ, где значения")
    print("определяются округлением, а не свойствами базиса. Отношения таких")
    print("величин между семействами произвольны. Проверка: сколько прогонов")
    print("имеют best < 1e-13 (порог A10)?\n")
    print(f"{'цель':>9} {'A':>7} | {'прогонов':>9} {'на полу':>9} | "
          f"{'мин best':>11} {'макс best':>11}")
    floored = {}
    for tname, _ in PAIRS:
        for amp in AMPS:
            sub = [r["best"] for r in rows
                   if r["target"] == tname and r["amp"] == amp]
            nf = sum(1 for v in sub if v < EPS_FLOOR)
            floored[(tname, amp)] = nf
            print(f"{tname:>9} {amp:7g} | {len(sub):9d} {nf:9d} | "
                  f"{min(sub):11.3e} {max(sub):11.3e}")

    print("\nВЫВОД. При A = 0.1 и A = 1 значительная часть прогонов находится")
    print("на машинном полу, поэтому сравнение СЕМЕЙСТВ между собой при этих")
    print("амплитудах не имеет смысла ни при каком правиле агрегирования.")
    print("Утверждение (B) допустимо формулировать ТОЛЬКО для амплитуд, где")
    print("ошибка выше пола (A = 10 и A = 100), и с указанием правила.")

    print("\nПроверка (B) только на амплитудах выше пола (A = 10, 100):")
    print(f"{'правило':>28} | {'A=10':>11} | {'A=100':>11} | в пределах 3x?")
    for rule_name, tbl in out.items():
        cells, sp = [], []
        for amp in (10.0, 100.0):
            vals = [tbl[f"{t}|{amp}"] for t, _ in PAIRS]
            s = max(vals) / min(vals)
            sp.append(s)
            cells.append(f"{s:11.2f}")
        print(f"{rule_name:>28} | " + " | ".join(cells) + " | "
              f"{'ДА' if max(sp) <= 3.0 else 'НЕТ'}")

    with open(os.path.join(RAW, "e7-aggregation.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(tables=out, floored={f"{k[0]}|{k[1]}": v
                                            for k, v in floored.items()}),
                  fh, ensure_ascii=False, indent=1)
    print(f"\n[сохранено] raw/e7-aggregation.json")


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    with Tee(os.path.join(RAW, "e7-aggregation.txt")):
        main()
