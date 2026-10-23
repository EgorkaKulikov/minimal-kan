#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E5b, измерение 2: ГЛУБИНА как варьируемый фактор.

Предсказание: во внутренних слоях KAN рёбра часто должны быть близки к
тождественным, а тождество неполиномиальный базис представляет лишь
приближённо (L5a, `proven`). Отсюда -- преимущество неполиномиальной
параметризации должно ослабевать с ростом L.

ПОПРАВКА проектное решение (обязательна): тождество приближается сколь угодно точно,
поэтому эффект есть цена в КОНСТАНТЕ и ЧИСЛЕ УЗЛОВ, а не барьер.

УСЛОВИЕ w^b = 0 (замечание A-L5-2 аудита): формулировка L5b явно требует
отсутствия остаточного silu-члена, иначе остаточная линейная компонента
возьмёт тождество на себя и эффект замаскируется. Поэтому прогоняются ОБА
режима, и разница сама по себе информативна.

Метрика -- лучшая достигнутая ошибка (устойчивая): при фиксированном числе
эпох Adam может уходить от оптимума (наблюдение блока E0-E2).
"""
from __future__ import annotations

import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
from common_e56 import (DEFAULT_TRAIN, TrainConfig, basis_configs_md,
                        make_model, normalized, run_training, safe_ratio)

DEPTHS = [1, 2, 3, 4]
SEEDS = (1, 2)
LABELS = ["B", "T(g=4)*", "H(k=3)*"]
# По одной цели на ключевой класс: композиционная (где ожидается штраф
# глубины), сепарабельная и аддитивная (контроль: там глубина не нужна).
TARGETS_D = ["comp2d_harm", "sep2d_harm", "add2d_harm"]
N = 10

# Облегчённый протокол: 4 глубины x 3 базиса x 4 цели x 2 seed x 2 режима =
# 192 обучения. Уменьшены ТОЛЬКО размеры выборок и число эпох; оптимизатор,
# lr, инициализация и метрика не меняются и применяются ОДИНАКОВО ко всем
# вариантам, поэтому однофакторность (A7) сохраняется. Эквивалентность
# выводов проверяется ключом `--check`.
TRAIN = TrainConfig(epochs=1200, optimizer="adam", lr=1e-2,
                    n_train=1200, n_test=3000, log_every=0)


def widths_for(d: int, L: int):
    """Профиль ширин глубины L. Ширина внутренних слоёв фиксирована (=2),
    чтобы варьировалась ТОЛЬКО глубина (прочие равные)."""
    return [d] + [2] * (L - 1) + [1]


def main() -> None:
    print("=" * 96)
    print("E5b/2 -- ГЛУБИНА КАК ФАКТОР (D-S7); цена непредставимости тождества")
    print("=" * 96)
    print(f"n = {N}, глубины {DEPTHS}, seeds {SEEDS}, метрика -- лучшая "
          f"достигнутая ошибка")
    print(f"Протокол: {TRAIN.describe()}")
    print("Цели нормированы на ||f||_inf = 1 (D-S14).")
    print()

    cfgs = dict(basis_configs_md(N))
    store = {}

    if "--check" in sys.argv:
        print("-" * 96)
        print("КОНТРОЛЬ ПРОТОКОЛА: облегчённый (1200 эпох) против полного (3000)")
        print("-" * 96)
        print(f"{'цель':<14} {'базис':<10} {'L':>3} {'облегч.':>11} "
              f"{'полный':>11} {'отношение':>10}")
        for nm in ("comp2d_harm", "add2d_harm"):
            tg = normalized(nm)
            for lb in ("B", "T(g=4)*"):
                for L in (1, 2):
                    w = widths_for(tg.d, L)
                    a = run_training(make_model(lb, cfgs[lb], w, False, N),
                                     tg, TRAIN, seed=1)["rmse"]
                    b = run_training(make_model(lb, cfgs[lb], w, False, N),
                                     tg, DEFAULT_TRAIN, seed=1)["rmse"]
                    print(f"{nm:<14} {lb:<10} {L:3d} {a:11.2e} {b:11.2e} "
                          f"{safe_ratio(a, b):10.2f}")
        print("Вывод устойчив, если отношения близки к 1 и не меняют порядка")
        print("сравнения базисов между собой.")
        print()

    for use_base in (False, True):
        tag = "w^b = 0 (условие L5b)" if not use_base else "w^b != 0 (с silu)"
        print("=" * 96)
        print(f"РЕЖИМ: {tag}")
        print("=" * 96)
        print(f"{'цель':<14} {'базис':<10} " +
              " ".join(f"{'L=' + str(L):>11}" for L in DEPTHS) +
              f" {'G(L=1)':>10} {'G(L=4)':>10}")
        for name in TARGETS_D:
            tgt = normalized(name)
            per_lab = {}
            for lab in LABELS:
                row = []
                for L in DEPTHS:
                    w = widths_for(tgt.d, L)
                    vals = [run_training(
                        make_model(lab, cfgs[lab], w, use_base, N),
                        tgt, TRAIN, seed=s)["rmse"] for s in SEEDS]
                    row.append(statistics.median(vals))
                per_lab[lab] = row
            for lab in LABELS:
                row = per_lab[lab]
                if lab == "B":
                    g1 = g4 = float("nan")
                else:
                    g1 = safe_ratio(per_lab["B"][0], row[0])
                    g4 = safe_ratio(per_lab["B"][-1], row[-1])
                print(f"{name:<14} {lab:<10} " +
                      " ".join(f"{v:11.2e}" for v in row) +
                      (f" {g1:10.2e} {g4:10.2e}" if lab != "B" else ""))
            store[f"{name}|{'nobase' if not use_base else 'base'}"] = per_lab
        print()

    # ---------------- сводка: как меняется выигрыш с глубиной -------------
    print("=" * 96)
    print("СВОДКА. Выигрыш согласованного базиса G = E(B)/E(согл.) по глубине")
    print("=" * 96)
    print(f"{'цель':<14} {'режим':<9} {'базис':<10} " +
          " ".join(f"{'G(L=' + str(L) + ')':>11}" for L in DEPTHS) +
          "   тренд")
    for name in TARGETS_D:
        for mode, key in (("w^b=0", "nobase"), ("silu", "base")):
            per = store[f"{name}|{key}"]
            for lab in LABELS:
                if lab == "B":
                    continue
                gs = [safe_ratio(per["B"][i], per[lab][i])
                      for i in range(len(DEPTHS))]
                trend = ("убывает" if gs[-1] < gs[0] / 1.5 else
                         "растёт" if gs[-1] > gs[0] * 1.5 else "≈const")
                print(f"{name:<14} {mode:<9} {lab:<10} " +
                      " ".join(f"{g:11.2e}" for g in gs) + f"   {trend}")
    print()

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "raw", "E5b-depth.json")
    with open(out, "w") as fh:
        json.dump(store, fh, indent=1, default=float)
    print(f"[сохранено] {os.path.relpath(out)}")
    print("Статус -- численные наблюдения. Валидация за агентом 12.")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    main()
