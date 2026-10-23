#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E5 -- многомерные задачи: аддитивные, сепарабельные, композиционные (RQ4, RQ8).

Вопрос: переносится ли выигрыш согласованного базиса, установленный в 1D
(9-11 порядков при точном согласовании), на многомерные зависимости?

Разделение объяснений обеспечивается функцией `joint_lsq_L1`: при
L = 1 выход KAN ЛИНЕЕН по всем коэффициентам, поэтому потолок вычисляется
прямым НК без обучения. Для аддитивных целей это потолок ЗАДАЧИ (kind =
'exact-L1'); для сепарабельных и композиционных -- потолок ОДНОСЛОЙНОЙ
АРХИТЕКТУРЫ (kind = 'arch-L1'), что фиксируется в отчёте явно.

Все цели нормированы на ||f||_inf = 1: без этого измерялась бы
амплитуда, а не базис (амплитуды до нормировки: 1.0 ... 100.9).
"""
from __future__ import annotations

import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
from common_e56 import (BASIS_GRID_MD, DEFAULT_TRAIN, MinimalSplineBasis,
                        TARGETS_MD, TrainConfig, basis_configs_md,
                        cubic_basis_for, fmt, joint_lsq_L1, make_model,
                        normalized, run_training, safe_ratio)
from minimal_kan.core.targets import TARGETS

N = 10                      # умеренное n: при n>=40 Adam уходит от оптимума
SEEDS = (1, 2, 3)
USE_BASE = False            # w^b = 0; абляция с silu -- в run_e5b_depth.py

# Обучение при L = 2 проводится только для целей, где оно содержательно:
# аддитивные цели точно представимы при L = 1, и второй слой там лишь
# добавляет оптимизационный шум. Глубина систематически изучается в E5b.
TARGETS_L2 = ["sep2d_harm", "comp2d_harm"]

# Облегчённый протокол обучения: 8 целей x 6 вариантов x 3 seed x 2 глубины
# = 288 обучений. Уменьшены ТОЛЬКО число эпох и размеры выборок; всё
# остальное (оптимизатор, lr, инициализация, метрика) не меняется и
# применяется ОДИНАКОВО ко всем вариантам, поэтому однофакторность (A7)
# сохраняется. ВАЖНО: часть 1 (потолки) от этого НЕ ЗАВИСИТ вовсе --
# она вычисляется прямым НК без обучения и является основным результатом блока.
TRAIN = TrainConfig(epochs=1200, optimizer="adam", lr=1e-2,
                    n_train=1200, n_test=3000, log_every=0)


def ceilings_for(tgt, n=N):
    """Потолки всех вариантов базиса при L = 1 (без обучения)."""
    out = {}
    for lab, cfg in basis_configs_md(n):
        b = MinimalSplineBasis(cfg)
        out[lab] = joint_lsq_L1(lambda t: b.basis(t), tgt, lab, n)
    cb = cubic_basis_for(n)
    out["cubic"] = joint_lsq_L1(lambda t: cb(t.unsqueeze(-1)).squeeze(-2),
                                tgt, "cubic", n)
    return out


def train_all(tgt, widths, n=N):
    """Обучение всех вариантов при ИДЕНТИЧНЫХ условиях (A7)."""
    res = {}
    for lab, cfg in basis_configs_md(n):
        rs = [run_training(make_model(lab, cfg, widths, USE_BASE, n), tgt,
                           TRAIN, seed=s)["rmse"] for s in SEEDS]
        res[lab] = rs
    rs = [run_training(make_model("cubic", None, widths, USE_BASE, n), tgt,
                       TRAIN, seed=s)["rmse"] for s in SEEDS]
    res["cubic"] = rs
    return res


def main() -> None:
    print("=" * 92)
    print("E5 -- МНОГОМЕРНЫЕ ЗАДАЧИ")
    print("=" * 92)
    print(f"n = {N}, seeds = {SEEDS}, use_base = {USE_BASE}")
    print(f"Протокол обучения: {TRAIN.describe()}")
    print("Часть 1 (потолки) от протокола обучения НЕ ЗАВИСИТ.")
    print("Все цели нормированы на ||f||_inf = 1 (D-S14).")
    print()

    store = {}
    labels = [l for l, _, _ in BASIS_GRID_MD] + ["cubic"]

    # ============ ЧАСТЬ 1: потолки без обучения (L = 1) ============
    print("=" * 92)
    print("ЧАСТЬ 1. Потолок при L = 1 БЕЗ ОБУЧЕНИЯ (оптимизация исключена)")
    print("=" * 92)
    print(f"{'цель':<14} {'структура':<14} {'kind':<10} " +
          " ".join(f"{l:>10}" for l in labels))
    for name in TARGETS_MD:
        tgt = normalized(name)
        cs = ceilings_for(tgt)
        kind = cs["B"].kind
        store[name] = {"structure": tgt.structure, "amplitude": tgt.scale,
                       "kind": kind,
                       "ceiling": {k: v.rmse for k, v in cs.items()},
                       "matched": TARGETS[name].matched}
        print(f"{name:<14} {tgt.structure:<14} {kind:<10} " +
              " ".join(f"{cs[l].rmse:10.2e}" for l in labels))
    print()
    print("kind='exact-L1': L=1 представляет структуру точно -> потолок ЗАДАЧИ.")
    print("kind='arch-L1' : L=1 структуру НЕ представляет -> потолок")
    print("                 ОДНОСЛОЙНОЙ АРХИТЕКТУРЫ, но не задачи.")
    print()

    # ============ ЧАСТЬ 2: выигрыш на потолке ============
    print("=" * 92)
    print("ЧАСТЬ 2. Выигрыш согласованного базиса на ПОТОЛКЕ, G = E(B)/E(согл.)")
    print("=" * 92)
    print(f"{'цель':<14} {'согл.базис':<12} {'E(B)':>11} {'E(согл)':>11} "
          f"{'G':>11} {'E(куб)':>11} {'G_куб':>9}")
    for name in TARGETS_MD:
        s = store[name]
        m = s["matched"]
        fam = next((f for f in ("T", "H", "B") if m.get(f) in ("exact", "approx")), None)
        if fam is None:
            print(f"{name:<14} {'—(нет)':<12} {s['ceiling']['B']:11.2e} "
                  f"{'—':>11} {'—':>11} {s['ceiling']['cubic']:11.2e}")
            continue
        lab = {"T": "T(g=4)*", "H": "H(k=3)*", "B": "B"}[fam]
        eb, em = s["ceiling"]["B"], s["ceiling"][lab]
        ec = s["ceiling"]["cubic"]
        g = safe_ratio(eb, em)
        s["gain_ceiling"] = g
        s["matched_label"] = lab
        print(f"{name:<14} {lab + '(' + m[fam][:3] + ')':<12} {eb:11.2e} "
              f"{em:11.2e} {g:11.2e} {ec:11.2e} {safe_ratio(ec, em):9.2e}")
    print()

    # ============ ЧАСТЬ 3: обучение L=1 и L=2 ============
    for widths_tag, wf, subset in (("L=1", lambda d: [d, 1], TARGETS_MD),
                                   ("L=2", lambda d: [d, 2, 1], TARGETS_L2)):
        print("=" * 92)
        print(f"ЧАСТЬ 3{'a' if widths_tag=='L=1' else 'b'}. ОБУЧЕНИЕ, {widths_tag}"
              f" (медиана по {len(SEEDS)} seed)")
        if widths_tag == "L=2":
            print("Только цели, где второй слой содержателен (аддитивные")
            print("точно представимы при L=1). Глубина систематически -- в E5b.")
        print("=" * 92)
        print(f"{'цель':<14} " + " ".join(f"{l:>10}" for l in labels))
        for name in subset:
            tgt = normalized(name)
            widths = wf(tgt.d)
            r = train_all(tgt, widths)
            med = {k: statistics.median(v) for k, v in r.items()}
            store[name][f"train_{widths_tag}"] = {k: v for k, v in r.items()}
            print(f"{name:<14} " + " ".join(f"{med[l]:10.2e}" for l in labels))
        print()

    # ============ ЧАСТЬ 4: разделение объяснений ============
    print("=" * 92)
    print("ЧАСТЬ 4. РАЗДЕЛЕНИЕ ОБЪЯСНЕНИЙ (логика D-S3), только L = 1")
    print("=" * 92)
    print("G(потолок) против G(обучение): совпадение => природа АППРОКСИМАЦИОННАЯ")
    print(f"{'цель':<14} {'базис':<10} {'G(потолок)':>12} {'G(обуч)':>12} "
          f"{'E1/E0(согл)':>12}  вывод")
    for name in TARGETS_MD:
        s = store[name]
        if "matched_label" not in s:
            continue
        lab = s["matched_label"]
        tr = s["train_L=1"]
        eb_t, em_t = statistics.median(tr["B"]), statistics.median(tr[lab])
        g_tr = safe_ratio(eb_t, em_t)
        g_ce = s["gain_ceiling"]
        ratio = safe_ratio(em_t, s["ceiling"][lab])
        agree = (0.2 <= safe_ratio(g_tr, g_ce) <= 5.0)
        verdict = ("аппроксимационная" if agree and g_ce > 3
                   else "нет выигрыша" if g_ce <= 3
                   else "РАСХОЖДЕНИЕ -> оптимизация")
        print(f"{name:<14} {lab:<10} {g_ce:12.2e} {g_tr:12.2e} {ratio:12.2e}  "
              f"{verdict}")
    print()

    # ============ ЧАСТЬ 5: разброс по seed ============
    print("=" * 92)
    print("ЧАСТЬ 5. Разброс по seed (устойчивость выводов), L = 1")
    print("=" * 92)
    print(f"{'цель':<14} {'базис':<10} {'min':>11} {'медиана':>11} {'max':>11} "
          f"{'max/min':>9}")
    for name in TARGETS_MD:
        s = store[name]
        if "matched_label" not in s:
            continue
        for lab in ("B", s["matched_label"]):
            v = sorted(s["train_L=1"][lab])
            print(f"{name:<14} {lab:<10} {v[0]:11.2e} "
                  f"{statistics.median(v):11.2e} {v[-1]:11.2e} "
                  f"{v[-1]/max(v[0],1e-16):9.2f}")
    print()

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "raw", "E5-multidim.json")
    with open(out, "w") as fh:
        json.dump(store, fh, indent=1, default=float)
    print(f"[сохранено] {os.path.relpath(out)}")
    print("=" * 92)
    print("Статус результатов -- численные наблюдения. Валидация за агентом 12.")
    print("=" * 92)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    main()
