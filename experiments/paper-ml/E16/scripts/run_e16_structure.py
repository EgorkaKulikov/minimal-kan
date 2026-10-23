#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E16 -- структурные классы целевых функций (полнота таксономии заявки).

Сводит в единую таблицу структурные классы целей: полиномиальные,
гармонические, экспоненциальные, смешанные компоненты; аддитивная,
сепарабельная и композиционная структура. План -- [внутр. документ].

Протокол намеренно совпадает с блоком E5-E6 (n=10, Adam, lr=1e-2, 1200 эпох,
seeds 1..3, метрика -- лучшая достигнутая ошибка на независимой выборке),
чтобы числа были сопоставимы с уже опубликованными в служебных отчётах.
Файлы `src/` не изменяются: две дополнительные цели определены локально.

Все цели нормированы на ||f||_inf = 1: без нормировки измерялась бы
амплитуда цели, а не базис.
"""
from __future__ import annotations

import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
from common_e56 import (BASIS_GRID_MD, MinimalSplineBasis, NormalizedTarget,
                        TrainConfig, basis_configs_md, cubic_basis_for,
                        joint_lsq_L1, make_model, normalized, run_training,
                        safe_ratio)
from minimal_kan.core.targets import (GAMMA_BASIS, GAMMA_X, KAPPA_BASIS, KAPPA_X, TARGETS,
                     TargetFunction)

N = 10
SEEDS = (1, 2, 3)
USE_BASE = False
TRAIN = TrainConfig(epochs=1200, optimizer="adam", lr=1e-2,
                    n_train=1200, n_test=3000, log_every=0)

LABELS = [l for l, _, _ in BASIS_GRID_MD] + ["cubic"]


def _u(x):
    return 2.0 * x - 1.0


def _mix2d_three(x):
    """Три разнотипные компоненты в ОДНОЙ функции: полином, гармоника, sh."""
    u1, u2 = _u(x[..., 0]), _u(x[..., 1])
    return (0.4 * u1 * u1 + torch.sin(GAMMA_X * x[..., 0])
            + 0.3 * torch.sinh(KAPPA_X * u2))


def _comp2d_poly(x):
    """Композиция с ПОЛИНОМИАЛЬНОЙ внешней функцией: ((u1+u2)/2)^2.

    Контроль: у comp2d_harm и comp2d_exp внешняя функция неполиномиальна, и
    ни один базис не выделяется. Здесь внешняя функция лежит в
    span{1,u,u^2} точно, поэтому при L=2 полиномиальный базис обязан
    отделиться -- иначе отрицательный вывод о композиционных целях нельзя
    относить к композиции как таковой.
    """
    return (0.5 * (_u(x[..., 0]) + _u(x[..., 1]))) ** 2


LOCAL_TARGETS = {
    "mix2d_three": TargetFunction(
        "mix2d_three", 2, _mix2d_three,
        f"0.4u_1^2 + sin({GAMMA_X:g}x_1) + 0.3sh({KAPPA_X:g}u_2)", "mixed",
        matched={"B": "none", "T": "none", "H": "none"},
        shape_hint={"T": GAMMA_BASIS, "H": KAPPA_BASIS},
        note="Три разнотипные компоненты в одной функции; единого "
             "согласованного порождающего пространства не существует."),
    "comp2d_poly": TargetFunction(
        "comp2d_poly", 2, _comp2d_poly, "((u_1+u_2)/2)^2", "compositional",
        matched={"B": "approx", "T": "none", "H": "none"},
        note="Композиция с полиномиальной внешней функцией; контроль к "
             "comp2d_harm / comp2d_exp."),
}

# Порядок предъявления в таблицах: категория заявки -> цель.
TARGETS_E16 = [
    "add2d_poly",      # полиномиальные, аддитивная структура
    "mixed1d",         # смешанные компоненты, 1D
    "mix2d_three",     # смешанные компоненты, 2D
    "sep2d_harm",      # сепарабельная, гармоническая
    "sep2d_exp",       # сепарабельная, экспоненциальная
    "comp2d_harm",     # композиционная, гармоническая
    "comp2d_exp",      # композиционная, экспоненциальная
    "comp2d_poly",     # композиционная, полиномиальная внешняя (контроль)
]

# Цели, для которых однослойная архитектура структуру НЕ представляет:
# для них дополнительно измеряется обучение при L = 2.
TARGETS_L2 = ["sep2d_harm", "sep2d_exp",
              "comp2d_harm", "comp2d_exp", "comp2d_poly"]

# Потолки, зафиксированные в [внутр. документ] (часть 1). Нужны для
# перепроверки: числа E16 пересчитываются, а не копируются.
REFERENCE_CEILING = {
    "add2d_poly":  {"B": 1.25e-15, "T(g=4)*": 7.12e-04, "H(k=3)*": 3.91e-04,
                    "cubic": 1.98e-15},
    "sep2d_harm":  {"B": 4.84e-01, "T(g=4)*": 4.84e-01, "H(k=3)*": 4.84e-01,
                    "cubic": 4.84e-01},
    "sep2d_exp":   {"B": 9.93e-02, "T(g=4)*": 9.93e-02, "H(k=3)*": 9.93e-02,
                    "cubic": 9.94e-02},
    "comp2d_harm": {"B": 5.71e-01, "T(g=4)*": 5.71e-01, "H(k=3)*": 5.71e-01,
                    "cubic": 5.71e-01},
    "comp2d_exp":  {"B": 5.98e-02, "T(g=4)*": 5.98e-02, "H(k=3)*": 5.98e-02,
                    "cubic": 5.99e-02},
}


def target_of(name):
    """Нормированная цель: из реестра `src/targets.py` либо локальная."""
    if name in LOCAL_TARGETS:
        return NormalizedTarget(LOCAL_TARGETS[name])
    return normalized(name)


def ceilings_for(tgt, n=N):
    """Потолки всех вариантов базиса при L = 1 (прямое НК, без обучения)."""
    out = {}
    for lab, cfg in basis_configs_md(n):
        b = MinimalSplineBasis(cfg)
        out[lab] = joint_lsq_L1(lambda t: b.basis(t), tgt, lab, n)
    cb = cubic_basis_for(n)
    out["cubic"] = joint_lsq_L1(
        lambda t: cb(t.unsqueeze(-1)).squeeze(-2), tgt, "cubic", n)
    return out


def train_all(tgt, widths, n=N):
    """Обучение всех вариантов при идентичных условиях (однофакторность)."""
    res = {}
    for lab, cfg in basis_configs_md(n):
        res[lab] = [run_training(make_model(lab, cfg, widths, USE_BASE, n),
                                 tgt, TRAIN, seed=s)["rmse"] for s in SEEDS]
    res["cubic"] = [run_training(make_model("cubic", None, widths, USE_BASE, n),
                                 tgt, TRAIN, seed=s)["rmse"] for s in SEEDS]
    return res


def main() -> None:
    print("=" * 96)
    print("E16 -- СТРУКТУРНЫЕ КЛАССЫ ЦЕЛЕВЫХ ФУНКЦИЙ")
    print("=" * 96)
    print(f"n = {N}, seeds = {SEEDS}, use_base = {USE_BASE}")
    print(f"Протокол обучения: {TRAIN.describe()}")
    print("Часть 1 (потолки) от протокола обучения не зависит.")
    print()

    store = {}

    # ------------------------------------------------------------------
    print("=" * 96)
    print("ЧАСТЬ 0. Нормировка амплитуды (D-S14): фактические масштабы")
    print("=" * 96)
    print(f"{'цель':<14} {'d':>2} {'структура':<15} {'||f||_inf':>12}  формула")
    tg = {}
    for name in TARGETS_E16:
        t = target_of(name)
        tg[name] = t
        print(f"{name:<14} {t.d:>2} {t.structure:<15} {t.scale:12.4g}  "
              f"{t.formula}")
    print()
    print("Все цели далее рассматриваются нормированными на ||f||_inf = 1.")
    print()

    # ------------------------------------------------------------------
    print("=" * 96)
    print("ЧАСТЬ 1. Потолок при L = 1 БЕЗ ОБУЧЕНИЯ (оптимизация исключена)")
    print("=" * 96)
    print(f"{'цель':<14} {'структура':<15} {'kind':<10} " +
          " ".join(f"{l:>10}" for l in LABELS))
    for name in TARGETS_E16:
        t = tg[name]
        cs = ceilings_for(t)
        store[name] = {
            "d": t.d, "structure": t.structure, "formula": t.formula,
            "amplitude": t.scale, "kind": cs["B"].kind,
            "ceiling": {k: v.rmse for k, v in cs.items()},
            "ceiling_linf": {k: v.linf for k, v in cs.items()},
            "cond": {k: v.cond for k, v in cs.items()},
            "matched": dict(t.matched),
        }
        print(f"{name:<14} {t.structure:<15} {cs['B'].kind:<10} " +
              " ".join(f"{cs[l].rmse:10.2e}" for l in LABELS))
    print()
    print("kind='exact-L1': L=1 представляет структуру точно -> потолок ЗАДАЧИ;")
    print("kind='arch-L1' : L=1 структуру не представляет -> потолок")
    print("                 ОДНОСЛОЙНОЙ АРХИТЕКТУРЫ, но не задачи.")
    print()

    # ------------------------------------------------------------------
    print("=" * 96)
    print("ЧАСТЬ 2. ПЕРЕПРОВЕРКА чисел E5-E6 (свежий прогон против отчёта)")
    print("=" * 96)
    print(f"{'цель':<14} {'базис':<10} {'E16':>11} {'E5-E6':>11} "
          f"{'откл., %':>10}  статус")
    max_dev = 0.0
    deviations = []
    for name, ref in REFERENCE_CEILING.items():
        if name not in store:
            continue
        for lab, old in ref.items():
            new = store[name]["ceiling"][lab]
            if max(new, old) < 1e-13:      # обе величины на машинном полу
                dev, status = 0.0, "оба на машинном полу"
            else:
                dev = 100.0 * (new - old) / old
                status = "совпадает" if abs(dev) <= 5.0 else "РАСХОЖДЕНИЕ"
            max_dev = max(max_dev, abs(dev))
            if abs(dev) > 5.0:
                deviations.append((name, lab, new, old, dev))
            print(f"{name:<14} {lab:<10} {new:11.2e} {old:11.2e} "
                  f"{dev:10.2f}  {status}")
    store["_recheck"] = {"max_abs_dev_pct": max_dev,
                         "deviations": deviations}
    print()
    print(f"Максимальное отклонение по всем клеткам: {max_dev:.2f} %")
    print()

    # ------------------------------------------------------------------
    for tag, wf, subset in (("L=1", lambda d: [d, 1], TARGETS_E16),
                            ("L=2", lambda d: [d, 2, 1], TARGETS_L2)):
        print("=" * 96)
        print(f"ЧАСТЬ 3{'a' if tag == 'L=1' else 'b'}. ОБУЧЕНИЕ, {tag} "
              f"(медиана по {len(SEEDS)} seed)")
        if tag == "L=2":
            print("Только цели, структуру которых однослойная сеть не "
                  "представляет.")
        print("=" * 96)
        print(f"{'цель':<14} " + " ".join(f"{l:>10}" for l in LABELS))
        for name in subset:
            t = tg[name]
            r = train_all(t, wf(t.d))
            store[name][f"train_{tag}"] = r
            med = {k: statistics.median(v) for k, v in r.items()}
            store[name][f"train_{tag}_median"] = med
            print(f"{name:<14} " +
                  " ".join(f"{med[l]:10.2e}" for l in LABELS))
        print()

    # ------------------------------------------------------------------
    print("=" * 96)
    print("ЧАСТЬ 4. Наблюдаем ли выбор базиса? Разброс по вариантам")
    print("=" * 96)
    print("spread = max_вар E / min_вар E. Значение около 1 означает, что")
    print("ошибка определяется не базисом, а архитектурой.")
    print(f"{'цель':<14} {'структура':<15} {'spread(потолок)':>16} "
          f"{'spread(L=1)':>13} {'spread(L=2)':>13}")
    for name in TARGETS_E16:
        s = store[name]
        row = []
        for key in ("ceiling", "train_L=1_median", "train_L=2_median"):
            v = s.get(key)
            if not v:
                row.append(None)
                continue
            vals = [v[l] for l in LABELS]
            row.append(safe_ratio(max(vals), min(vals)))
        s["spread"] = {"ceiling": row[0], "train_L1": row[1],
                       "train_L2": row[2]}
        cells = " ".join(f"{x:16.3g}" if i == 0 else f"{x:13.3g}"
                         if x is not None else
                         ("—".rjust(16) if i == 0 else "—".rjust(13))
                         for i, x in enumerate(row))
        print(f"{name:<14} {s['structure']:<15} {cells}")
    print()

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "raw")
    with open(os.path.join(out_dir, "E16-structure.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"n": N, "seeds": list(SEEDS), "use_base": USE_BASE,
                   "train": TRAIN.describe(), "labels": LABELS,
                   "targets": TARGETS_E16, "targets_L2": TARGETS_L2,
                   "data": store}, fh, ensure_ascii=False, indent=1,
                  default=str)
    print("JSON записан: raw/E16-structure.json")


if __name__ == "__main__":
    main()
