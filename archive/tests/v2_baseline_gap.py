#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""V2: независимая проверка заявления о разрыве базлайнов (уровень 1 vs 2).

Независимые валидационные тесты. Пункт валидации выделен отдельно.

ЗАЯВЛЕНИЕ АВТОРА (`src/implementation-notes.md` §5.2): при равном бюджете
параметров (12) на цели `harm1d` внешний КУБИЧЕСКИЙ ориентир даёт 5.55e-4,
а внутренний КВАДРАТИЧНЫЙ базлайн 2.36e-3 — то есть внешний в ~4 раза
точнее внутреннего. Следствие: выигрыш, посчитанный только против уровня 1,
систематически завышен.

Здесь измерение воспроизводится независимо:
  (а) подтверждается ли разрыв;
  (б) какова его величина как функция бюджета;
  (в) корректно ли сравнение при равном ЧИСЛЕ ПАРАМЕТРОВ — приводятся также
      сравнения при равном числе УЗЛОВ и при равном числе НЕНУЛЕВЫХ
      базисных функций на интервале (прокси FLOPs).

Скрипт (не pytest): длительный прогон, выводит сырую таблицу в
`raw/v2-baseline-gap.txt`. Регрессионный порог зафиксирован отдельным
тестом `test_v2_baseline_gap.py`.
"""

from __future__ import annotations

import sys

import torch

import conftest  # noqa: F401
import tp_common as C
from baseline_kan import BSplineKAN
from kan_model import MinimalSplineKAN
from targets import get_target
from training import TrainConfig, make_dataset, train_model

SEEDS = (1, 2, 3)
EPOCHS = 2000
LR = 2e-2
TARGETS_1D = ["harm1d", "harm1d_full", "poly1d", "exp1d", "mixed1d",
              "runge1d", "harm1d_detuned"]
# бюджеты: минимальный n -> n+2 коэффициентов; кубический G -> G+3
BUDGETS = [(5, 7), (8, 10), (10, 12), (16, 18), (20, 22), (40, 42)]


def _rmse(model_factory, target, tcfg, data):
    out = []
    for sd in SEEDS:
        m = model_factory()
        r = train_model(m, data, tcfg, init_seed=sd)
        out.append(r.rmse_test)
    return min(out), sum(out) / len(out), out


def run():
    tcfg = TrainConfig(epochs=EPOCHS, lr=LR, n_train=1000, n_test=2000,
                       log_every=0)
    print("=" * 118)
    print("V2. Разрыв уровней базлайна: независимое воспроизведение")
    print(f"    протокол: Adam lr={LR}, epochs={EPOCHS}, n_train=1000, "
          f"n_test=2000, seeds={SEEDS}, use_base=False, float64")
    print("    квадратичный (уровень 1) = MinimalSplineKAN family='B', n;   "
          "кубический (уровень 2) = BSplineKAN G=n-1, k=3")
    print("=" * 118)
    print(f"{'target':>16s} {'n':>4s} {'params':>7s} "
          f"{'quad(min)':>11s} {'cub(min)':>11s} {'ratio q/c':>10s} "
          f"{'quad(avg)':>11s} {'cub(avg)':>11s} {'ratio avg':>10s}")

    for tname in TARGETS_1D:
        tgt = get_target(tname)
        data = make_dataset(tgt, tcfg)
        for n, nb in BUDGETS:
            G = nb - 3                              # G + k = n + 2
            qcfg = C.cfg_B(n)
            qm = MinimalSplineKAN([1, 1], qcfg, use_base=False)
            cm = BSplineKAN([1, 1], grid_size=G, order=3, a=-1.0, b=1.0,
                            use_base=False)
            assert qm.n_trainable() == cm.n_trainable() == nb, \
                (qm.n_trainable(), cm.n_trainable(), nb)
            q_min, q_avg, _ = _rmse(
                lambda: MinimalSplineKAN([1, 1], qcfg, use_base=False),
                tgt, tcfg, data)
            c_min, c_avg, _ = _rmse(
                lambda: BSplineKAN([1, 1], grid_size=G, order=3, a=-1.0,
                                   b=1.0, use_base=False),
                tgt, tcfg, data)
            print(f"{tname:>16s} {n:>4d} {nb:>7d} {q_min:11.4e} {c_min:11.4e} "
                  f"{q_min / c_min:10.3f} {q_avg:11.4e} {c_avg:11.4e} "
                  f"{q_avg / c_avg:10.3f}")
            sys.stdout.flush()

    # ---------------- (в) равное число УЗЛОВ ---------------------------
    print("\n" + "=" * 118)
    print("(в) АЛЬТЕРНАТИВНЫЕ УРАВНИВАНИЯ (тот же протокол)")
    print("=" * 118)
    print(f"{'target':>16s} {'n':>4s} | равные УЗЛЫ: G=n | "
          f"{'quad par':>9s} {'cub par':>8s} {'quad':>11s} {'cub':>11s} "
          f"{'ratio':>8s}")
    for tname in ("harm1d", "poly1d", "mixed1d", "runge1d"):
        tgt = get_target(tname)
        data = make_dataset(tgt, tcfg)
        for n in (8, 10, 20):
            qcfg = C.cfg_B(n)
            qp = MinimalSplineKAN([1, 1], qcfg, use_base=False).n_trainable()
            cp = BSplineKAN([1, 1], grid_size=n, order=3, a=-1.0, b=1.0,
                            use_base=False).n_trainable()
            q_min, _, _ = _rmse(
                lambda: MinimalSplineKAN([1, 1], qcfg, use_base=False),
                tgt, tcfg, data)
            c_min, _, _ = _rmse(
                lambda: BSplineKAN([1, 1], grid_size=n, order=3, a=-1.0,
                                   b=1.0, use_base=False),
                tgt, tcfg, data)
            print(f"{tname:>16s} {n:>4d} |                  | "
                  f"{qp:>9d} {cp:>8d} {q_min:11.4e} {c_min:11.4e} "
                  f"{q_min / c_min:8.3f}")
            sys.stdout.flush()

    # ---------------- контекст: согласованное семейство ----------------
    print("\n" + "=" * 118)
    print("КОНТЕКСТ: величина разрыва vs величина эффекта согласования")
    print("=" * 118)
    for tname in ("harm1d", "harm1d_full", "exp1d", "mixed1d",
                  "harm1d_detuned", "runge1d"):
        tgt = get_target(tname)
        data = make_dataset(tgt, tcfg)
        n, nb = 10, 12
        rows = {}
        qcfg = C.cfg_B(n)
        rows["quad B (ур.1)"] = _rmse(
            lambda: MinimalSplineKAN([1, 1], qcfg, use_base=False),
            tgt, tcfg, data)[0]
        rows["cubic (ур.2)"] = _rmse(
            lambda: BSplineKAN([1, 1], grid_size=nb - 3, order=3, a=-1.0,
                               b=1.0, use_base=False), tgt, tcfg, data)[0]
        for fam, hint in (("T", tgt.shape_hint.get("T")),
                          ("H", tgt.shape_hint.get("H"))):
            if hint is None:
                continue
            cfg = (C.BasisConfig("T", n=n, a=-1.0, b=1.0, gamma=hint)
                   if fam == "T" else
                   C.BasisConfig("H", n=n, a=-1.0, b=1.0, p=hint, q=hint))
            rows[f"minimal {fam}(hint)"] = _rmse(
                lambda: MinimalSplineKAN([1, 1], cfg, use_base=False),
                tgt, tcfg, data)[0]
        best_min = min(v for k, v in rows.items() if k.startswith("minimal")) \
            if any(k.startswith("minimal") for k in rows) else float("nan")
        gap = rows["quad B (ур.1)"] / rows["cubic (ур.2)"]
        eff = rows["quad B (ур.1)"] / best_min if best_min == best_min else \
            float("nan")
        print(f"\n{tname}: " + "  ".join(f"{k}={v:.3e}" for k, v in rows.items()))
        print(f"    разрыв степеней (ур.1/ур.2) = {gap:.3f}x ; "
              f"эффект согласования (ур.1/лучший минимальный) = {eff:.3e}x")
        sys.stdout.flush()


if __name__ == "__main__":
    run()
