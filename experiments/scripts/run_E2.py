#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E2 -- ошибка против ЧИСЛА УЗЛОВ.

Извлекаемые величины:
  (а) наблюдаемый порядок сходимости (наклон log E по log n);
  (б) ЧИСЛО УЗЛОВ до заданной точности 1e-3 / 1e-5 / 1e-7  -- прямой ответ на RQ5;
  (в) проверка фальсифицируемого предсказания автора доказательств:
      dim V_phi / dim S(X) = 3/(n+2) убывает  =>  преимущество согласованного
      базиса должно ПАДАТЬ с ростом n.
      Опровержение: отношение E(B)/E(согл.) не убывает с n.

Часть (в) требует осторожности: на согласованной паре ошибка лежит на уровне
машинной точности при ЛЮБОМ n, поэтому отношение E(B)/E(согл.) там
определяется порогом A10 и не несёт информации. Поэтому предсказание
проверяется на клетках ПРИБЛИЖЁННОГО согласования, где обе ошибки
содержательны.

Запуск: python run_E2.py
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (BASIS_GRID, TARGETS_1D, GAMMA0, basis_configs,
                    convergence_order, cubic_basis_for, edge_fn, lsq_generic,
                    nodes_for_accuracy, normalized, safe_ratio,
                    EPS_FLOOR)                           # noqa: E402
from gate import run_gate                                # noqa: E402
from init_schemes import InitConfig                      # noqa: E402
from kan_model import MinimalSplineKAN                   # noqa: E402
from lsq_fit import lsq_fit_edge                         # noqa: E402
from minimal_spline_basis import BasisConfig             # noqa: E402
from training import TrainConfig, make_dataset, set_determinism, train_model  # noqa: E402

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "raw"))
os.makedirs(OUT, exist_ok=True)

NS_E0 = [5, 10, 20, 40, 80, 160]
NS_E1 = [5, 10, 20, 40]
SEEDS = (1, 2, 3)
EPSILONS = [1e-3, 1e-5, 1e-7]

set_determinism(12345)
t0 = time.perf_counter()

print("=" * 104)
print("E2 -- ОШИБКА ПРОТИВ ЧИСЛА УЗЛОВ")
print("=" * 104)
print(f"E0: n = {NS_E0};  E1: n = {NS_E1}, seeds = {SEEDS} (медиана)")
print(f"Порог машинной точности (A10): {EPS_FLOOR:g}")
print("Цели нормированы на ||f||_inf = 1 (D-S14).")
print()

curves_e0 = {}     # (target,label) -> {n: rmse}
curves_e1 = {}

# ================================================================= E0-кривые
print("=" * 104)
print("ЧАСТЬ 1. Кривые E0 (без обучения) и порядок сходимости")
print("=" * 104)
for nm in TARGETS_1D:
    tgt = normalized(nm)
    f = edge_fn(tgt)
    print(f"\n  ЦЕЛЬ {nm}  [{tgt.structure}]")
    print(f"    {'базис':12s} " + "".join(f"{'n=' + str(n):>11s}" for n in NS_E0)
          + f"{'порядок':>10s}")
    for lab, _, _ in BASIS_GRID:
        vals, ok = {}, True
        cells = []
        for n in NS_E0:
            cfgs = dict(basis_configs(n))
            if lab not in cfgs:
                cells.append(f"{'—':>11s}")
                continue
            cfg = cfgs[lab]
            if not run_gate(cfg).ok:
                cells.append(f"{'REJECT':>11s}")
                continue
            e = lsq_fit_edge(cfg, f).rmse
            vals[n] = e
            cells.append(f"{e:>11.2e}")
        curves_e0[(nm, lab)] = vals
        p = convergence_order(list(vals), list(vals.values()))
        cells.append(f"{p:>10.2f}" if p is not None else f"{'—':>10s}")
        print(f"    {lab:12s} " + "".join(cells))

    vals, cells = {}, []
    for n in NS_E0:
        cb = cubic_basis_for(n)
        e = lsq_generic(lambda t, _b=cb: _b(t), f, "cubic", n).rmse
        vals[n] = e
        cells.append(f"{e:>11.2e}")
    curves_e0[(nm, "cubic")] = vals
    p = convergence_order(list(vals), list(vals.values()))
    cells.append(f"{p:>10.2f}" if p is not None else f"{'—':>10s}")
    print(f"    {'cubic':12s} " + "".join(cells))

# ================================================================= RQ5
print()
print("=" * 104)
print("ЧАСТЬ 2 (RQ5). ЧИСЛО УЗЛОВ n, НЕОБХОДИМОЕ ДЛЯ ДОСТИЖЕНИЯ ТОЧНОСТИ")
print("Прочерк = не достигнуто при n <= %d. Значения интерполированы по кривой E0." % NS_E0[-1])
print("=" * 104)
rq5 = {}
for nm in TARGETS_1D:
    print(f"\n  ЦЕЛЬ {nm}")
    print(f"    {'базис':12s} " + "".join(f"{'eps=' + f'{e:.0e}':>14s}" for e in EPSILONS))
    for lab in [l for l, _, _ in BASIS_GRID] + ["cubic"]:
        v = curves_e0.get((nm, lab), {})
        if not v:
            continue
        cells = []
        for eps in EPSILONS:
            n_req = nodes_for_accuracy(list(v), list(v.values()), eps)
            rq5[(nm, lab, eps)] = n_req
            cells.append(f"{n_req:>14.1f}" if n_req is not None else f"{'—':>14s}")
        print(f"    {lab:12s} " + "".join(cells))

print()
print("=" * 104)
print("ЧАСТЬ 2-бис. ЭКОНОМИЯ УЗЛОВ согласованного базиса относительно базлайна B")
print("Отношение n(B) / n(согласованный) при одной и той же точности.")
print("=" * 104)
DIAG = {"harm1d": "T(g=4)*", "harm1d_full": "T(g=4)*",
        "exp1d": "H(k=3)*", "exp1d_full": "H(k=3)*",
        "harm1d_detuned": "T(g=6)"}
print(f"  {'цель':16s} {'базис':12s} " + "".join(f"{'eps=' + f'{e:.0e}':>14s}" for e in EPSILONS))
for nm, lab in DIAG.items():
    cells = []
    for eps in EPSILONS:
        nb, nv = rq5.get((nm, "B", eps)), rq5.get((nm, lab, eps))
        if nb is None and nv is not None:
            cells.append(f"{'>' + f'{NS_E0[-1]/nv:.1f}':>14s}")
        elif nb is None or nv is None:
            cells.append(f"{'—':>14s}")
        else:
            cells.append(f"{nb / nv:>14.2f}")
    print(f"  {nm:16s} {lab:12s} " + "".join(cells))

# ================================================================= (в)
print()
print("=" * 104)
print("ЧАСТЬ 3. ПРОВЕРКА ПРЕДСКАЗАНИЯ: преимущество должно ПАДАТЬ с ростом n")
print("Основание: dim V_phi / dim S(X) = 3/(n+2) убывает.")
print("Проверяется на клетках ПРИБЛИЖЁННОГО согласования (на точном согласовании")
print("ошибка на уровне машинной точности, отношение определяется порогом A10).")
print("=" * 104)
print(f"  {'цель':18s} {'базис':12s} " + "".join(f"{'n=' + str(n):>11s}" for n in NS_E0)
      + f"{'тренд':>12s}")
pred = {}
for nm, lab in [("harm1d_detuned", "T(g=6)"), ("harm1d_detuned", "T(g=4)*"),
                ("harm1d_two_freq", "T(g=8)"), ("harm1d_two_freq", "T(g=6)"),
                ("exp1d", "H(k=1.5)"), ("harm1d", "T(g=2)"),
                ("runge1d", "T(g=8)"), ("mixed1d", "T(g=2)")]:
    vb, vv = curves_e0.get((nm, "B"), {}), curves_e0.get((nm, lab), {})
    gains, cells = [], []
    for n in NS_E0:
        if n in vb and n in vv:
            g = safe_ratio(vb[n], vv[n])
            gains.append((n, g))
            cells.append(f"{g:>11.3f}")
        else:
            cells.append(f"{'—':>11s}")
    if len(gains) >= 2:
        trend = "убывает" if gains[-1][1] < gains[0][1] * 0.95 else (
            "растёт" if gains[-1][1] > gains[0][1] * 1.05 else "постоянно")
    else:
        trend = "—"
    pred[(nm, lab)] = {"gains": gains, "trend": trend}
    print(f"  {nm:18s} {lab:12s} " + "".join(cells) + f"{trend:>12s}")

print()
print(f"  3/(n+2) для n={NS_E0}: " +
      ", ".join(f"{3/(n+2):.4f}" for n in NS_E0))

# ================================================================= E1-кривые
print()
print("=" * 104)
print("ЧАСТЬ 4. Кривые E1 (с обучением) против потолка E0")
print("=" * 104)
TC = TrainConfig(epochs=2000, optimizer="adam", lr=2e-2,
                 n_train=1000, n_test=2000, data_seed=20240101, log_every=0)
init = InitConfig(scheme="function", sigma=0.1)
SEL = {"poly1d": ["B", "T(g=4)*"],
       "harm1d": ["B", "T(g=4)*"],
       "exp1d": ["B", "H(k=3)*"],
       "harm1d_detuned": ["B", "T(g=6)"],
       "mixed1d": ["B", "T(g=2)"]}
for nm, labs in SEL.items():
    tgt = normalized(nm)
    f = edge_fn(tgt)
    data = make_dataset(tgt, TC)
    print(f"\n  ЦЕЛЬ {nm}")
    print(f"    {'базис':12s} " + "".join(f"{'n=' + str(n):>23s}" for n in NS_E1))
    print(f"    {'':12s} " + "".join(f"{'E1':>11s}{'E0':>12s}" for _ in NS_E1))
    for lab in labs:
        vals, cells = {}, []
        for n in NS_E1:
            cfgs = dict(basis_configs(n))
            if lab not in cfgs:
                cells.append(f"{'—':>23s}")
                continue
            cfg = cfgs[lab]
            rep = run_gate(cfg)
            if not rep.ok:
                cells.append(f"{'REJECT':>23s}")
                continue
            e0 = lsq_fit_edge(cfg, f).rmse
            errs = []
            for sd in SEEDS:
                m = MinimalSplineKAN([1, 1], cfg, use_base=False, init=init)
                errs.append(train_model(m, data, TC, init_seed=sd,
                                        gate_report=rep).rmse_test)
            med = statistics.median(errs)
            vals[n] = med
            cells.append(f"{med:>11.2e}{e0:>12.2e}")
        curves_e1[(nm, lab)] = vals
        print(f"    {lab:12s} " + "".join(cells))

print()
print("=" * 104)
print(f"Готово за {time.perf_counter() - t0:.1f} с")
print("=" * 104)

with open(os.path.join(OUT, "E2-curves.json"), "w") as fh:
    json.dump({"ns_e0": NS_E0, "ns_e1": NS_E1, "eps": EPSILONS,
               "curves_e0": {f"{k[0]}|{k[1]}": v for k, v in curves_e0.items()},
               "curves_e1": {f"{k[0]}|{k[1]}": v for k, v in curves_e1.items()},
               "rq5": {f"{k[0]}|{k[1]}|{k[2]:.0e}": v for k, v in rq5.items()},
               "pred": {f"{k[0]}|{k[1]}": v for k, v in pred.items()}},
              fh, indent=1)
print(f"JSON: {os.path.join(OUT, 'E2-curves.json')}")
