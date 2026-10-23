#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E1 -- та же матрица «цель x базис», но через ГРАДИЕНТНОЕ ОБУЧЕНИЕ.

Каждое число сопровождается потолком E0: их отношение и есть
инструмент разделения «базис сильнее» от «оптимизация удобнее».

Абляция по инициализации (часть E4b): прогон при ОБЕИХ схемах
('coef' и 'function'). Расхождение выводов между схемами -- самостоятельный
результат о хрупкости сравнений. Выбор схемы по выгодности ЗАПРЕЩЁН.

Все цели нормированы на ||f||_inf = 1.

Запуск: python run_E1.py
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (BASIS_GRID, TARGETS_1D, GAMMA0, KAPPA0, basis_configs,
                    cubic_basis_for, edge_fn, lsq_generic, normalized,
                    safe_ratio)                          # noqa: E402
from baseline_kan import BSplineKAN                      # noqa: E402
from gate import run_gate                                # noqa: E402
from init_schemes import InitConfig                      # noqa: E402
from kan_model import MinimalSplineKAN                   # noqa: E402
from lsq_fit import lsq_fit_edge                         # noqa: E402
from minimal_spline_basis import BasisConfig             # noqa: E402
from training import (TrainConfig, make_dataset, set_determinism,
                      train_model, environment_info)     # noqa: E402

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "raw"))
os.makedirs(OUT, exist_ok=True)

N_GRID = 10                     # разрешение основной матрицы
SEEDS = (1, 2, 3, 4, 5)         # 5 независимых запусков
WIDTHS = [1, 1]                 # одно ребро: прямая сопоставимость с E0
SCHEMES = ("coef", "function")

TC = TrainConfig(epochs=2000, optimizer="adam", lr=2e-2,
                 n_train=1000, n_test=2000,
                 data_seed=20240101, log_every=0)

set_determinism(12345)
t_start = time.perf_counter()

print("=" * 104)
print("E1 -- МАТРИЦА «ЦЕЛЬ x БАЗИС» С ГРАДИЕНТНЫМ ОБУЧЕНИЕМ")
print("=" * 104)
print(f"Окружение: {environment_info()}")
print(f"Протокол (ЕДИНЫЙ для всех вариантов, A7): {TC.describe()}")
print(f"Топология {WIDTHS}, n = {N_GRID}, seeds = {SEEDS}")
print("Метрика: RMSE на независимой тестовой выборке; приводится МЕДИАНА по seed.")
print("Цели нормированы на ||f||_inf = 1 (D-S14).")
print()

res = {}       # (scheme, target, label) -> dict
ceil = {}      # (target, label) -> потолок E0

for scheme in SCHEMES:
    init = InitConfig(scheme=scheme, sigma=0.1)
    print("#" * 104)
    print(f"# СХЕМА ИНИЦИАЛИЗАЦИИ: {scheme!r}   ({init.describe()})")
    print("#" * 104)

    for nm in TARGETS_1D:
        tgt = normalized(nm)
        f = edge_fn(tgt)
        data = make_dataset(tgt, TC)
        print()
        print(f"  ЦЕЛЬ {nm}  [{tgt.structure}]  {tgt.formula}")
        print(f"    {'базис':12s} {'E1 медиана':>12s} {'E1 min':>11s} {'E1 max':>11s} "
              f"{'E0 потолок':>12s} {'E1/E0':>10s} {'G=B/вар':>10s} {'пар.':>6s}")

        # базлайн считаем первым: нужен для отношения G
        base_med = None
        rows = []
        for lab, cfg in basis_configs(N_GRID):
            rep = run_gate(cfg)
            if not rep.ok:
                rows.append((lab, None))
                continue
            e0 = lsq_fit_edge(cfg, f).rmse
            ceil[(nm, lab)] = e0
            errs = []
            for sd in SEEDS:
                m = MinimalSplineKAN(WIDTHS, cfg, use_base=False, init=init)
                r = train_model(m, data, TC, init_seed=sd, gate_report=rep)
                errs.append(r.rmse_test)
                npar = r.n_params
            med = statistics.median(errs)
            rows.append((lab, {"median": med, "min": min(errs), "max": max(errs),
                               "e0": e0, "all": errs, "n_params": npar}))
            if lab == "B":
                base_med = med

        # внешний кубический ориентир (проектное решение/проектное решение): в КАЖДОЙ цели
        cb = cubic_basis_for(N_GRID)
        e0c = lsq_generic(lambda t, _b=cb: _b(t), f, "cubic", N_GRID).rmse
        ceil[(nm, "cubic")] = e0c
        errs = []
        for sd in SEEDS:
            m = BSplineKAN(WIDTHS, grid_size=N_GRID - 1, order=3,
                           use_base=False, sigma_c=0.1)
            r = train_model(m, data, TC, init_seed=sd)
            errs.append(r.rmse_test)
            nparc = r.n_params
        rows.append(("cubic", {"median": statistics.median(errs),
                               "min": min(errs), "max": max(errs), "e0": e0c,
                               "all": errs, "n_params": nparc}))

        for lab, d in rows:
            if d is None:
                print(f"    {lab:12s} {'GATE REJECT':>12s}")
                res[(scheme, nm, lab)] = {"gate": False}
                continue
            g = safe_ratio(base_med, d["median"]) if base_med is not None else float("nan")
            print(f"    {lab:12s} {d['median']:>12.2e} {d['min']:>11.2e} {d['max']:>11.2e} "
                  f"{d['e0']:>12.2e} {safe_ratio(d['median'], d['e0']):>10.2e} "
                  f"{g:>10.2e} {d['n_params']:>6d}")
            d["gate"] = True
            d["gain_vs_B"] = g
            res[(scheme, nm, lab)] = d
    print()

# ---------------------------------------------------------------- сводка
print("=" * 104)
print("СВОДКА 1: ВЫИГРЫШ СОГЛАСОВАННОГО БАЗИСА НАД БАЗЛАЙНОМ, G = E1(B)/E1(согл.)")
print("Сопоставление E0 (без обучения) и E1 (с обучением) -- логика D-S3.")
print("=" * 104)
DIAG = [("poly1d", "B"), ("harm1d", "T(g=4)*"), ("harm1d_full", "T(g=4)*"),
        ("exp1d", "H(k=3)*"), ("exp1d_full", "H(k=3)*")]
print(f"  {'цель':16s} {'согл.базис':12s} {'схема':9s} "
      f"{'G(E0)':>10s} {'G(E1)':>10s} {'вывод D-S3':>28s}")
for nm, lab in DIAG:
    if lab == "B":
        continue
    for scheme in SCHEMES:
        b0 = ceil[(nm, "B")]
        g0 = safe_ratio(b0, ceil[(nm, lab)])
        d = res[(scheme, nm, lab)]
        g1 = d.get("gain_vs_B", float("nan"))
        if g0 > 2 and g1 > 2:
            verdict = "аппроксимационная природа"
        elif g0 <= 2 and g1 > 2:
            verdict = "ОПТИМИЗАЦИОННЫЙ артефакт"
        elif g0 > 2 >= g1:
            verdict = "обучение не добирает"
        else:
            verdict = "выигрыша нет"
        print(f"  {nm:16s} {lab:12s} {scheme:9s} {g0:>10.2e} {g1:>10.2e} {verdict:>28s}")

print()
print("=" * 104)
print("СВОДКА 2: РАСХОДЯТСЯ ЛИ ВЫВОДЫ МЕЖДУ СХЕМАМИ ИНИЦИАЛИЗАЦИИ (абляция E4b)")
print("=" * 104)
print(f"  {'цель':16s} {'базис':12s} {'E1 coef':>12s} {'E1 function':>12s} "
      f"{'отношение':>12s}")
n_diverge = 0
for nm in TARGETS_1D:
    for lab, _, _ in BASIS_GRID:
        a = res.get(("coef", nm, lab))
        b = res.get(("function", nm, lab))
        if not a or not b or not a.get("gate") or not b.get("gate"):
            continue
        rr = safe_ratio(a["median"], b["median"])
        if rr > 3.0 or rr < 1 / 3.0:
            n_diverge += 1
            print(f"  {nm:16s} {lab:12s} {a['median']:>12.2e} {b['median']:>12.2e} "
                  f"{rr:>12.2e}  <-- расхождение")
print(f"\n  Клеток с расхождением более чем в 3 раза: {n_diverge}")

print()
print("=" * 104)
print(f"Готово за {time.perf_counter() - t_start:.1f} с")
print("=" * 104)

with open(os.path.join(OUT, "E1-matrix.json"), "w") as fh:
    json.dump({"n": N_GRID, "seeds": list(SEEDS), "widths": WIDTHS,
               "schemes": list(SCHEMES),
               "train": TC.describe(),
               "res": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in res.items()},
               "ceil": {f"{k[0]}|{k[1]}": v for k, v in ceil.items()}},
              fh, indent=1)
print(f"JSON: {os.path.join(OUT, 'E1-matrix.json')}")
