#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E0 -- аппроксимационная способность базиса БЕЗ обучения.

Матрица «цель x базис» через прямое решение линейной задачи наименьших
квадратов. Всё, что относится к оптимизации (инициализация, lr, число эпох),
из задачи исключено полностью, поэтому E0 измеряет ЧИСТО аппроксимационную
силу базиса.

Все цели нормированы на ||f||_inf = 1.
Внешний кубический ориентир считается в КАЖДОЙ цели (проектное решение/проектное решение).

Запуск: python run_E0.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
from common import (TARGETS_1D, GAMMA0, KAPPA0, basis_configs, cubic_basis_for,
                    edge_fn, fmt, lsq_generic, normalized, safe_ratio)  # noqa: E402
from minimal_kan.core.gate import run_gate                                # noqa: E402
from minimal_kan.core.lsq_fit import lsq_fit_edge                         # noqa: E402
from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis  # noqa: E402

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "raw"))
os.makedirs(OUT, exist_ok=True)

NS = [5, 10, 20, 40, 80]
t_start = time.perf_counter()

print("=" * 100)
print("E0 -- АППРОКСИМАЦИОННАЯ СПОСОБНОСТЬ БЕЗ ОБУЧЕНИЯ")
print("=" * 100)
print("Все цели нормированы на ||f||_inf = 1 (D-S14).")
print("Ошибка -- RMSE на независимой контрольной сетке (20011 точек).")
print(f"Согласованные параметры: gamma0 = {GAMMA0:g}, kappa0 = {KAPPA0:g}")
print("Звёздочкой (*) помечены СОГЛАСОВАННЫЕ варианты параметра формы.")
print()

# ---------------------------------------------------------------- проверка проектное решение
print("-" * 100)
print("Проверка применения нормировки (D-S14): ||f||_inf после нормировки")
print("-" * 100)
u = torch.linspace(-1, 1, 20001)
for nm in TARGETS_1D:
    tgt = normalized(nm)
    amp = float(edge_fn(tgt)(u).abs().max())
    status = "OK" if abs(amp - 1.0) < 1e-12 else "FAIL"
    print(f"  {nm:18s} scale={tgt.scale:8.4f} -> ||f||inf = {amp:.15f}  [{status}]")
    assert abs(amp - 1.0) < 1e-12, f"нормировка не применена для {nm}"
print()

results = {}     # (target, label, n) -> dict
gate_log = []

# ---------------------------------------------------------------- основная матрица
for nm in TARGETS_1D:
    tgt = normalized(nm)
    f = edge_fn(tgt)
    print("=" * 100)
    print(f"ЦЕЛЬ: {nm}   {tgt.formula}   [{tgt.structure}]   (нормировка /{tgt.scale:.4g})")
    match = {fam: tgt.match_level(fam) for fam in ("B", "T", "H")}
    print(f"  согласование по семействам: {match}")
    print("-" * 100)
    header = "  n    " + "".join(f"{lab:>12s}" for lab, _, _ in
                                 __import__("common").BASIS_GRID) + f"{'cubic':>12s}"
    print(header)

    for n in NS:
        row = [f"  {n:<5d}"]
        for lab, cfg in basis_configs(n):
            rep = run_gate(cfg)
            gate_log.append({"target": nm, "label": lab, "n": n, "ok": rep.ok,
                             "reasons": list(rep.reasons)})
            if not rep.ok:
                row.append(f"{'REJECT':>12s}")
                results[(nm, lab, n)] = {"rmse": float("nan"), "gate": False}
                continue
            r = lsq_fit_edge(cfg, f)
            results[(nm, lab, n)] = {"rmse": r.rmse, "linf": r.linf,
                                     "cond": r.cond, "gate": True,
                                     "n_basis": r.n_basis}
            row.append(f"{r.rmse:>12.2e}")

        # внешний кубический ориентир при УРАВНЕННОМ бюджете (G+k = n+2)
        cb = cubic_basis_for(n)
        rc = lsq_generic(lambda t, _b=cb: _b(t), f, "cubic", n)
        results[(nm, "cubic", n)] = {"rmse": rc.rmse, "linf": rc.linf,
                                     "cond": rc.cond, "gate": True,
                                     "n_basis": rc.n_basis}
        row.append(f"{rc.rmse:>12.2e}")
        print("".join(row))
    print()

# ---------------------------------------------------------------- диагональ
print("=" * 100)
print("ПРОВЕРКА ПРЕДСКАЗАНИЯ L4: диагональ (согласованные пары) -> машинная точность")
print("=" * 100)
DIAG = [("poly1d", "B"), ("harm1d", "T(g=4)*"), ("harm1d_full", "T(g=4)*"),
        ("exp1d", "H(k=3)*"), ("exp1d_full", "H(k=3)*")]
print(f"  {'цель':16s} {'базис':12s} " + "".join(f"{'n=' + str(n):>12s}" for n in NS))
diag_ok = True
for nm, lab in DIAG:
    cells = [results[(nm, lab, n)]["rmse"] for n in NS]
    print(f"  {nm:16s} {lab:12s} " + "".join(f"{c:>12.2e}" for c in cells))
    if max(cells) > 1e-12:
        diag_ok = False
print()
print(f"  ПРЕДСКАЗАНИЕ L4 {'ПОДТВЕРЖДЕНО' if diag_ok else 'НЕ ПОДТВЕРЖДЕНО'}: "
      f"все диагональные клетки {'<=' if diag_ok else '>'} 1e-12")
print()

# ---------------------------------------------------------------- выигрыш над B
print("=" * 100)
print("ВЫИГРЫШ НАД ВНУТРЕННИМ БАЗЛАЙНОМ:  G = E0(B) / E0(вариант)")
print("G > 1 -> вариант точнее базлайна. Порог машинной точности 1e-13 (A10).")
print("=" * 100)
for nm in TARGETS_1D:
    print(f"\n  ЦЕЛЬ {nm}")
    print(f"    {'базис':12s} " + "".join(f"{'n=' + str(n):>12s}" for n in NS))
    for lab, _, _ in __import__("common").BASIS_GRID:
        if lab == "B":
            continue
        cells = []
        for n in NS:
            k = (nm, lab, n)
            if k not in results or not results[k]["gate"]:
                cells.append("      REJECT")
                continue
            g = safe_ratio(results[(nm, "B", n)]["rmse"], results[k]["rmse"])
            cells.append(f"{g:>12.2e}")
        print(f"    {lab:12s} " + "".join(cells))
    cells = [f"{safe_ratio(results[(nm, 'B', n)]['rmse'], results[(nm, 'cubic', n)]['rmse']):>12.2e}"
             for n in NS]
    print(f"    {'cubic':12s} " + "".join(cells))

# ---------------------------------------------------------------- E0-gamma
print()
print("=" * 100)
print("E0-gamma -- РАССОГЛАСОВАНИЕ ПО ПАРАМЕТРУ")
print("Цель harm1d (частота gamma0 = 4). Базис T_gamma при gamma/gamma0 in [0.5, 2].")
print("Вопрос: требуется ли ТОЧНОЕ знание структуры цели или достаточно близости?")
print("=" * 100)
tgt = normalized("harm1d")
f = edge_fn(tgt)
ratios = [0.50, 0.70, 0.85, 0.90, 0.95, 0.98, 0.99, 1.00,
          1.01, 1.02, 1.05, 1.10, 1.15, 1.30, 1.50, 2.00]
gamma_scan = {}
for n in (10, 20, 40):
    eb = lsq_fit_edge(BasisConfig("B", n), f).rmse
    print(f"\n  n = {n}   (E0 базлайна B = {eb:.3e})")
    print(f"    {'g/g0':>7s} {'gamma':>8s} {'E0':>12s} {'G=E0(B)/E0(T)':>16s}")
    for r in ratios:
        g = GAMMA0 * r
        cfg = BasisConfig("T", n, gamma=g)
        rep = run_gate(cfg)
        if not rep.ok:
            print(f"    {r:>7.2f} {g:>8.3f} {'REJECT':>12s}")
            continue
        e = lsq_fit_edge(cfg, f).rmse
        gain = safe_ratio(eb, e)
        gamma_scan[(n, r)] = {"gamma": g, "rmse": e, "gain": gain}
        mark = "  <-- согласовано" if abs(r - 1.0) < 1e-12 else ""
        print(f"    {r:>7.2f} {g:>8.3f} {e:>12.2e} {gain:>16.2e}{mark}")

print()
print("=" * 100)
print(f"Готово за {time.perf_counter() - t_start:.1f} с")
print("=" * 100)

# ---------------------------------------------------------------- сохранение
payload = {
    "ns": NS,
    "targets": TARGETS_1D,
    "gamma0": GAMMA0, "kappa0": KAPPA0,
    "matrix": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in results.items()},
    "gamma_scan": {f"{k[0]}|{k[1]}": v for k, v in gamma_scan.items()},
    "gate_log": gate_log,
    "diag_ok": diag_ok,
}
with open(os.path.join(OUT, "E0-matrix.json"), "w") as fh:
    json.dump(payload, fh, indent=1)
print(f"JSON: {os.path.join(OUT, 'E0-matrix.json')}")
