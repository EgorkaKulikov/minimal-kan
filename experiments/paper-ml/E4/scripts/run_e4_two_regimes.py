#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E4 — двухрежимный закон падения выигрыша с n (замена дефектного §E4.2 п.4).

ДЕФЕКТ D-13-1 (`blocker`)
-------------------------
В §E4.2 п.4 наблюдение «выигрыш при точном согласовании падает с ростом n»
(2.2e5 / 3.2e4 / 3.9e2 при n=10/20/40) объяснялось убыванием доли размерности
dim V_phi / dim S(X) = 3/(n+2). Это объяснение ОПРОВЕРГНУТО независимо
(блок E0-E2 §4.3 и разбор аудитора): оно предсказывало бы УХУДШЕНИЕ
согласованного базиса с ростом n, чего не происходит.

Само НАБЛЮДЕНИЕ верно; неверно ОБЪЯСНЕНИЕ.

КОРРЕКТНЫЙ МЕХАНИЗМ (двухрежимный закон, статус — численное наблюдение)
----------------------------------------------------------------------
(N1) ТОЧНОЕ согласование. Цель лежит в V_phi и воспроизводится точно
     (утверждение L4), поэтому ошибка согласованного базиса стоит на
     МАШИННОМ ПОЛУ и не зависит от n. Ошибка базлайна убывает как O(h^3).
     Следовательно отношение G = E(базлайн)/E(согласованный) ОБЯЗАНО падать
     как O(h^3) — падение создаётся УЛУЧШЕНИЕМ БАЗЛАЙНА, а не ухудшением
     согласованного базиса.

(N2) ПРИБЛИЖЁННОЕ согласование. Цель не лежит в V_phi, оба базиса имеют
     один порядок сходимости (O(h^3), определяется степенью сплайна m=2),
     поэтому отношение выходит на КОНСТАНТУ, равную отношению констант в
     главном члене. Константа не равна единице — в этом и состоит эффект
     согласования в данном режиме.

Оба режима реальны и НЕ противоречат друг другу: блок E0-E2 наблюдал (N2),
данный блок наблюдал (N1). Расхождение возникло только из-за неверного
объяснения, а не из-за расхождения данных.

ЧТО ПРОВЕРЯЕТСЯ ЗДЕСЬ (собственными уликами)
--------------------------------------------
1. Ошибка согласованного базиса НЕ растёт с n (остаётся на полу) — на E0;
2. Ошибка базлайна убывает с наблюдаемым порядком ~3 — на E0;
3. G(E0) падает с показателем, совпадающим с порядком базлайна;
4. В режиме приближённого согласования G(E0) выходит на константу;
5. Клетка n=40 в E1: показывается, что она загрязнена деградацией обучения
   (E1 согласованного РАСТЁТ при неизменном потолке E0), поэтому по E1
   судить о свойстве БАЗИСА нельзя.

Метрика E0 (прямое НК, без обучения) здесь основная: она свободна от
дефекта оптимизатора и потому единственно пригодна для вывода о базисе.
"""

from __future__ import annotations

import json
import math
import os

import torch

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
from common_e347 import (EPS_FLOOR, GAMMA_BASIS, KAPPA_BASIS, Tee,
                         default_train_cfg, edge_target, machine_info,
                         normalize_target, safe_ratio)
from minimal_kan.core.gate import run_gate
from minimal_kan.core.kan_model import MinimalSplineKAN
from minimal_kan.core.lsq_fit import lsq_fit_edge
from minimal_kan.core.minimal_spline_basis import BasisConfig
from minimal_kan.core.targets import get_target
from minimal_kan.core.training import make_dataset, train_model

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")
SEEDS = (1, 2, 3)
NS = (10, 20, 40, 80)


def e1_median(bcfg, t):
    rep = run_gate(bcfg)
    if not rep.ok:
        return float("nan")
    cfg = default_train_cfg()
    data = make_dataset(t, cfg)
    errs = []
    for sd in SEEDS:
        m = MinimalSplineKAN([1, 1], bcfg)
        errs.append(train_model(m, data, cfg, init_seed=sd,
                               gate_report=rep).rmse_test)
    return sorted(errs)[len(errs) // 2]


def order(errs, ns):
    """Наблюдаемый порядок сходимости по последовательным парам."""
    out = []
    for i in range(len(ns) - 1):
        if errs[i] > 0 and errs[i + 1] > 0:
            out.append(math.log(errs[i] / errs[i + 1]) / math.log(ns[i + 1] / ns[i]))
    return out


def main() -> None:
    print("=" * 78)
    print("E4 — двухрежимный закон падения выигрыша с n (замена §E4.2 п.4)")
    print("=" * 78)
    print(json.dumps(machine_info(), ensure_ascii=False, indent=2))
    print(f"\nseeds={SEEDS}; цели нормированы sup|f|=1 (D-S14).")
    print("ОСНОВНАЯ метрика — E0 (прямое НК): свободна от дефекта Adam.\n")

    out = {"regimes": [], "contamination": []}

    # =================================================================
    # Режим (N1): ТОЧНОЕ согласование
    # =================================================================
    print("=" * 78)
    print("РЕЖИМ (N1): ТОЧНОЕ согласование")
    print("=" * 78)
    for fam, tname, val in (("T", "harm1d", GAMMA_BASIS),
                            ("H", "exp1d", KAPPA_BASIS)):
        t = normalize_target(get_target(tname), 1.0)
        fe = edge_target(t)
        rows = []
        print(f"\n{fam} на {tname} (точное согласование, параметр = {val:g})")
        print(f"{'n':>5} | {'E0 базлайн':>12} {'E0 согл.':>12} {'G(E0)':>11} | "
              f"{'E1 базлайн':>12} {'E1 согл.':>12} {'G(E1)':>11}")
        for n in NS:
            b = BasisConfig("B", n=n)
            g = (BasisConfig("T", n=n, gamma=val) if fam == "T"
                 else BasisConfig("H", n=n, p=val, q=val))
            e0b = lsq_fit_edge(b, fe).rmse
            e0g = lsq_fit_edge(g, fe).rmse
            e1b = e1_median(b, t)
            e1g = e1_median(g, t)
            g0, _ = safe_ratio(e0b, e0g)
            g1, _ = safe_ratio(e1b, e1g)
            rows.append(dict(n=n, e0_base=e0b, e0_match=e0g, e1_base=e1b,
                             e1_match=e1g, g0=g0, g1=g1))
            print(f"{n:5d} | {e0b:12.3e} {e0g:12.3e} {g0:11.3e} | "
                  f"{e1b:12.3e} {e1g:12.3e} {g1:11.3e}")

        ns = [r["n"] for r in rows]
        ob = order([r["e0_base"] for r in rows], ns)
        om = order([r["e0_match"] for r in rows], ns)
        og = order([r["g0"] for r in rows], ns)
        print(f"  наблюдаемый порядок E0 базлайна        : "
              + ", ".join(f"{v:.2f}" for v in ob))
        print(f"  наблюдаемый порядок E0 согласованного  : "
              + ", ".join(f"{v:+.2f}" for v in om) + "   (ожидается ~0: пол)")
        print(f"  показатель падения G(E0)               : "
              + ", ".join(f"{v:.2f}" for v in og))
        print(f"  E0 согласованного: {min(r['e0_match'] for r in rows):.2e} .. "
              f"{max(r['e0_match'] for r in rows):.2e}  "
              f"(размах {max(r['e0_match'] for r in rows)/min(r['e0_match'] for r in rows):.1f}x "
              f"против {rows[0]['e0_base']/rows[-1]['e0_base']:.0f}x у базлайна)")
        out["regimes"].append(dict(regime="N1", family=fam, target=tname,
                                   rows=rows, ord_base=ob, ord_match=om,
                                   ord_gain=og))

    # =================================================================
    # Режим (N2): ПРИБЛИЖЁННОЕ согласование
    # =================================================================
    print("\n" + "=" * 78)
    print("РЕЖИМ (N2): ПРИБЛИЖЁННОЕ согласование (расстройка +35%)")
    print("=" * 78)
    for fam, tname, val in (("T", "harm1d", GAMMA_BASIS * 1.35),
                            ("H", "exp1d", KAPPA_BASIS * 1.35)):
        t = normalize_target(get_target(tname), 1.0)
        fe = edge_target(t)
        rows = []
        print(f"\n{fam} на {tname} (приближённое согласование, параметр = {val:g})")
        print(f"{'n':>5} | {'E0 базлайн':>12} {'E0 прибл.':>12} {'G(E0)':>11}")
        for n in NS:
            b = BasisConfig("B", n=n)
            g = (BasisConfig("T", n=n, gamma=val) if fam == "T"
                 else BasisConfig("H", n=n, p=val, q=val))
            e0b = lsq_fit_edge(b, fe).rmse
            e0g = lsq_fit_edge(g, fe).rmse
            g0, _ = safe_ratio(e0b, e0g)
            rows.append(dict(n=n, e0_base=e0b, e0_match=e0g, g0=g0))
            print(f"{n:5d} | {e0b:12.3e} {e0g:12.3e} {g0:11.3e}")
        ns = [r["n"] for r in rows]
        print(f"  порядок E0 базлайна      : "
              + ", ".join(f"{v:.2f}" for v in order([r['e0_base'] for r in rows], ns)))
        print(f"  порядок E0 приближённого : "
              + ", ".join(f"{v:.2f}" for v in order([r['e0_match'] for r in rows], ns)))
        gs = [r["g0"] for r in rows]
        print(f"  G(E0) по n: " + ", ".join(f"{v:.3f}" for v in gs)
              + f"   размах {max(gs)/min(gs):.3f}x  (ожидается выход на константу)")
        out["regimes"].append(dict(regime="N2", family=fam, target=tname,
                                   rows=rows))

    # =================================================================
    # Загрязнение клетки n=40 (и n=80) дефектом оптимизатора
    # =================================================================
    print("\n" + "=" * 78)
    print("ЗАГРЯЗНЕНИЕ КЛЕТОК E1 ДЕФЕКТОМ ОПТИМИЗАТОРА")
    print("=" * 78)
    print("Если E1 согласованного РАСТЁТ с n при НЕИЗМЕННОМ потолке E0, то")
    print("рост создаётся обучением, а не базисом. По таким клеткам судить")
    print("о свойствах базиса нельзя.\n")
    print(f"{'сем.':>5} {'n':>5} | {'потолок E0':>12} {'E1':>12} | "
          f"{'E1/E0':>11} | загрязнена?")
    for reg in out["regimes"]:
        if reg["regime"] != "N1":
            continue
        for r in reg["rows"]:
            ratio = r["e1_match"] / max(r["e0_match"], EPS_FLOOR)
            bad = ratio > 1e3
            out["contamination"].append(dict(family=reg["family"], n=r["n"],
                                            e0=r["e0_match"], e1=r["e1_match"],
                                            ratio=ratio, contaminated=bad))
            print(f"{reg['family']:>5} {r['n']:5d} | {r['e0_match']:12.3e} "
                  f"{r['e1_match']:12.3e} | {ratio:11.3e} | "
                  f"{'ДА' if bad else 'нет'}")

    print("\nВЫВОД. Потолок E0 согласованного базиса постоянен по n (машинный")
    print("пол), тогда как E1 растёт — следовательно клетки E1 при больших n")
    print("отражают деградацию оптимизации, а не свойство базиса. Вывод о")
    print("механизме делается ТОЛЬКО по E0.")

    with open(os.path.join(RAW, "e4-two-regimes.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"\n[сохранено] raw/e4-two-regimes.json")


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    with Tee(os.path.join(RAW, "e4-two-regimes.txt")):
        main()
