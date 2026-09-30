#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E6 -- интерпретация обученных edge-functions (RQ10).

Вопрос: отражается ли ИЗВЕСТНАЯ структура целевой функции в обученных
одномерных функциях на рёбрах KAN?

АФФИННАЯ СВОБОДА ОБЯЗАТЕЛЬНА. KAN определена с точностью до перераспределения
масштабов между слоями: умножив внутреннее ребро на alpha и разделив внешнее
на alpha, получаем ту же сеть; постоянную можно переносить между рёбрами
одного слоя. Прямое сравнение g с истинной компонентой f дало бы ЛОЖНО
ОТРИЦАТЕЛЬНЫЙ результат даже при идеально восстановленной структуре. Поэтому
согласие измеряется как min_{alpha,beta} ||g - alpha f - beta||_2.

ЧТО НЕ ПРЕДПОЛАГАЕТСЯ: единственность восстановления компонент. KAN может
найти иное внутреннее представление; отрицательный результат -- полноценный
результат, а не неудача прогона.
"""
from __future__ import annotations

import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_e56 import (DEFAULT_TRAIN, GAMMA0, KAPPA0, affine_match,
                        basis_configs_md, make_model, normalized,
                        run_training)
from targets import GAMMA_X, KAPPA_X

N = 10
SEEDS = (1, 2, 3)
LABELS = ["B", "T(g=4)*", "H(k=3)*", "cubic"]

# Истинные одномерные компоненты аддитивных целей, В ПЕРЕМЕННОЙ РЕБРА u=2x-1.
# Аддитивная цель f(x) = sum_p f_p(x_p) допускает прямое сопоставление:
# ребро p слоя [d,1] обязано воспроизводить f_p с точностью до аффинного
# преобразования (сумма констант распределяется между рёбрами свободно).
TRUE_COMPONENTS = {
    "add2d_harm": [
        ("sin(8x1)", lambda u: torch.sin(GAMMA_X * (u + 1.0) / 2.0)),
        ("cos(8x2)", lambda u: torch.cos(GAMMA_X * (u + 1.0) / 2.0)),
    ],
    "add2d_poly": [
        ("u1^2+0.4u1", lambda u: u * u + 0.4 * u),
        ("-0.7u2^2", lambda u: -0.7 * u * u),
    ],
    "add2d_mixed": [
        ("sin(8x1)", lambda u: torch.sin(GAMMA_X * (u + 1.0) / 2.0)),
        ("sh(3u2)", lambda u: torch.sinh(KAPPA_X * u)),
    ],
}


def edge_curves(model, n_pts: int = 801):
    """Значения edge-functions первого слоя: (T, n_out, n_in).

    У внешнего кубического ориентира (`BSplineKANLayer`) метода
    `edge_functions` нет, поэтому кривые собираются здесь из базиса и
    коэффициентов точно тем же выражением, что и в `kan_layer.py`
    (`src/` -- библиотечный код, поэтому править его здесь нельзя).
    """
    t = torch.linspace(-1.0, 1.0, n_pts)
    lay = list(model.layers)[0]
    with torch.no_grad():
        if hasattr(lay, "edge_functions"):
            return t, lay.edge_functions(t)
        # Внешний ориентир: B_i(t) имеет форму (T, 1, n_basis).
        W = lay.basis(t.unsqueeze(-1)).squeeze(-2)          # (T, n_basis)
        out = torch.einsum("tj,qpj->tqp", W, lay.coef)
        if getattr(lay, "use_base", False):
            tc = t.clamp(min=-1.0, max=1.0)
            out = out + torch.nn.functional.silu(tc)[:, None, None] * lay.w_base[None]
        return t, out


def main() -> None:
    print("=" * 96)
    print("E6 -- ИНТЕРПРЕТАЦИЯ ОБУЧЕННЫХ EDGE-FUNCTIONS (RQ10)")
    print("=" * 96)
    print(f"n = {N}, seeds = {SEEDS}, профиль [d,1], w^b = 0.")
    print("Согласие -- с точностью до АФФИННОГО преобразования (масштабная")
    print("свобода KAN); метрики: R^2 и относительный остаток.")
    print()

    cfgs = dict(basis_configs_md(N))
    store = {}
    curves = {}

    print("=" * 96)
    print("ЧАСТЬ 1. Аддитивные цели: сопоставление рёбер с истинными компонентами")
    print("=" * 96)
    print(f"{'цель':<14} {'базис':<10} {'компонента':<14} {'R^2':>9} "
          f"{'остаток':>10} {'alpha':>10}   вывод")
    for name, comps in TRUE_COMPONENTS.items():
        tgt = normalized(name)
        curves[name] = [{"cname": c[0], "fit": {}} for c in comps]
        for lab in LABELS:
            best = None
            for s in SEEDS:
                m = make_model(lab, cfgs.get(lab), [tgt.d, 1], False, N)
                r = run_training(m, tgt, DEFAULT_TRAIN, seed=s)
                if best is None or r["rmse"] < best[0]:
                    best = (r["rmse"], m)
            rmse, model = best
            t, G = edge_curves(model)
            for p, (cname, cfn) in enumerate(comps):
                g = G[:, 0, p]
                f = cfn(t)
                r2, res, alpha, beta = affine_match(g, f)
                verdict = ("восстановлена" if r2 > 0.95 else
                           "частично" if r2 > 0.6 else "НЕ восстановлена")
                store[f"{name}|{lab}|{p}"] = {
                    "r2": r2, "resid": res, "alpha": alpha, "beta": beta,
                    "rmse_fit": rmse, "component": cname}
                # R^2 НАСЫЩАЕТСЯ на 1.0000 и не различает базисы, тогда как
                # относительный остаток различает их на много порядков.
                # Поэтому основная метрика отчёта -- ОСТАТОК, а R^2 приводится
                # как грубый индикатор «структура восстановлена вообще».
                # Кривая приводится к истинной компоненте обратным аффинным
                # преобразованием: (g - beta)/alpha сопоставимо с f напрямую.
                if lab in ("B", "T(g=4)*", "H(k=3)*") and abs(alpha) > 1e-12:
                    curves[name][p]["t"] = t.tolist()
                    curves[name][p]["true"] = f.tolist()
                    curves[name][p]["fit"][lab] = ((g - beta) / alpha).tolist()
                print(f"{name:<14} {lab:<10} {cname:<14} {r2:9.6f} "
                      f"{res:10.3e} {alpha:10.3f}   {verdict}")
        print()

    # -------- часть 2: зависит ли интерпретируемость от базиса? ---------
    print("=" * 96)
    print("ЧАСТЬ 2. Зависит ли интерпретируемость от параметризации?")
    print("=" * 96)
    print("Метрика -- СРЕДНИЙ ОСТАТОК по рёбрам (меньше = точнее).")
    print("R^2 для этой цели насыщается на 1.0000 у всех базисов и потому")
    print("НЕ различает их; остаток различает на много порядков.")
    print()
    print(f"{'цель':<14} " + " ".join(f"{l:>12}" for l in LABELS) +
          "   лучший")
    for name in TRUE_COMPONENTS:
        row = []
        for lab in LABELS:
            rs = [store[f"{name}|{lab}|{p}"]["resid"]
                  for p in range(len(TRUE_COMPONENTS[name]))]
            row.append(sum(rs) / len(rs))
        best = LABELS[min(range(len(LABELS)), key=lambda i: row[i])]
        print(f"{name:<14} " + " ".join(f"{v:12.3e}" for v in row) +
              f"   {best}")
    print()
    print("Для справки -- тот же срез по R^2:")
    for name in TRUE_COMPONENTS:
        row = []
        for lab in LABELS:
            r2s = [store[f"{name}|{lab}|{p}"]["r2"]
                   for p in range(len(TRUE_COMPONENTS[name]))]
            row.append(sum(r2s) / len(r2s))
        print(f"{name:<14} " + " ".join(f"{v:12.6f}" for v in row))
    print()

    # -------- часть 3: композиционная цель, внутренние рёбра ------------
    print("=" * 96)
    print("ЧАСТЬ 3. Композиционная цель: близки ли ВНУТРЕННИЕ рёбра к тождеству?")
    print("=" * 96)
    print("comp2d_harm = sin(8(x1+x2)/2): внутренний слой обязан реализовать")
    print("СУММУ, т.е. рёбра, аффинные по аргументу. Проверяем R^2 с g(u)=u.")
    print()
    print(f"{'базис':<10} {'ребро':<12} {'R^2 с тождеством':>18} "
          f"{'остаток':>10}")
    tgt = normalized("comp2d_harm")
    for lab in LABELS:
        m = make_model(lab, cfgs.get(lab), [2, 2, 1], False, N)
        run_training(m, tgt, DEFAULT_TRAIN, seed=1)
        t, G = edge_curves(m)
        for q in range(G.shape[1]):
            for p in range(G.shape[2]):
                r2, res, a, b = affine_match(G[:, q, p], t)
                store[f"comp2d_harm|{lab}|inner{q}{p}"] = {"r2": r2, "resid": res}
                print(f"{lab:<10} {'g_' + str(q) + str(p):<12} "
                      f"{r2:18.4f} {res:10.3e}")
    print()

    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "raw")
    out = os.path.join(base, "E6-interpret.json")
    with open(out, "w") as fh:
        json.dump(store, fh, indent=1, default=float)
    print(f"[сохранено] {os.path.relpath(out)}")
    outc = os.path.join(base, "E6-curves.json")
    with open(outc, "w") as fh:
        json.dump(curves, fh, default=float)
    print(f"[сохранено] {os.path.relpath(outc)}")
    print("Статус -- численные наблюдения. Валидация за агентом 12.")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    main()
