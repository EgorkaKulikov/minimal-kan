#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E4b — абляция схемы инициализации и класса начальной функции g_0.

Два вопроса:

1. Расходятся ли ВЫВОДЫ (а не числа) между схемами инициализации
   'coef' (единый sigma_c в пространстве коэффициентов) и
   'function' (общая начальная функция g_0, коэффициенты проекцией, проектное решение)?
   Расхождение — самостоятельный результат о хрупкости сравнений в
   литературе KAN, где схема инициализации обычно не контролируется.

2. Замечание L-15: нейтральность класса g_0 НЕ доказана. Реализованный
   g_0 — тригонометрический ряд, что априори может благоприятствовать
   семейству T. Здесь добавляется АЛЬТЕРНАТИВНЫЙ класс g_0 (полиномиальный
   и кусочно-гладкий), и проверяется, не смещает ли выбор g_0 результат.

Альтернативные g_0 реализованы ЗДЕСЬ, а не в `src/`, чтобы не менять
валидированный валидационные тесты (tests/) код. Проекция выполняется тем же
`project_to_basis`, что и в основной схеме.
"""

from __future__ import annotations

import json
import math
import os

import torch
from torch import Tensor

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
from common_e347 import (EPS_FLOOR, Tee, default_train_cfg, e0_ceiling,
                         machine_info, normalize_target, safe_ratio)
from minimal_kan.core.gate import run_gate
from minimal_kan.core.init_schemes import InitConfig, project_to_basis
from minimal_kan.core.kan_model import MinimalSplineKAN
from minimal_kan.core.minimal_spline_basis import BasisConfig
from minimal_kan.core.targets import get_target
from minimal_kan.core.training import make_dataset, train_model

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")

SEEDS = (1, 2, 3)

# Матрица «цель x базис»: диагональ (согласовано) + недиагональ (рассогласовано).
TARGETS_E4B = ["poly1d", "harm1d", "exp1d", "mixed1d"]
BASES = {
    "B": BasisConfig("B", n=10),
    "T": BasisConfig("T", n=10, gamma=4.0),
    "H": BasisConfig("H", n=10, p=3.0, q=3.0),
}


# ===========================================================================
#  Альтернативные классы начальной функции g_0 (проверка L-15)
# ===========================================================================

def g0_poly(t: Tensor, n_out: int, n_in: int, a: float, b: float,
            sigma: float, gen: torch.Generator, degree: int = 5) -> Tensor:
    """Полиномиальный g_0: сумма мономов со случайными коэффициентами.

    Априори благоприятен семейству B (полиномы лежат в его порождающем
    пространстве при degree <= 2), поэтому служит ЗЕРКАЛЬНОЙ проверкой к
    тригонометрическому g_0, который априори благоприятен T.
    """
    s = (t - a) / (b - a) * 2.0 - 1.0                     # -> [-1,1]
    powers = torch.stack([s ** k for k in range(1, degree + 1)])   # (D,T)
    c = torch.empty(degree, n_out, n_in, dtype=t.dtype).normal_(0., 1., generator=gen)
    g = torch.einsum("kt,kqp->tqp", powers, c)
    return g * (sigma / g.std(dim=0, keepdim=True).clamp_min(1e-300))


def g0_piecewise(t: Tensor, n_out: int, n_in: int, a: float, b: float,
                 sigma: float, gen: torch.Generator, n_knots: int = 7) -> Tensor:
    """Кусочно-линейный g_0 со случайными узловыми значениями.

    Не принадлежит ни одному из трёх порождающих пространств, поэтому
    нейтрален по построению — самый честный контроль.
    """
    knots = torch.linspace(a, b, n_knots, dtype=t.dtype)
    vals = torch.empty(n_knots, n_out, n_in, dtype=t.dtype).normal_(0., 1., generator=gen)
    idx = torch.clamp(torch.searchsorted(knots.contiguous(), t.contiguous()) - 1,
                      0, n_knots - 2)
    t0, t1 = knots[idx], knots[idx + 1]
    w = ((t - t0) / (t1 - t0)).unsqueeze(-1).unsqueeze(-1)
    g = vals[idx] * (1 - w) + vals[idx + 1] * w
    return g * (sigma / g.std(dim=0, keepdim=True).clamp_min(1e-300))


G0_CLASSES = {"trig": None, "poly": g0_poly, "piecewise": g0_piecewise}


def build_model(bcfg: BasisConfig, scheme: str, g0_class: str, seed: int
                ) -> MinimalSplineKAN:
    """Собрать модель с заданной схемой инициализации и классом g_0.

    Для 'trig' используется штатная реализация `src/init_schemes.py`.
    Для альтернативных классов g_0 строится тот же самый пайплайн:
    сэмпл g_0 -> проекция на базис -> запись коэффициентов; отличается
    ТОЛЬКО порождающий класс g_0. Это сохраняет однофакторность абляции.
    """
    ic = InitConfig(scheme=scheme, sigma=0.1)
    m = MinimalSplineKAN([1, 1], bcfg, init=ic)
    gen = torch.Generator().manual_seed(seed)
    m.reset_parameters(gen)

    if scheme == "function" and g0_class != "trig":
        fn = G0_CLASSES[g0_class]
        gen2 = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for lay in m.layers:
                t_fit = torch.linspace(bcfg.a, bcfg.b, ic.n_fit, dtype=bcfg.dtype)
                g0 = fn(t_fit, lay.n_out, lay.n_in, bcfg.a, bcfg.b, ic.sigma, gen2)
                coef, resid = project_to_basis(lay.basis, g0, t_fit)
                lay.coef.copy_(coef)
                lay.init_projection_resid = resid
    return m


def run_cell(bcfg: BasisConfig, t, scheme: str, g0_class: str) -> dict:
    """Обучение одной клетки матрицы при заданной инициализации."""
    rep = run_gate(bcfg)
    if not rep.ok:
        return dict(err=float("nan"), gate_ok=False, resid=float("nan"))
    cfg = default_train_cfg()
    data = make_dataset(t, cfg)
    errs, resids = [], []
    for sd in SEEDS:
        m = build_model(bcfg, scheme, g0_class, sd)
        # train_model переинициализирует своим генератором -> для
        # альтернативных g_0 инициализация задаётся ПОСЛЕ, поэтому здесь
        # используется прямой прогон обучения без повторной инициализации.
        r = _train_no_reinit(m, data, cfg, sd, rep)
        errs.append(r)
        resids.append(m.layers[0].init_projection_resid
                      if m.layers[0].init_projection_resid is not None else float("nan"))
    return dict(err=sorted(errs)[len(errs) // 2], gate_ok=True,
                resid=sorted(resids)[len(resids) // 2],
                spread=max(errs) / max(min(errs), EPS_FLOOR))


def _train_no_reinit(model, data, cfg, seed, rep) -> float:
    """Обучение БЕЗ повторной инициализации (веса уже выставлены).

    Копия цикла из `training.train_model`, за исключением вызова
    `reset_parameters`: для альтернативных классов g_0 инициализация
    выполнена вызывающим кодом и не должна затираться. Все прочие элементы
    протокола (оптимизатор, lr, число эпох, данные) — те же (A7).
    """
    x_tr, y_tr, x_te, y_te = data
    model.reset_clip_stats()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    model.train()
    for _ in range(cfg.epochs):
        opt.zero_grad(set_to_none=True)
        loss = ((model(x_tr).squeeze(-1) - y_tr) ** 2).mean()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return float(torch.sqrt(((model(x_te).squeeze(-1) - y_te) ** 2).mean()))


def main() -> None:
    print("=" * 78)
    print("E4b — абляция схемы инициализации и класса g_0")
    print("=" * 78)
    print(json.dumps(machine_info(), ensure_ascii=False, indent=2))
    print(f"\nseeds={SEEDS}; цели нормированы sup|f|=1 (D-S14); n=10; 2000 эпох.\n")

    rows = []

    # ---- часть 1: 'coef' против 'function' на полной матрице -------------
    for scheme in ("coef", "function"):
        print("-" * 78)
        print(f"СХЕМА '{scheme}'   (матрица «цель x базис», RMSE)")
        print("-" * 78)
        print(f"{'цель':>10} | " + " | ".join(f"{f:>11}" for f in BASES)
              + " |  лучший")
        for tname in TARGETS_E4B:
            t = normalize_target(get_target(tname), 1.0)
            cells, errs = [], {}
            for fam, bcfg in BASES.items():
                r = run_cell(bcfg, t, scheme, "trig")
                rows.append(dict(scheme=scheme, g0="trig", target=tname,
                                 family=fam, **r))
                errs[fam] = r["err"]
                cells.append(f"{r['err']:11.3e}" if math.isfinite(r["err"])
                             else f"{'-':>11}")
            best = min((v, k) for k, v in errs.items() if math.isfinite(v))[1]
            print(f"{tname:>10} | " + " | ".join(cells) + f" |  {best}")
        print()

    # ---- часть 2: расходятся ли ВЫВОДЫ -----------------------------------
    print("=" * 78)
    print("Совпадают ли ВЫВОДЫ (какое семейство лучшее) между схемами?")
    print("=" * 78)
    print(f"{'цель':>10} | {'coef':>10} | {'function':>10} | совпадает")
    agree = 0
    for tname in TARGETS_E4B:
        b = {}
        for scheme in ("coef", "function"):
            e = {r["family"]: r["err"] for r in rows
                 if r["scheme"] == scheme and r["g0"] == "trig"
                 and r["target"] == tname and math.isfinite(r["err"])}
            b[scheme] = min((v, k) for k, v in e.items())[1] if e else "-"
        same = b["coef"] == b["function"]
        agree += int(same)
        print(f"{tname:>10} | {b['coef']:>10} | {b['function']:>10} | "
              f"{'ДА' if same else 'НЕТ'}")
    print(f"\nСовпадение выводов: {agree}/{len(TARGETS_E4B)}")

    # ---- часть 3: нейтральность класса g_0 (L-15) ------------------------
    print("\n" + "=" * 78)
    print("Нейтральность класса g_0 (замечание L-15), схема 'function'")
    print("=" * 78)
    print("trig априори благоприятен T, poly — B; piecewise нейтрален.\n")
    print(f"{'цель':>10} {'g_0':>11} | " + " | ".join(f"{f:>11}" for f in BASES)
          + " |  лучший")
    for tname in TARGETS_E4B:
        t = normalize_target(get_target(tname), 1.0)
        for g0c in G0_CLASSES:
            cells, errs = [], {}
            for fam, bcfg in BASES.items():
                r = run_cell(bcfg, t, "function", g0c)
                rows.append(dict(scheme="function", g0=g0c, target=tname,
                                 family=fam, **r))
                errs[fam] = r["err"]
                cells.append(f"{r['err']:11.3e}" if math.isfinite(r["err"])
                             else f"{'-':>11}")
            best = min((v, k) for k, v in errs.items() if math.isfinite(v))[1]
            print(f"{tname:>10} {g0c:>11} | " + " | ".join(cells) + f" |  {best}")

    print("\n" + "-" * 78)
    print("Смещает ли выбор g_0 вывод о лучшем семействе?")
    print("-" * 78)
    for tname in TARGETS_E4B:
        bests = []
        for g0c in G0_CLASSES:
            e = {r["family"]: r["err"] for r in rows
                 if r["scheme"] == "function" and r["g0"] == g0c
                 and r["target"] == tname and math.isfinite(r["err"])}
            bests.append(min((v, k) for k, v in e.items())[1] if e else "-")
        print(f"  {tname:>10}: " + " / ".join(f"{c}={b}" for c, b in
                                              zip(G0_CLASSES, bests))
              + ("   [устойчиво]" if len(set(bests)) == 1 else "   [СМЕЩЕНИЕ]"))

    with open(os.path.join(RAW, "e4b-init.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=1)
    print(f"\n[сохранено] raw/e4b-init.json ({len(rows)} строк)")


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    with Tee(os.path.join(RAW, "e4b-init.txt")):
        main()
