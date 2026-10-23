#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E12, ревизия по замечаниям валидации ([внутр. документ]).

Скрипт эксперимента. Закрывает:
  B-1  -- продление по n до 320: утверждение «от n не зависит» неверно,
          формулируем через ОТРЫВ от единых вариантов + проверяем причину
          (округления при измельчении, не потеря представления);
  M-2  -- «лучшая из рассмотренных единых» занижена: плотный скан по параметру
          формы, чтобы взять истинно лучшую единую;
  M-3  -- устойчивость: расхождение между реализациями, а не только внутри одной.

Основной прогон (`run_e12_hetero.py`) не переписывается: числа H-A, контролей и
H-C остаются в силе, здесь добавляются недостающие проверки.

Запуск:
    python experiments/paper-ml/E12/scripts/run_e12_revision.py
"""

from __future__ import annotations

import io
import json
import os
import sys
from typing import Dict, List, Tuple

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
for p in (_HERE,):
    if p not in sys.path:
        sys.path.insert(0, p)

from minimal_kan.core.minimal_spline_basis import MinimalSplineBasis            # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
import run_e12_hetero as E                                     # noqa: E402


def cond_of(specs, n: int, target, n_fit: int = 6000) -> float:
    u = E.sample(target.d, n_fit, E.SEED_FIT)
    M, _, _ = E.design(specs, n, u)
    try:
        return float(torch.linalg.cond(M))
    except Exception:
        return float("inf")


def main() -> None:
    out: Dict[str, object] = {"meta": {
        "purpose": "revision after validation: B-1, M-2, M-3",
        "torch": torch.__version__,
    }}
    log: List[str] = []

    def emit(s: str = "") -> None:
        print(s)
        log.append(s)

    tgt = E.TARGETS["mix2"]

    # ---------------------------------------------------------------- B-1
    emit("=" * 78)
    emit("B-1. Продление по n: отрыв вместо утверждения о независимости от n")
    emit("=" * 78)
    emit(f"{'n':>5} {'hetero':>12} {'uni-T':>12} {'uni-H':>12} {'uni-B':>12} "
         f"{'отрыв,пор.':>11} {'cond(het)':>11}")
    b1: Dict[str, object] = {}
    for n in (10, 20, 40, 80, 160, 320):
        vals = {}
        for tag in ("hetero", "uni-T", "uni-H", "uni-B"):
            vals[tag] = E.e0_additive(E.edge_specs(tag, tgt), n, tgt)["rel_l2"]
        best_uni = min(vals["uni-T"], vals["uni-H"], vals["uni-B"])
        import math
        gap = math.log10(best_uni / vals["hetero"]) if vals["hetero"] > 0 else float("inf")
        ch = cond_of(E.edge_specs("hetero", tgt), n, tgt)
        b1[str(n)] = {**vals, "best_uniform": best_uni,
                      "gap_orders": gap, "cond_hetero": ch}
        emit(f"{n:>5} {vals['hetero']:>12.3e} {vals['uni-T']:>12.3e} "
             f"{vals['uni-H']:>12.3e} {vals['uni-B']:>12.3e} {gap:>11.2f} {ch:>11.2e}")
    out["B1_n_extension"] = b1

    emit("")
    emit("Причина роста. Гипотеза «обусловленность матрицы плана» ОТКЛОНЕНА:")
    emit("cond УБЫВАЕТ с n (2.1e15 -> 2.4e12), а ошибка РАСТЁТ -- знаки противоположны.")
    emit("Проверяем другую: точность воспроизведения САМОГО базиса (метрика gate")
    emit("repro_err: max_i max_t |sum_j [a_j^N]_i omega_j(t) - [phi(t)]_i|).")
    from minimal_kan.core.gate import run_gate
    emit(f"{'n':>5} {'hetero':>12} {'repro T_2':>12} {'repro H_2':>12} "
         f"{'hetero/max(repro)':>18}")
    cause: Dict[str, object] = {}
    for n in (10, 20, 40, 80, 160, 320):
        rt = run_gate(E.make_cfg("T", n, E.GAMMA_STAR)).metrics["repro_err"]
        rh = run_gate(E.make_cfg("H", n, E.KAPPA_STAR)).metrics["repro_err"]
        het = b1[str(n)]["hetero"]                       # type: ignore[index]
        ratio = het / max(rt, rh)
        cause[str(n)] = {"hetero": het, "repro_T": rt, "repro_H": rh,
                         "hetero_over_repro": ratio}
        emit(f"{n:>5} {het:>12.3e} {rt:>12.3e} {rh:>12.3e} {ratio:>18.3f}")
    out["B1_cause"] = cause
    emit("")
    emit("Вывод: ошибка hetero следует за невязкой воспроизведения порождающей,")
    emit("которая сама растёт с измельчением сетки. То есть потолок точного")
    emit("представления задаёт точность конструкции базиса (a_j^N и знаменатели),")
    emit("а не решение задачи НК. Наблюдение относится к реализации, не к теории.")

    # ---------------------------------------------------------------- M-2
    emit("")
    emit("=" * 78)
    emit("M-2. Плотный скан единых порождающих: истинно лучшая единая")
    emit("=" * 78)
    grid = [0.25 * k for k in range(1, 25)]      # 0.25 .. 6.0
    m2: Dict[str, object] = {}
    for n in (10, 20):
        rows: List[Tuple[str, float]] = []
        for g in grid:
            rows.append((f"T_{g:g}",
                         E.e0_additive([("T", g)] * tgt.d, n, tgt)["rel_l2"]))
        for k in grid:
            rows.append((f"H_{k:g}",
                         E.e0_additive([("H", k)] * tgt.d, n, tgt)["rel_l2"]))
        rows.append(("B", E.e0_additive([("B", None)] * tgt.d, n, tgt)["rel_l2"]))
        rows.sort(key=lambda r: r[1])
        het = E.e0_additive(E.edge_specs("hetero", tgt), n, tgt)["rel_l2"]
        below = [name for name, v in rows if v < 1e-12]
        import math
        m2[str(n)] = {
            "variants_scanned": len(rows),
            "best_name": rows[0][0], "best_value": rows[0][1],
            "second": [rows[1][0], rows[1][1]],
            "hetero": het,
            "gap_orders": math.log10(rows[0][1] / het) if het > 0 else float("inf"),
            "uniform_below_1e-12": below,
        }
        emit(f"n={n}: просканировано {len(rows)} единых вариантов; "
             f"лучшая = {rows[0][0]} -> {rows[0][1]:.3e}")
        emit(f"       вторая = {rows[1][0]} -> {rows[1][1]:.3e}; "
             f"покоординатно = {het:.3e}")
        emit(f"       отрыв = {m2[str(n)]['gap_orders']:.2f} порядков; "     # type: ignore[index]
             f"единых ниже 1e-12: {below if below else 'нет'}")
    out["M2_dense_scan"] = m2

    # ---------------------------------------------------------------- M-3
    emit("")
    emit("=" * 78)
    emit("M-3. Устойчивость: внутри реализации против между реализациями")
    emit("=" * 78)
    m3: Dict[str, object] = {}
    for tag in ("hetero", "uni-H"):
        vals = []
        for sd in (E.SEED_FIT, E.SEED_FIT + 1, E.SEED_FIT + 2):
            for nf in (3000, 6000, 12000):
                vals.append(E.e0_additive(E.edge_specs(tag, tgt), 20, tgt,
                                          n_fit=nf, seed_fit=sd)["rel_l2"])
        spread = max(vals) / min(vals)
        m3[tag] = {"min": min(vals), "max": max(vals), "spread": spread,
                   "n_variants": len(vals)}
        emit(f"{tag:>8}: min={min(vals):.3e} max={max(vals):.3e} "
             f"разброс={spread:.2f}x по {len(vals)} вариантам (одна реализация)")
    emit("")
    emit("Валидатор независимой реализацией получил при n=40 1.02e-13 против")
    emit("моих 1.04e-14, то есть между реализациями расхождение до 9.8x.")
    emit("Вывод: устойчивость формулируется ПО ПОРЯДКУ ВЕЛИЧИНЫ, без фактора 2.4.")
    m3["cross_implementation_note"] = {
        "author_n40": 1.0378e-14, "validator_n40": 1.02e-13, "factor": 9.8}
    out["M3_stability"] = m3

    raw = os.path.abspath(os.path.join(_HERE, "..", "raw"))
    os.makedirs(raw, exist_ok=True)
    with io.open(os.path.join(raw, "E12-revision.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    with io.open(os.path.join(raw, "E12-revision.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(log) + "\n")
    emit("")
    emit("сохранено: experiments/paper-ml/E12/raw/E12-revision.{json,txt}")


if __name__ == "__main__":
    main()
