#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Генерация таблиц блока E16.

Источники:
  raw/E16-structure.json  -- потолки и обучение при L = 1 (3 seeds, медиана);
  raw/E16-l2-seeds.json   -- обучение при L = 2 на 10 seeds (медиана и разброс).

Строки при L = 2 приводятся медианой ВМЕСТЕ с интервалом мин--макс: разброс по
seed при двух слоях сопоставим с различием между вариантами базиса, поэтому
одиночное значение воспроизводило бы выбор seeds, а не свойство базиса
(дефект D-16-1).

Формирует:
  tables/table-e16-structure.tex  (tab:e16-structure);
  tables/table-e16-mixed.tex      (tab:e16-mixed);
  tables/table-e16-l2.tex         (tab:e16-l2).

Стиль повторяет принятый в рукописи (\\hline, см. table-E0-diagonal.tex).
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw", "E16-structure.json")
RAW_L2 = os.path.join(HERE, "..", "raw", "E16-l2-seeds.json")
TABDIR = os.path.join(HERE, "..", "tables")

COLS = [("B", r"$\mathcal{B}$"),
        ("T(g=4)*", r"$\mathcal{T}_{4}^{\ast}$"),
        ("H(k=3)*", r"$\mathcal{H}_{3}^{\ast}$"),
        ("cubic", r"куб.")]

FORMULA = {
    "add2d_poly":  r"$u_1^2-\tfrac{7}{10}u_2^2+\tfrac25 u_1$",
    "mixed1d":     r"$\tfrac25 u^2+\sin 8x+\tfrac{3}{10}\sh 3u$",
    "mix2d_three": r"$\tfrac25 u_1^2+\sin 8x_1+\tfrac{3}{10}\sh 3u_2$",
    "sep2d_harm":  r"$\sin 8x_1\cdot\cos 8x_2$",
    "sep2d_exp":   r"$\sh 3u_1\cdot\ch 3u_2$",
    "comp2d_harm": r"$\sin\!\big(4(x_1+x_2)\big)$",
    "comp2d_exp":  r"$\sh\!\big(\tfrac32(u_1+u_2)\big)$",
    "comp2d_poly": r"$\big(\tfrac12(u_1+u_2)\big)^2$",
}

STRUCT_RU = {"additive": "аддитивная", "mixed": "смешанная",
             "separable": "сепарабельная", "compositional": "композиционная"}

ROWS_STRUCTURE = ["add2d_poly", "sep2d_harm", "sep2d_exp",
                  "comp2d_harm", "comp2d_exp", "comp2d_poly"]
ROWS_MIXED = ["mixed1d", "mix2d_three"]
ROWS_L2 = ["sep2d_harm", "sep2d_exp", "comp2d_harm", "comp2d_exp",
           "comp2d_poly"]


def tex_num(x) -> str:
    if x is None:
        return "---"
    mant, exp = f"{x:.2e}".split("e")
    return rf"${mant}\cdot 10^{{{int(exp)}}}$"


def tex_range(lo, hi) -> str:
    """Интервал мин--макс в компактной записи."""
    if lo is None or hi is None:
        return "---"
    ml, el = f"{lo:.1e}".split("e")
    mh, eh = f"{hi:.1e}".split("e")
    return (rf"${ml}\cdot 10^{{{int(el)}}}$--"
            rf"${mh}\cdot 10^{{{int(eh)}}}$")


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def cells(src: dict) -> list:
    return [tex_num(src.get(lab)) if src else "---" for lab, _ in COLS]


def table_structure(data, l2) -> str:
    d, d2 = data["data"], (l2 or {}).get("data", {})
    o = ["% Структурные классы целей (E16).",
         "% Источник: experiments/raw/E16-structure.json, E16-l2-seeds.json.",
         r"\begin{table}[htbp]", r"\centering",
         r"\caption{Ошибка при $n=10$ на целях с известной структурой. "
         r"Однослойная сеть не представляет ни произведение, ни суперпозицию, "
         r"поэтому приводимая для неё величина есть характеристика "
         r"архитектуры: она совпадает у всех вариантов. Строки для $L=2$ "
         r"даны медианой по десяти запускам, интервал мин--макс приведён в "
         r"таблице~\ref{tab:e16-l2}.}",
         r"\label{tab:e16-structure}", r"\small",
         r"\begin{tabular}{llcccc}", r"\hline",
         r"Целевая функция & Режим & $\mathcal{B}$ & "
         r"$\mathcal{T}_{4}^{\ast}$ & $\mathcal{H}_{3}^{\ast}$ & "
         r"куб.\ ориентир \\", r"\hline"]
    for i, name in enumerate(ROWS_STRUCTURE):
        rec = d[name]
        st = STRUCT_RU.get(rec["structure"], rec["structure"])
        o.append(rf"{FORMULA[name]} & {st}, $L=1$ & "
                 + " & ".join(cells(rec["ceiling"])) + r" \\")
        if name in d2:
            med = {l: d2[name][l]["median"] for l, _ in COLS}
            o.append(r" & обучение, $L=2$ & " + " & ".join(cells(med))
                     + r" \\")
        else:
            o.append(r" & обучение, $L=1$ & "
                     + " & ".join(cells(rec.get("train_L=1_median")))
                     + r" \\")
        if i != len(ROWS_STRUCTURE) - 1:
            o.append(r"\addlinespace")
    o += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(o) + "\n"


def table_mixed(data) -> str:
    d = data["data"]
    o = ["% Смешанные компоненты в одной цели (E16).",
         "% Источник: experiments/raw/E16-structure.json.",
         r"\begin{table}[htbp]", r"\centering",
         r"\caption{Цели, содержащие полиномиальную, гармоническую и "
         r"гиперболическую компоненты одновременно: ни одно из трёх "
         r"порождающих пространств не содержит такую цель, и различие между "
         r"вариантами не превосходит полутора порядков. Потолок однослойной "
         r"сети при $n=10$, обучение~--- медиана по трём запускам.}",
         r"\label{tab:e16-mixed}", r"\small",
         r"\begin{tabular}{llcccc}", r"\hline",
         r"Целевая функция & Режим & $\mathcal{B}$ & "
         r"$\mathcal{T}_{4}^{\ast}$ & $\mathcal{H}_{3}^{\ast}$ & "
         r"куб.\ ориентир \\", r"\hline"]
    for i, name in enumerate(ROWS_MIXED):
        rec = d[name]
        o.append(rf"{FORMULA[name]} & потолок & "
                 + " & ".join(cells(rec["ceiling"])) + r" \\")
        o.append(r" & обучение & "
                 + " & ".join(cells(rec["train_L=1_median"])) + r" \\")
        if i != len(ROWS_MIXED) - 1:
            o.append(r"\addlinespace")
    o += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(o) + "\n"


def table_l2(l2) -> str:
    d = l2["data"]
    o = ["% Разброс по seed при L = 2 (E16, 10 seeds).",
         "% Источник: experiments/raw/E16-l2-seeds.json.",
         r"\begin{table}[htbp]", r"\centering",
         r"\caption{Двухслойная сеть, $n=10$: медиана по десяти запускам и "
         r"интервал мин--макс. Разброс по начальному приближению внутри "
         r"одного варианта перекрывает различие между вариантами, поэтому "
         r"выбор порождающего пространства при двух слоях неразличим на фоне "
         r"разброса процедуры оптимизации.}",
         r"\label{tab:e16-l2}", r"\small",
         r"\begin{tabular}{llcc}", r"\hline",
         r"Целевая функция & Базис & Медиана & Мин--макс \\", r"\hline"]
    for i, name in enumerate(ROWS_L2):
        for k, (lab, tex) in enumerate(COLS):
            s = d[name][lab]
            first = FORMULA[name] if k == 0 else ""
            o.append(rf"{first} & {tex} & {tex_num(s['median'])} & "
                     rf"{tex_range(s['min'], s['max'])} \\")
        if i != len(ROWS_L2) - 1:
            o.append(r"\addlinespace")
    o += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(o) + "\n"


def main() -> None:
    data = load(RAW)
    l2 = load(RAW_L2) if os.path.exists(RAW_L2) else None
    out = [("table-e16-structure.tex", table_structure(data, l2)),
           ("table-e16-mixed.tex", table_mixed(data))]
    if l2:
        out.append(("table-e16-l2.tex", table_l2(l2)))
    for fname, body in out:
        with open(os.path.join(TABDIR, fname), "w", encoding="utf-8") as fh:
            fh.write(body)
        print(f"записано: tables/{fname} ({len(body)} байт)")

    if l2:
        print("\nРазличимость вариантов при L=2 (по 10 seeds):")
        for name in ROWS_L2:
            s = l2["data"][name]["_summary"]
            print(f"  {name:<14} между={s['spread_between_medians']:8.2f} "
                  f"внутри={s['max_spread_within']:8.2f}  "
                  f"{'различимы' if s['distinguishable'] else 'НЕРАЗЛИЧИМЫ'}")


if __name__ == "__main__":
    main()
