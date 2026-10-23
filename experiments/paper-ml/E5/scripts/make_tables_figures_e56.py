#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Таблицы (.tex) и рисунки (.pdf) блока E5/E5b/E6.

ВАЖНО о LaTeX (предупреждение коллег): \\sh и \\ch УЖЕ определены пакетом
babel-russian, переопределять их в преамбуле нельзя.

ВАЖНО о matplotlib: mathtext НЕ понимает \\mathcal{...} в подписях (коллеги
получили ParseFatalException). В подписях рисунков используются обычные
текстовые метки, без mathtext.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")
TAB = os.path.join(HERE, "..", "tables")
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# Метки для LaTeX (в статье) и для matplotlib (без mathtext).
TEX = {"B": r"$\mathcal B$", "T(g=4)*": r"$\mathcal T_4^\ast$",
       "T(g=8)": r"$\mathcal T_8$", "H(k=3)*": r"$\mathcal H_3^\ast$",
       "H(k=1.5)": r"$\mathcal H_{1.5}$", "cubic": "куб."}
PLAIN = {"B": "B", "T(g=4)*": "T(g=4)*", "T(g=8)": "T(g=8)",
         "H(k=3)*": "H(k=3)*", "H(k=1.5)": "H(k=1.5)", "cubic": "cubic"}
STRUCT_RU = {"additive": "аддитивная", "separable": "сепарабельная",
             "compositional": "композиционная"}


def sci(x, digits=2):
    """Число в формате LaTeX: 1.23\\cdot10^{-4}."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "---"
    if x == 0:
        return "0"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    return f"${m:.{digits}f}\\cdot10^{{{e}}}$"


def write(path, body):
    with open(path, "w") as fh:
        fh.write(body)
    print(f"  [записано] {os.path.relpath(path)}")


# ==========================================================================
#  Таблица 1: потолок многомерных задач (E5, без обучения)
# ==========================================================================
def table_e5_ceiling(d):
    labs = ["B", "T(g=4)*", "H(k=3)*", "cubic"]
    rows = []
    for name, s in d.items():
        cells = " & ".join(sci(s["ceiling"][l]) for l in labs)
        kind = "точный" if s["kind"] == "exact-L1" else "арх."
        rows.append(f"\\texttt{{{name.replace('_','\\_')}}} & "
                    f"{STRUCT_RU.get(s['structure'], s['structure'])} & "
                    f"{kind} & {cells} \\\\")
    body = (
        "% Таблица E5-1: потолок при L=1 без обучения.\n"
        "\\begin{table}[htbp]\n\\centering\n"
        "\\caption{Потолок аппроксимации многомерных задач при $L=1$, "
        "полученный прямым решением линейной задачи наименьших квадратов "
        "(без обучения), $n=10$. Столбец <<тип>>: <<точный>> "
        "--- однослойная сеть представляет структуру цели точно, поэтому "
        "величина есть потолок задачи; <<арх.>> --- потолок однослойной "
        "архитектуры, но не задачи. Все цели нормированы на "
        "$\\|f\\|_\\infty=1$.}\n"
        "\\label{tab:e5-ceiling}\n"
        "\\begin{tabular}{llcrrrr}\n\\hline\n"
        "Задача & Структура & Тип & " +
        " & ".join(TEX[l] for l in labs) + " \\\\\n\\hline\n" +
        "\n".join(rows) + "\n\\hline\n\\end{tabular}\n\\end{table}\n")
    write(os.path.join(TAB, "table-E5-ceiling.tex"), body)


# ==========================================================================
#  Таблица 2: перенос выигрыша 1D -> многомерный случай
# ==========================================================================
def table_e5_gain(d):
    rows = []
    for name, s in d.items():
        if "matched_label" not in s:
            rows.append(f"\\texttt{{{name.replace('_','\\_')}}} & "
                        f"{STRUCT_RU.get(s['structure'],s['structure'])} & "
                        "--- & --- & --- & --- \\\\")
            continue
        lab = s["matched_label"]
        tr = s.get("train_L=1", {})
        g_tr = (statistics.median(tr["B"]) / max(statistics.median(tr[lab]), 1e-13)
                if tr else float("nan"))
        rows.append(
            f"\\texttt{{{name.replace('_','\\_')}}} & "
            f"{STRUCT_RU.get(s['structure'],s['structure'])} & {TEX[lab]} & "
            f"{sci(s['gain_ceiling'])} & {sci(g_tr)} & "
            f"{sci(s['ceiling'][lab])} \\\\")
    body = (
        "% Таблица E5-2: выигрыш согласованного базиса.\n"
        "\\begin{table}[htbp]\n\\centering\n"
        "\\caption{Выигрыш согласованного порождающего пространства на "
        "многомерных задачах, $G=E(\\mathcal B)/E(\\text{согл.})$, $n=10$. "
        "Столбец $G$ (потолок) вычислен без обучения, $G$ (обучение) --- "
        "медиана по трём запускам. Совпадение двух столбцов означает, что "
        "эффект есть свойство базиса, а не процедуры оптимизации.}\n"
        "\\label{tab:e5-gain}\n"
        "\\begin{tabular}{llcrrr}\n\\hline\n"
        "Задача & Структура & Базис & $G$ (потолок) & $G$ (обучение) & "
        "$E$(согл.) \\\\\n\\hline\n" +
        "\n".join(rows) + "\n\\hline\n\\end{tabular}\n\\end{table}\n")
    write(os.path.join(TAB, "table-E5-gain.tex"), body)


# ==========================================================================
#  Таблица 3: цена непредставимости тождества
# ==========================================================================
def table_e5b_identity(tab_T, tab_H, ns, gammas, kappas):
    rows = []
    for n in ns:
        cells = [sci(tab_T[(n, g)]) for g in gammas]
        cells += [sci(tab_H[(n, k)]) for k in kappas]
        rows.append(f"{n} & " + " & ".join(cells) + " \\\\")
    body = (
        "% Таблица E5b: цена непредставимости тождества.\n"
        "\\begin{table}[htbp]\n\\centering\n"
        "\\caption{Относительная ошибка наилучшего приближения тождественной "
        "функции $g(t)=t$ в пространстве $\\mathbb S(X)$, полученная прямым "
        "решением линейной задачи наименьших квадратов. Для полиномиального "
        "пространства величина равна машинному нулю при всех $n$. "
        "Наблюдаемый порядок убывания по $h$ равен $3{,}0$, показатель роста "
        "по параметру формы равен $2{,}0$.}\n"
        "\\label{tab:e5b-identity}\n"
        "\\begin{tabular}{r" + "r" * (len(gammas) + len(kappas)) + "}\n\\hline\n"
        "$n$ & " +
        " & ".join([f"$\\mathcal T_{{{g:g}}}$" for g in gammas] +
                   [f"$\\mathcal H_{{{k:g}}}$" for k in kappas]) +
        " \\\\\n\\hline\n" + "\n".join(rows) + "\n\\hline\n\\end{tabular}\n\\end{table}\n")
    write(os.path.join(TAB, "table-E5b-identity.tex"), body)


# ==========================================================================
#  Таблица 4: интерпретация edge-functions
# ==========================================================================
def table_e6(d, targets, labs):
    """Основная метрика -- ОСТАТОК, а не R^2.

    R^2 насыщается на 1.0000 у всех базисов и потому не различает их,
    тогда как относительный остаток различает на много порядков
    (для add2d_harm: 4.2e-16 у согласованного против 3.3e-3 у базлайна).
    """
    rows = []
    for name in targets:
        cells = []
        for lab in labs:
            rs = [v["resid"] for k, v in d.items()
                  if k.startswith(f"{name}|{lab}|") and "inner" not in k]
            cells.append(sci(sum(rs) / len(rs)) if rs else "---")
        rows.append(f"\\texttt{{{name.replace('_','\\_')}}} & " +
                    " & ".join(cells) + " \\\\")
    body = (
        "% Таблица E6: восстановление структуры в edge-functions.\n"
        "\\begin{table}[htbp]\n\\centering\n"
        "\\caption{Согласие обученных функций на рёбрах первого слоя с "
        "известными одномерными компонентами аддитивных целей. Приведён "
        "относительный остаток при сопоставлении с точностью до аффинного "
        "преобразования (масштабная свобода сети Колмогорова--Арнольда "
        "делает прямое сравнение некорректным), усреднённый по рёбрам. "
        "Меньшее значение отвечает более точному восстановлению компоненты. "
        "Коэффициент детерминации здесь непригоден: он равен $1{,}0000$ "
        "для всех вариантов и их не различает.}\n"
        "\\label{tab:e6-interpret}\n"
        "\\begin{tabular}{l" + "r" * len(labs) + "}\n\\hline\n"
        "Задача & " + " & ".join(TEX[l] for l in labs) + " \\\\\n\\hline\n" +
        "\n".join(rows) + "\n\\hline\n\\end{tabular}\n\\end{table}\n")
    write(os.path.join(TAB, "table-E6-interpret.tex"), body)


# ==========================================================================
#  Рисунки
# ==========================================================================
def fig_identity(tab_T, tab_H, ns, gammas, kappas):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    hs = [2.0 / n for n in ns]
    for g in gammas:
        ax[0].loglog(hs, [tab_T[(n, g)] for n in ns], "o-",
                     label=f"T, gamma={g:g}")
    ref = [1e-2 * (h ** 3) * 16 for h in hs]
    ax[0].loglog(hs, ref, "k--", lw=1, label="наклон 3")
    ax[0].set_xlabel("шаг сетки h")
    ax[0].set_ylabel("отн. ошибка приближения тождества")
    ax[0].set_title("Затухание штрафа по n (предсказание 1)")
    ax[0].legend(fontsize=7)
    ax[0].grid(True, which="both", alpha=0.3)

    n0 = ns[len(ns) // 2]
    ax[1].loglog(gammas, [tab_T[(n0, g)] for g in gammas], "s-", label="T")
    ax[1].loglog(kappas, [tab_H[(n0, k)] for k in kappas], "^-", label="H")
    ref2 = [tab_T[(n0, gammas[0])] * (g / gammas[0]) ** 2 for g in gammas]
    ax[1].loglog(gammas, ref2, "k--", lw=1, label="наклон 2")
    ax[1].set_xlabel("параметр формы")
    ax[1].set_ylabel("отн. ошибка")
    ax[1].set_title(f"Рост штрафа по параметру формы (n={n0})")
    ax[1].legend(fontsize=8)
    ax[1].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    p = os.path.join(FIG, "fig-E5b-identity-cost.pdf")
    fig.savefig(p)
    plt.close(fig)
    print(f"  [записано] {os.path.relpath(p)}")


def fig_depth(depth):
    if not depth:
        return
    tgts = sorted({k.split("|")[0] for k in depth if k.endswith("|nobase")})
    fig, axes = plt.subplots(1, len(tgts), figsize=(4 * len(tgts), 3.6),
                             squeeze=False)
    Ls = [1, 2, 3, 4]
    for i, name in enumerate(tgts):
        per = depth[f"{name}|nobase"]
        ax = axes[0][i]
        for lab, style in (("B", "o-"), ("T(g=4)*", "s-"), ("H(k=3)*", "^-")):
            if lab in per:
                ax.semilogy(Ls, per[lab], style, label=PLAIN[lab])
        ax.set_xlabel("глубина L")
        ax.set_ylabel("RMSE" if i == 0 else "")
        ax.set_title(name)
        ax.set_xticks(Ls)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("E5b: ошибка против глубины (без остаточного члена)",
                 fontsize=10)
    fig.tight_layout()
    p = os.path.join(FIG, "fig-E5b-depth.pdf")
    fig.savefig(p)
    plt.close(fig)
    print(f"  [записано] {os.path.relpath(p)}")


def fig_edges(curves):
    """Обученные edge-functions против истинных компонент."""
    if not curves:
        return
    import numpy as np
    names = list(curves.keys())
    fig, axes = plt.subplots(len(names), 2, figsize=(9, 3.2 * len(names)),
                             squeeze=False)
    for i, name in enumerate(names):
        for p in (0, 1):
            ax = axes[i][p]
            d = curves[name][p]
            t = np.array(d["t"])
            ax.plot(t, d["true"], "k-", lw=2, label="истинная компонента")
            for lab in ("B", "T(g=4)*", "H(k=3)*"):
                if lab in d["fit"]:
                    ax.plot(t, d["fit"][lab], "--", lw=1.2, label=PLAIN[lab])
            ax.set_title(f"{name}, ребро {p+1}: {d['cname']}", fontsize=9)
            ax.set_xlabel("u")
            ax.grid(True, alpha=0.3)
            if i == 0 and p == 0:
                ax.legend(fontsize=7)
    fig.suptitle("E6: обученные функции на рёбрах (аффинно приведённые) "
                 "против известных компонент", fontsize=10)
    fig.tight_layout()
    p = os.path.join(FIG, "fig-E6-edges.pdf")
    fig.savefig(p)
    plt.close(fig)
    print(f"  [записано] {os.path.relpath(p)}")


def main() -> None:
    print("Таблицы и рисунки блока E5/E5b/E6")

    # --- E5 ---
    p5 = os.path.join(RAW, "E5-multidim.json")
    if os.path.exists(p5):
        with open(p5) as fh:
            d5 = json.load(fh)
        table_e5_ceiling(d5)
        table_e5_gain(d5)

    # --- E5b: пересчёт таблицы тождества из общего кода ---
    sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))  # paper-ml/common
    from common_e56 import MinimalSplineBasis, identity_cost
    from minimal_kan.core.minimal_spline_basis import BasisConfig
    ns = [5, 10, 20, 40, 80, 160]
    gammas = [2.0, 4.0, 8.0]
    kappas = [1.5, 3.0]
    tab_T = {(n, g): identity_cost(
        lambda t, c=BasisConfig("T", n, gamma=g): MinimalSplineBasis(c).basis(t))
        for n in ns for g in gammas}
    tab_H = {(n, k): identity_cost(
        lambda t, c=BasisConfig("H", n, p=k, q=k): MinimalSplineBasis(c).basis(t))
        for n in ns for k in kappas}
    table_e5b_identity(tab_T, tab_H, ns, gammas, kappas)
    fig_identity(tab_T, tab_H, ns, gammas, kappas)

    # --- E5b depth ---
    pd_ = os.path.join(HERE, "..", "..", "E5b", "raw", "E5b-depth.json")
    if os.path.exists(pd_):
        with open(pd_) as fh:
            fig_depth(json.load(fh))

    # --- E6 ---
    p6 = os.path.join(RAW, "E6-interpret.json")
    if os.path.exists(p6):
        with open(p6) as fh:
            d6 = json.load(fh)
        table_e6(d6, ["add2d_harm", "add2d_poly", "add2d_mixed"],
                 ["B", "T(g=4)*", "H(k=3)*", "cubic"])
    pc = os.path.join(RAW, "E6-curves.json")
    if os.path.exists(pc):
        with open(pc) as fh:
            fig_edges(json.load(fh))


if __name__ == "__main__":
    main()
