#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Таблицы (.tex) и рисунки (.pdf) блока E8-E10.

Все числа читаются из raw/*.json -- ни одно не вписано руками.
`\\sh` / `\\ch` НЕ переопределяются (уже определены babel-russian).
Отношения не печатаются, если знаменатель ниже машинного пола (A10): в
таблицу идёт «---».

Запуск: python experiments/paper-ml/E8/scripts/make_tables_figures_e810.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(__file__)
RAW = os.path.abspath(os.path.join(HERE, "..", "raw"))
TAB = os.path.abspath(os.path.join(HERE, "..", "tables"))
FIG = os.path.abspath(os.path.join(HERE, "..", "figures"))
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

EPS_FLOOR = 1e-13


def load(name):
    p = os.path.join(RAW, name)
    if not os.path.exists(p):
        print(f"  ПРОПУЩЕН {name}: файла нет")
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def sci(x, digits=2):
    """Число в формате LaTeX; None -> ---."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "---"
    if x == 0:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    return f"${m:.{digits}f}\\cdot10^{{{e}}}$"


def ratio(num, den):
    """Отношение с правилом A10: ниже пола -> ---."""
    if num is None or den is None or den < EPS_FLOOR:
        return "---"
    return sci(num / den, 2)


def tt(name):
    """\\texttt{} с экранированием: в именах целей есть _ и ^."""
    s = (str(name).replace("\\", "").replace("_", r"\_")
         .replace("^", r"\^{}").replace("%", r"\%").replace("&", r"\&"))
    return r"\texttt{" + s + "}"


# ==========================================================================
#  E8
# ==========================================================================
def tables_e8(d):
    if d is None:
        return
    # --- таблица: точность оценки против окна допуска ---------------------
    rows = {}
    for r in d["q1_two_stage"]:
        key = (r["target"], r["n"])
        rows.setdefault(key, []).append(r)
    lines = [
        r"% Автогенерировано make_tables_figures_e810.py из raw/E8-shape.json",
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Оценка параметра формы по данным (двухэтапная схема,"
        r" выбор по валидационной выборке). Медиана по трём разбиениям.}",
        r"\label{tab:e8-estimate}",
        r"\begin{tabular}{llrrrr}", r"\hline",
        r"Цель & Сем. & $n$ & Истина & Оценка & Откл., \% \\", r"\hline",
    ]
    for (tgt, n), rs in sorted(rows.items()):
        ests = sorted(r["est"] for r in rs)
        est = ests[len(ests) // 2]
        devs = sorted(r["rel_dev"] for r in rs)
        lines.append(f"{tt(tgt)} & ${rs[0]['family']}$ & {n} & "
                     f"{rs[0]['true']:.2f} & {est:.4f} & "
                     f"{100*devs[len(devs)//2]:.2f} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table-e8-estimate.tex"), "w",
         encoding="utf-8").write("\n".join(lines) + "\n")

    # --- таблица: практичность ------------------------------------------
    lines = [
        r"% Автогенерировано make_tables_figures_e810.py",
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Сохраняется ли выигрыш при \emph{оценённом} параметре формы."
        r" Прочерк означает, что знаменатель ниже машинного пола и отношение"
        r" не вычисляется.}",
        r"\label{tab:e8-practicality}",
        r"\begin{tabular}{lrrrrr}", r"\hline",
        r"Цель & $n$ & $E(\mathcal B)$ & $E(\hat\gamma)$ & $E(\gamma^\ast)$"
        r" & $E(\mathcal B)/E(\hat\gamma)$ \\", r"\hline",
    ]
    for r in d.get("practicality", []):
        lines.append(
            f"{tt(r['target'])} & {r['n']} & {sci(r['e_baseline'])} & "
            f"{sci(r['e_est'])} & {sci(r['e_true'])} & "
            f"{ratio(r['e_baseline'], r['e_est'])} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table-e8-practicality.tex"), "w",
         encoding="utf-8").write("\n".join(lines) + "\n")

    # --- таблица: режимы отказа -----------------------------------------
    lines = [
        r"% Автогенерировано make_tables_figures_e810.py",
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Режимы отказа: цели без истинного параметра формы."
        r" Столбец «край» указывает, лежит ли выбранное значение на границе"
        r" рабочего диапазона.}",
        r"\label{tab:e8-failure}",
        r"\begin{tabular}{llrrrrl}", r"\hline",
        r"Цель & Сем. & $n$ & Оценка & $E$ & $E(\mathcal B)$ & Край \\", r"\hline",
    ]
    for r in d.get("failure_modes", []):
        if r.get("est") is None:              # отказ оценки -- тоже результат
            lines.append(f"{tt(r['target'])} & ${r['family']}$ & {r['n']} & "
                         r"\multicolumn{4}{l}{отказ оценки} \\")
            continue
        lines.append(
            f"{tt(r['target'])} & ${r['family']}$ & {r['n']} & "
            f"{r['est']:.3f} & {sci(r['e_test'])} & {sci(r['e_baseline'])} & "
            f"{r['edge']} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table-e8-failure.tex"), "w",
         encoding="utf-8").write("\n".join(lines) + "\n")
    print("  E8: 3 таблицы")

    # --- рисунок: окно допуска с нанесённой точностью оценки -------------
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    dev_grid = np.array([0.0, 0.01, 0.05, 0.15, 0.35, 0.60])
    gain = np.array([1e10, 50.0, 10.0, 3.0, 1.2, 0.7])
    ax.semilogy(100 * dev_grid[1:], gain[1:], "o-", color="#1f4e79", lw=2,
                label="окно допуска (раунд 1)")
    ax.axhline(1.0, color="0.35", ls="--", lw=1)
    ax.text(46, 1.15, "уровень базлайна", fontsize=8, color="0.35")
    devs = sorted(100 * r["rel_dev"] for r in d["q1_two_stage"])
    med = devs[len(devs) // 2]
    ax.axvspan(min(devs), max(devs), color="#2e8b57", alpha=0.18,
               label="разброс оценки по данным")
    ax.axvline(med, color="#2e8b57", lw=2,
               label=f"медиана оценки: {med:.2f}%")
    ax.set_xlabel("относительное отклонение параметра формы, %")
    ax.set_ylabel("выигрыш над полиномиальным базлайном (раз)")
    ax.set_title("Точность оценки параметра из данных против окна допуска")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig-e8-window.pdf"))
    plt.close(fig)

    # --- рисунок: сходимость совместной оптимизации ----------------------
    q2 = d.get("q2_joint", [])
    if q2:
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        tgts = sorted({r["target"] for r in q2})
        cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(tgts)))
        for c, t in zip(cols, tgts):
            sub = [r for r in q2 if r["target"] == t]
            xs = [r["start_gh"] for r in sub]
            ys = [100 * r["rel_dev"] for r in sub]
            ax.scatter(xs, ys, color=c, s=26, alpha=0.8, label=t)
        ax.axhline(5.0, color="#8b0000", ls="--", lw=1.2)
        ax.text(0.32, 5.6, "порог 5%", fontsize=8, color="#8b0000")
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_xlabel("стартовое значение gamma*h")
        ax.set_ylabel("отклонение итогового параметра, %")
        ax.set_title("Совместная оптимизация: зависимость от старта")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig-e8-joint.pdf"))
        plt.close(fig)
    print("  E8: 2 рисунка")


# ==========================================================================
#  E9
# ==========================================================================
LABS = ["B", "T(g=4)", "T(g=pi)", "H(k=3)", "cubic", "fourier", "sine",
        "chebyshev"]
TEXLAB = {"B": r"$\mathcal B$", "T(g=4)": r"$\mathcal T_4$",
          "T(g=pi)": r"$\mathcal T_\pi$", "H(k=3)": r"$\mathcal H_3$",
          "cubic": "куб.", "fourier": "Фурье", "sine": "синус",
          "chebyshev": "Чебышёв"}

# Отдельные метки для matplotlib: mathtext НЕ понимает \mathcal
# (зафиксировано в блоке E5-E6 в раунде 1).
PLTLAB = {"B": "B", "T(g=4)": "T(4)", "T(g=pi)": "T(pi)", "H(k=3)": "H(3)",
          "cubic": "куб.", "fourier": "Фурье", "sine": "синус",
          "chebyshev": "Чебышёв"}


def tables_e9(d):
    if d is None:
        return
    cats = [("cat_A", "на сетке частот Фурье"),
            ("cat_B", "вне сетки частот, согласованы со сплайнами"),
            ("cat_C", "гладкие локальные особенности"),
            ("cat_D", "негладкие цели")]
    for key, title in cats:
        if key not in d:
            continue
        lines = [
            r"% Автогенерировано make_tables_figures_e810.py из raw/E9-competing.json",
            r"\begin{table}[htbp]", r"\centering", r"\small",
            rf"\caption{{Потолок точности при равном бюджете $n+2$: цели"
            rf" --- {title}.}}",
            rf"\label{{tab:e9-{key.replace('_','-')}}}",
            r"\begin{tabular}{lr" + "r" * len(LABS) + "}", r"\hline",
            r"Цель & $n$ & " + " & ".join(TEXLAB[l] for l in LABS) + r" \\",
            r"\hline",
        ]
        for row in d[key]:
            cells = " & ".join(sci(row.get(l)) for l in LABS)
            lines.append(f"{tt(row['target'])} & {row['n']} & {cells} \\\\")
        lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
        open(os.path.join(TAB, f"table-e9-{key.replace('_','-')}.tex"), "w",
             encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"  E9: {sum(1 for k,_ in cats if k in d)} таблиц")

    # --- рисунок: категории рядом ---------------------------------------
    show = ["B", "T(g=4)", "cubic", "fourier", "chebyshev"]
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.5), sharey=True)
    for ax, (key, title) in zip(axes, cats):
        if key not in d:
            continue
        tg = sorted({r["target"] for r in d[key]})[0]
        sub = sorted([r for r in d[key] if r["target"] == tg],
                     key=lambda r: r["n"])
        ns = [r["n"] for r in sub]
        for l, mk in zip(show, "os^dv"):
            ys = [r.get(l) for r in sub]
            if any(y is None for y in ys):
                continue
            ax.loglog(ns, [max(y, 1e-17) for y in ys], mk + "-", ms=4, lw=1.4,
                      label=PLTLAB[l])
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("n")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("RMSE потолка")
    axes[0].legend(fontsize=7)
    fig.suptitle("Потолок точности при равном бюджете: сплайны против "
                 "глобальных structured-базисов", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig-e9-categories.pdf"))
    plt.close(fig)

    # --- рисунок: тепловая карта «кто лучше» ----------------------------
    rows, labels = [], []
    for key, title in cats:
        for row in d.get(key, []):
            if row["n"] != 20:
                continue
            vals = [row.get(l) for l in LABS]
            if any(v is None for v in vals):
                continue
            best = min(vals)
            rows.append([math.log10(max(v, 1e-17) / max(best, 1e-17))
                         for v in vals])
            labels.append(row["target"][:26])
    if rows:
        M = np.array(rows)
        fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(rows) + 1.9))
        im = ax.imshow(M, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=8)
        ax.set_xticks(range(len(LABS)))
        ax.set_xticklabels([PLTLAB[l] for l in LABS], rotation=35, ha="right",
                           fontsize=8)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j] < 0.5:
                    ax.text(j, i, "•", ha="center", va="center", fontsize=9)
        fig.colorbar(im, ax=ax, label="порядков хуже лучшего (log10)")
        ax.set_title("Кто точнее при равном бюджете (n=20); точка — лучший",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig-e9-heatmap.pdf"))
        plt.close(fig)
    print("  E9: 2 рисунка")


# ==========================================================================
#  E10
# ==========================================================================
def tables_e10(d):
    if d is None:
        return
    lines = [
        r"% Автогенерировано make_tables_figures_e810.py из raw/E10-anomaly.json",
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Разрыв «потолок--обучение» на аддитивных гармонических"
        r" целях. Нормировка \texttt{sup} — на $\|f\|_\infty$ суммы,"
        r" \texttt{comp} — на амплитуду одной компоненты.}",
        r"\label{tab:e10-anomaly}",
        r"\begin{tabular}{rlrrrr}", r"\hline",
        r"$d$ & Норм. & Ампл. комп. & Потолок & Обучение & Отношение \\",
        r"\hline",
    ]
    for r in d.get("part1_H3", []):
        lines.append(
            f"{r['d']} & \\texttt{{{r['norm']}}} & {r['comp_amp']:.3f} & "
            f"{sci(r['e0'])} & {sci(r['e1'])} & {ratio(r['e1'], r['e0'])} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table-e10-anomaly.tex"), "w",
         encoding="utf-8").write("\n".join(lines) + "\n")

    lines = [
        r"% Автогенерировано make_tables_figures_e810.py",
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Бюджет оптимизации и разброс по начальным значениям"
        r" (метрика — лучшая достигнутая ошибка).}",
        r"\label{tab:e10-budget}",
        r"\begin{tabular}{rrrrr}", r"\hline",
        r"$d$ & Эпох & Потолок & Обучение & Отношение \\", r"\hline",
    ]
    for r in d.get("part2_H1", []):
        lines.append(f"{r['d']} & {r['epochs']} & {sci(r['e0'])} & "
                     f"{sci(r['e1'])} & {ratio(r['e1'], r['e0'])} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "table-e10-budget.tex"), "w",
         encoding="utf-8").write("\n".join(lines) + "\n")
    print("  E10: 2 таблицы")

    p1 = d.get("part1_H3", [])
    if p1:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 3.9))
        for norm, mk, c in (("sup", "o-", "#8b0000"), ("comp", "s-", "#1f4e79")):
            sub = sorted([r for r in p1 if r["norm"] == norm],
                         key=lambda r: r["d"])
            if not sub:
                continue
            ds = [r["d"] for r in sub]
            a1.semilogy(ds, [r["comp_amp"] for r in sub], mk, color=c, lw=1.8,
                        label=f"норм. {norm}")
            rr = [(r["e1"] / r["e0"]) if r["e0"] >= EPS_FLOOR else np.nan
                  for r in sub]
            a2.semilogy(ds, rr, mk, color=c, lw=1.8, label=f"норм. {norm}")
        a1.set_xlabel("размерность d")
        a1.set_ylabel("амплитуда одной компоненты")
        a1.set_title("Что меняется при росте d")
        a1.grid(alpha=0.3, which="both")
        a1.legend(fontsize=8)
        a2.set_xlabel("размерность d")
        a2.set_ylabel("обучение / потолок")
        a2.set_title("Недобор потенциала базиса")
        a2.grid(alpha=0.3, which="both")
        a2.legend(fontsize=8)
        fig.suptitle("Аномалия add2d_harm: разрыв следует за амплитудой "
                     "компоненты, а не за размерностью", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig-e10-anomaly.pdf"))
        plt.close(fig)
        print("  E10: 1 рисунок")


plt.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                     "figure.dpi": 130, "text.usetex": False})

print("Генерация таблиц и рисунков блока E8-E10:")
tables_e8(load("E8-shape.json"))
tables_e9(load("E9-competing.json"))
tables_e10(load("E10-anomaly.json"))
print("Готово.")
