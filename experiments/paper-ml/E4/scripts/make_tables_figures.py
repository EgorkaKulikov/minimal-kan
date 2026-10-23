#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Генерация таблиц (LaTeX) и рисунков (PDF) по сырым результатам E3/E4/E4b/E7.

Читает ТОЛЬКО файлы `../raw/*.json` (experiments/paper-ml/E4/raw), ничего не пересчитывая.
Это обеспечивает прослеживаемость: каждое число в таблице и на рисунке
восходит к конкретному сырому прогону.
"""

from __future__ import annotations

import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "raw")
TAB = os.path.join(HERE, "..", "tables")
FIG = os.path.join(HERE, "..", "figures")

FAM_LABEL = {"B": r"$\mathcal{B}$", "T": r"$\mathcal{T}$", "H": r"$\mathcal{H}$"}


def load(name):
    p = os.path.join(RAW, name)
    if not os.path.exists(p):
        print(f"  [пропуск] нет файла {name}")
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def fmt(x, prec=2):
    """Число в LaTeX-виде; nan -> прочерк."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "---"
    if x == 0:
        return "0"
    if abs(x) < 1e-2 or abs(x) >= 1e4:
        m, e = f"{x:.{prec}e}".split("e")
        return rf"${m}\cdot10^{{{int(e)}}}$"
    return f"${x:.{prec}f}$"


# ===========================================================================
#  E3 — таблицы стоимости
# ===========================================================================

def table_e3(d):
    if not d:
        return
    # --- overhead базиса с шумовым полом ---
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Относительный overhead вычисления базиса $\eta=(t_{\mathcal{G}}-t_{\mathcal{B}})/t_{\mathcal{B}}$"
        r" (прямой проход, минимум из 15 чередующихся повторов, float64, CPU Apple Silicon)."
        r" Столбец <<шум>> --- контрольное измерение двух независимых копий $\mathcal{B}$,"
        r" истинное значение которого равно нулю; значения $|\eta|$ ниже утроенного шума"
        r" не интерпретируются.}",
        r"\label{tab:e3-basis-overhead}",
        r"\begin{tabular}{rr rrr rr r}", r"\hline",
        r"батч & $n$ & $t_{\mathcal{B}}$, мс & $t_{\mathcal{T}}$, мс & $t_{\mathcal{H}}$, мс"
        r" & $\eta_{\mathcal{T}}$ & $\eta_{\mathcal{H}}$ & шум \\", r"\hline",
    ]
    for r in d["basis"]:
        lines.append(
            f"{r['batch']} & {r['n']} & {r['t_B']*1e3:.3f} & {r['t_T']*1e3:.3f} & "
            f"{r['t_H']*1e3:.3f} & {r['eta_T']:+.3f} & {r['eta_H']:+.3f} & "
            f"{r['noise']:.3f} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    write(os.path.join(TAB, "table-e3-basis-overhead.tex"), lines)

    # --- overhead слоя vs ширина ---
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Overhead полного слоя в зависимости от ширины $N_{\rm out}$"
        r" ($n=16$, батч $16384$). Модель~L7 предсказывает убывание $\eta=O(1/N_{\rm out})$.}",
        r"\label{tab:e3-width}",
        r"\begin{tabular}{r rrr rr r}", r"\hline",
        r"$N_{\rm out}$ & $t_{\mathcal{B}}$, мс & $t_{\mathcal{T}}$, мс & $t_{\mathcal{H}}$, мс"
        r" & $\eta_{\mathcal{T}}$ & $\eta_{\mathcal{H}}$ & шум \\", r"\hline",
    ]
    for r in d["layer"]:
        lines.append(
            f"{r['n_out']} & {r['t_B']*1e3:.3f} & {r['t_T']*1e3:.3f} & "
            f"{r['t_H']*1e3:.3f} & {r['eta_T']:+.3f} & {r['eta_H']:+.3f} & "
            f"{r['noise']:.3f} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    write(os.path.join(TAB, "table-e3-width.tex"), lines)

    # --- внешний ориентир ---
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Внешний кубический ориентир при равном бюджете параметров"
        r" ($G+k=n+2$): стоимость прямого прохода (батч $16384$, $N_{\rm out}=16$).}",
        r"\label{tab:e3-external}",
        r"\begin{tabular}{r rr r r}", r"\hline",
        r"$n$ & квадратичный $\mathcal{B}$, мс & кубический, мс & $\eta$ & параметров \\",
        r"\hline",
    ]
    for r in d["external"]:
        lines.append(f"{r['n']} & {r['quad']*1e3:.3f} & {r['cubic']*1e3:.3f} & "
                     f"{r['eta']:+.3f} & {r['p_quad']} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    write(os.path.join(TAB, "table-e3-external.tex"), lines)


def figure_e3(d):
    if not d:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))

    w = d["layer"]
    xs = [r["n_out"] for r in w]
    ax[0].errorbar(xs, [r["eta_T"] for r in w], yerr=[r["noise"] for r in w],
                   marker="o", label=r"$\mathcal{T}$", capsize=3)
    ax[0].errorbar(xs, [r["eta_H"] for r in w], yerr=[r["noise"] for r in w],
                   marker="s", label=r"$\mathcal{H}$", capsize=3)
    ax[0].axhline(0, color="k", lw=0.8, ls=":")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel(r"ширина слоя $N_{\rm out}$")
    ax[0].set_ylabel(r"overhead $\eta$")
    ax[0].set_title(r"(L7a): предсказано $\eta=O(1/N_{\rm out})$")
    ax[0].legend(); ax[0].grid(alpha=.3)

    b = [r for r in d["basis"] if r["batch"] == 16384]
    xs = [r["n"] for r in b]
    ax[1].errorbar(xs, [r["eta_T"] for r in b], yerr=[r["noise"] for r in b],
                   marker="o", label=r"$\mathcal{T}$", capsize=3)
    ax[1].errorbar(xs, [r["eta_H"] for r in b], yerr=[r["noise"] for r in b],
                   marker="s", label=r"$\mathcal{H}$", capsize=3)
    ax[1].axhline(0, color="k", lw=0.8, ls=":")
    ax[1].set_xscale("log", base=2)
    ax[1].set_xlabel(r"число узлов $n$")
    ax[1].set_ylabel(r"overhead $\eta$")
    ax[1].set_title(r"(L7b): предсказано отсутствие зависимости от $n$")
    ax[1].legend(); ax[1].grid(alpha=.3)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig-e3-overhead.pdf"))
    plt.close(fig)
    print("  [ok] fig-e3-overhead.pdf")


# ===========================================================================
#  E4 — параметры формы
# ===========================================================================

def table_e4(d):
    if not d:
        return
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Чувствительность к параметру формы: ошибка при расстройке"
        r" параметра относительно согласованного значения. $E_0$ --- прямое"
        r" решение задачи наименьших квадратов (без обучения), $E_1$ --- обучение"
        r" (2000 эпох, медиана по трём запускам). Цели нормированы: $\|f\|_\infty=1$.}",
        r"\label{tab:e4-detune}",
        r"\begin{tabular}{l r rr rr}", r"\hline",
        r"семейство & множитель & $\gamma h$ (или $\varkappa h$) & gate & $E_0$ & $E_1$ \\",
        r"\hline",
    ]
    for r in d["scan"]:
        if r["n"] != 20:
            continue
        lines.append(
            f"{FAM_LABEL[r['family']]} & {r['mult']:.2f} & {r['shape_scale']:.3f} & "
            f"{'да' if r['gate_ok'] else 'нет'} & {fmt(r['e0'])} & {fmt(r['e1'])} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    write(os.path.join(TAB, "table-e4-detune.tex"), lines)

    # ширина минимума
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Ширина минимума по параметру формы: диапазон множителя"
        r" расстройки, в котором ошибка не превышает десятикратного минимума.}",
        r"\label{tab:e4-width}",
        r"\begin{tabular}{l l r cc}", r"\hline",
        r"семейство & цель & $n$ & диапазон ($E_0$) & диапазон ($E_1$) \\", r"\hline",
    ]
    for r in d["widths"]:
        lines.append(
            f"{FAM_LABEL[r['family']]} & \\texttt{{{r['target']}}} & {r['n']} & "
            f"$[{r['e0_lo']:.2f},\\,{r['e0_hi']:.2f}]$ & "
            f"$[{r['e1_lo']:.2f},\\,{r['e1_hi']:.2f}]$ \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    write(os.path.join(TAB, "table-e4-width.tex"), lines)


def figure_e4(d):
    if not d:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, fam, lbl in ((axes[0], "T", r"$\mathcal{T}$ на harm1d"),
                         (axes[1], "H", r"$\mathcal{H}$ на exp1d")):
        for n, mk in ((10, "o"), (20, "s"), (40, "v")):
            rows = [r for r in d["scan"] if r["family"] == fam and r["n"] == n]
            rows.sort(key=lambda r: r["mult"])
            xs = [r["mult"] for r in rows]
            ax.semilogy(xs, [max(r["e0"], 1e-17) if math.isfinite(r["e0"]) else float("nan")
                             for r in rows], marker=mk, ls="-", label=f"$E_0$, n={n}")
            ax.semilogy(xs, [max(r["e1"], 1e-17) if math.isfinite(r["e1"]) else float("nan")
                             for r in rows], marker=mk, ls="--", alpha=.6,
                        label=f"$E_1$, n={n}")
        ax.axvline(1.0, color="k", lw=0.8, ls=":")
        ax.set_xlabel("множитель расстройки параметра формы")
        ax.set_ylabel("RMSE")
        ax.set_title(lbl)
        ax.grid(alpha=.3); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig-e4-detune.pdf"))
    plt.close(fig)
    print("  [ok] fig-e4-detune.pdf")


# ===========================================================================
#  E7 — амплитуда
# ===========================================================================

def table_e7(diag):
    if not diag:
        return
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Влияние амплитуды цели на достижимую точность при фиксированном"
        r" бюджете оптимизации. Недобор --- отношение лучшей достигнутой ошибки"
        r" обучения к аппроксимационному потолку $E_0$ того же базиса на той же цели."
        r" Каждая пара <<цель--базис>> согласована.}",
        r"\label{tab:e7-amplitude}",
        r"\begin{tabular}{l l rrr}", r"\hline",
        r"цель & базис & $\|f\|_\infty$ & потолок $E_0$ & недобор \\", r"\hline",
    ]
    for r in diag["summary"]:
        fam = {"poly1d": "B", "harm1d": "T", "exp1d": "H"}[r["target"]]
        lines.append(
            f"\\texttt{{{r['target']}}} & {FAM_LABEL[fam]} & {r['amp']:g} & "
            f"{fmt(r['e0'])} & {fmt(r['shortfall'])} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    write(os.path.join(TAB, "table-e7-amplitude.tex"), lines)


def figure_e7(diag):
    if not diag:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    fams = {"poly1d": ("B", "o"), "harm1d": ("T", "s"), "exp1d": ("H", "^")}
    for tname, (fam, mk) in fams.items():
        rows = [r for r in diag["summary"] if r["target"] == tname]
        rows.sort(key=lambda r: r["amp"])
        amps = [r["amp"] for r in rows]
        ax[0].loglog(amps, [r["shortfall"] for r in rows], marker=mk,
                     label=f"{tname} × {fam}")
        ax[1].loglog(amps, [r["best"] for r in rows], marker=mk,
                     label=f"{tname} × {fam}")
    ax[0].set_xlabel(r"амплитуда цели $\|f\|_\infty$")
    ax[0].set_ylabel(r"недобор $E_1^{\rm best}/E_0$")
    ax[0].set_title("Недобор оптимизации растёт с амплитудой")
    ax[0].grid(alpha=.3, which="both"); ax[0].legend(fontsize=8)
    ax[1].set_xlabel(r"амплитуда цели $\|f\|_\infty$")
    ax[1].set_ylabel("достигнутая RMSE")
    ax[1].set_title("Абсолютная ошибка при согласованном базисе")
    ax[1].grid(alpha=.3, which="both"); ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig-e7-amplitude.pdf"))
    plt.close(fig)
    print("  [ok] fig-e7-amplitude.pdf")


# ===========================================================================
#  E4b — инициализация
# ===========================================================================

def table_e4b(rows):
    if not rows:
        return
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Абляция схемы инициализации и класса начальной функции $g_0$:"
        r" RMSE после обучения ($n=10$, 2000 эпох, медиана по трём запускам,"
        r" цели нормированы $\|f\|_\infty=1$). Схема <<coef>> инициализирует"
        r" коэффициенты, схема <<function>> --- общую начальную функцию.}",
        r"\label{tab:e4b-init}",
        r"\begin{tabular}{l l l rrr}", r"\hline",
        r"цель & схема & $g_0$ & $\mathcal{B}$ & $\mathcal{T}$ & $\mathcal{H}$ \\",
        r"\hline",
    ]
    seen = []
    for r in rows:
        key = (r["target"], r["scheme"], r["g0"])
        if key in seen:
            continue
        seen.append(key)
        vals = {}
        for fam in ("B", "T", "H"):
            m = [q for q in rows if (q["target"], q["scheme"], q["g0"]) == key
                 and q["family"] == fam]
            vals[fam] = m[0]["err"] if m else float("nan")
        lines.append(
            f"\\texttt{{{r['target']}}} & {r['scheme']} & {r['g0']} & "
            + " & ".join(fmt(vals[f]) for f in ("B", "T", "H")) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    write(os.path.join(TAB, "table-e4b-init.tex"), lines)


def write(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"  [ok] {os.path.basename(path)}")


def table_tolerance(d):
    """Допуск на параметр формы по УРОВНЯМ ВЫИГРЫША.

    Метрика «ширина минимума по уровню 10x» вырождена (минимум — особая
    точка, см. `run_e4_tolerance.py`), поэтому допуск задаётся уровнями
    выигрыша над базлайном.
    """
    if not d:
        return
    levels = [10.0, 3.0, 2.0, 1.5]
    lines = [
        r"\begin{table}[htbp]", r"\centering",
        r"\caption{Допуск на параметр формы: диапазон множителя расстройки"
        r" $\gamma/\gamma_0$ (соответственно $\varkappa/\varkappa_0$), в котором"
        r" выигрыш над полиномиальным базлайном при равном бюджете параметров"
        r" не ниже указанного уровня $G$. Обучение, 2000 эпох, медиана по трём"
        r" запускам, цели нормированы $\|f\|_\infty=1$.}",
        r"\label{tab:e4-tolerance}",
        r"\begin{tabular}{l r " + "c" * len(levels) + "}", r"\hline",
        r"семейство & $n$ & " + " & ".join(rf"$G\geq{int(l)}$" if l == int(l)
                                           else rf"$G\geq{l}$" for l in levels)
        + r" \\", r"\hline",
    ]
    for fam in ("T", "H"):
        for n in (10, 20, 40):
            sub = [r for r in d["rows"] if r["family"] == fam and r["n"] == n]
            cells = []
            for lv in levels:
                good = [r["mult"] for r in sub
                        if math.isfinite(r["gain_e1"]) and r["gain_e1"] >= lv]
                cells.append(rf"$[{min(good):.2f},\,{max(good):.2f}]$" if good else "---")
            lines.append(f"{FAM_LABEL[fam]} & {n} & " + " & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    write(os.path.join(TAB, "table-e4-tolerance.tex"), lines)


def figure_tolerance(d):
    if not d:
        return
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    for fam, tname, mk in (("T", "harm1d", "o"), ("H", "exp1d", "s")):
        rows = [r for r in d["rows"] if r["family"] == fam and r["n"] == 20]
        rows.sort(key=lambda r: r["mult"])
        ax.semilogy([r["mult"] for r in rows], [r["gain_e1"] for r in rows],
                    marker=mk, label=f"{FAM_LABEL[fam]} на {tname}")
    ax.axhline(1.0, color="r", lw=1.0, ls="--", label="уровень базлайна")
    ax.axvline(1.0, color="k", lw=0.8, ls=":")
    ax.set_xlabel("множитель расстройки параметра формы")
    ax.set_ylabel(r"выигрыш $G$ над базлайном")
    ax.set_title(r"Выигрыш как функция точности угадывания параметра ($n=20$)")
    ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig-e4-tolerance.pdf"))
    plt.close(fig)
    print("  [ok] fig-e4-tolerance.pdf")


def main():
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    print("Генерация таблиц и рисунков из raw/*.json")

    e3 = load("e3-cost-v2.json")
    table_e3(e3); figure_e3(e3)

    e4 = load("e4-shape.json")
    table_e4(e4); figure_e4(e4)

    tol = load("e4-tolerance.json")
    table_tolerance(tol); figure_tolerance(tol)

    diag = load("e7-diag.json")
    table_e7(diag); figure_e7(diag)

    e4b = load("e4b-init.json")
    table_e4b(e4b)
    print("Готово.")


if __name__ == "__main__":
    main()
