#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Таблицы LaTeX для блока E0-E2.

Читает JSON из `../raw/`, пишет .tex в `../tables/`.
Никаких вычислений: только форматирование зафиксированных чисел, чтобы
каждая клетка таблицы статьи прослеживалась до сырого файла.

Запуск: python make_tables.py
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.abspath(os.path.join(HERE, "..", "raw"))
TAB = os.path.abspath(os.path.join(HERE, "..", "tables"))
os.makedirs(TAB, exist_ok=True)

E0 = json.load(open(os.path.join(RAW, "E0-matrix.json")))
E2 = json.load(open(os.path.join(RAW, "E2-curves.json")))
try:
    E1 = json.load(open(os.path.join(RAW, "E1-matrix.json")))
except FileNotFoundError:
    E1 = None

FLOOR = 1e-13


def sci(x, digits=2):
    """Число в формате LaTeX: 1.23\\cdot10^{-4}."""
    import math
    if x is None:
        return "---"
    if isinstance(x, float) and math.isnan(x):
        return "---"
    if x == 0:
        return "0"
    e = math.floor(math.log10(abs(x)))
    m = x / 10 ** e
    return f"${m:.{digits}f}\\cdot 10^{{{e}}}$"


def write(name, body):
    p = os.path.join(TAB, name)
    with open(p, "w") as fh:
        fh.write(body)
    print(name)


LAB_TEX = {
    "B": r"$\mathcal{B}$",
    "T(g=2)": r"$\mathcal{T}_{2}$", "T(g=4)*": r"$\mathcal{T}_{4}^{\ast}$",
    "T(g=6)": r"$\mathcal{T}_{6}$", "T(g=8)": r"$\mathcal{T}_{8}$",
    "H(k=1.5)": r"$\mathcal{H}_{1.5}$", "H(k=3)*": r"$\mathcal{H}_{3}^{\ast}$",
    "H(k=4.5)": r"$\mathcal{H}_{4.5}$", "cubic": r"куб.\ ориентир",
}
TGT_TEX = {
    "poly1d": r"$1+\tfrac12 u-\tfrac45 u^2$",
    "harm1d": r"$\sin 8x$",
    "harm1d_full": r"$0.7\sin 8x+0.4\cos 8x+0.2$",
    "exp1d": r"$\sh 3u$",
    "exp1d_full": r"$0.6\sh 3u+0.5\ch 3u-0.3$",
    "harm1d_detuned": r"$\sin 10.8x$",
    "harm1d_two_freq": r"$\sin 8x+0.6\sin 21.6x$",
    "mixed1d": r"$0.4u^2+\sin 8x+0.3\sh 3u$",
    "runge1d": r"$1/(1+25u^2)$",
}
ORDER = ["poly1d", "harm1d", "harm1d_full", "exp1d", "exp1d_full",
         "harm1d_detuned", "harm1d_two_freq", "mixed1d", "runge1d"]
LABS = ["B", "T(g=2)", "T(g=4)*", "T(g=6)", "T(g=8)",
        "H(k=1.5)", "H(k=3)*", "H(k=4.5)", "cubic"]


# ====================================================================== T1
n0 = 10
rows = []
for nm in ORDER:
    cells = []
    for lab in LABS:
        d = E0["matrix"].get(f"{nm}|{lab}|{n0}")
        cells.append("---" if d is None or not d.get("gate") else sci(d["rmse"]))
    rows.append(f"{TGT_TEX[nm]} & " + " & ".join(cells) + r" \\")

write("table-E0-matrix.tex", r"""% Таблица E0: матрица «цель x порождающее пространство», n = 10.
% Источник: experiments/raw/E0-run.txt, E0-matrix.json. Численное наблюдение.
% Звёздочка -- согласованный параметр формы. Все цели нормированы: ||f||_inf = 1.
\begin{table}[htbp]
\centering
\caption{Ошибка наилучшего приближения $E_0$ (RMSE) на одном ребре при $n=10$
без градиентного обучения. Звёздочкой отмечены согласованные параметры формы.}
\label{tab:e0-matrix}
\small
\begin{tabular}{l""" + "c" * len(LABS) + r"""}
\hline
Целевая функция & """ + " & ".join(LAB_TEX[l] for l in LABS) + r""" \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
""")


# ====================================================================== T2
rows = []
for nm, lab in [("poly1d", "B"), ("harm1d", "T(g=4)*"), ("harm1d_full", "T(g=4)*"),
                ("exp1d", "H(k=3)*"), ("exp1d_full", "H(k=3)*")]:
    cells = [sci(E0["matrix"][f"{nm}|{lab}|{n}"]["rmse"]) for n in E0["ns"]]
    rows.append(f"{TGT_TEX[nm]} & {LAB_TEX[lab]} & " + " & ".join(cells) + r" \\")

write("table-E0-diagonal.tex", r"""% Диагональ матрицы E0: согласованные пары.
% Источник: experiments/raw/E0-run.txt. Проверка следствия утверждения L4.
\begin{table}[htbp]
\centering
\caption{Согласованные пары «цель--порождающее пространство»: ошибка остаётся
на уровне машинной точности при всех разрешениях сетки.}
\label{tab:e0-diagonal}
\small
\begin{tabular}{ll""" + "c" * len(E0["ns"]) + r"""}
\hline
Целевая функция & Базис & """ + " & ".join(f"$n={n}$" for n in E0["ns"]) + r""" \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
""")


# ====================================================================== T3
scan = E0["gamma_scan"]
ratios = sorted({float(k.split("|")[1]) for k in scan})
rows = []
for r in ratios:
    cells = []
    for n in (10, 20, 40):
        v = scan.get(f"{n}|{r}")
        cells.append("---" if v is None else (sci(v["rmse"]) + " & " + f"{v['gain']:.1f}"))
    mark = r"$\ast$" if abs(r - 1.0) < 1e-12 else ""
    rows.append(f"{r:.2f}{mark} & " + " & ".join(cells) + r" \\")

write("table-E0-gamma-window.tex", r"""% Окно согласования по параметру формы.
% Источник: experiments/raw/E0-run.txt, блок «E0-gamma». Численное наблюдение.
\begin{table}[htbp]
\centering
\caption{Рассогласование по параметру формы: цель $\sin 8x$ (согласованная
частота $\gamma_0=4$), базис $\mathcal{T}_\gamma$. Приведены $E_0$ и выигрыш
$G=E_0(\mathcal{B})/E_0(\mathcal{T}_\gamma)$.}
\label{tab:e0-gamma-window}
\small
\begin{tabular}{c cc cc cc}
\hline
& \multicolumn{2}{c}{$n=10$} & \multicolumn{2}{c}{$n=20$} & \multicolumn{2}{c}{$n=40$} \\
$\gamma/\gamma_0$ & $E_0$ & $G$ & $E_0$ & $G$ & $E_0$ & $G$ \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
""")


# ====================================================================== T4
eps_keys = ["1e-03", "1e-05", "1e-07"]
rows = []
for nm in ORDER:
    for lab in ["B", "T(g=4)*", "H(k=3)*", "cubic"]:
        cells = []
        for ek in eps_keys:
            v = E2["rq5"].get(f"{nm}|{lab}|{ek}")
            cells.append("---" if v is None else f"{v:.0f}")
        rows.append(f"{TGT_TEX[nm] if lab == 'B' else ''} & {LAB_TEX[lab]} & "
                    + " & ".join(cells) + r" \\")
    rows.append(r"\addlinespace")

write("table-E2-nodes.tex", r"""% RQ5: число узлов до заданной точности.
% Источник: experiments/raw/E2-run.txt, E2-curves.json. Интерполяция по кривой E0.
% «---» = точность не достигнута при n <= 160.
\begin{table}[htbp]
\centering
\caption{Число сеточных интервалов $n$, необходимое для достижения заданной
точности $\varepsilon$ (интерполяция по кривой $E_0$; прочерк~--- не достигнуто
при $n\le 160$).}
\label{tab:e2-nodes}
\small
\begin{tabular}{llccc}
\hline
Целевая функция & Базис & $\varepsilon=10^{-3}$ & $10^{-5}$ & $10^{-7}$ \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
""")


# ====================================================================== T5
if E1 is not None:
    rows = []
    for nm in ORDER:
        for lab in ["B", "T(g=4)*", "H(k=3)*", "cubic"]:
            a = E1["res"].get(f"coef|{nm}|{lab}")
            b = E1["res"].get(f"function|{nm}|{lab}")
            if not a or not b or not a.get("gate") or not b.get("gate"):
                continue
            e0 = E1["ceil"].get(f"{nm}|{lab}")
            rows.append(
                f"{TGT_TEX[nm] if lab == 'B' else ''} & {LAB_TEX[lab]} & "
                f"{sci(e0)} & {sci(a['median'])} & {sci(b['median'])} \\\\")
        rows.append(r"\addlinespace")

    write("table-E1-matrix.tex", r"""% E1: обучение против потолка E0, обе схемы инициализации.
% Источник: experiments/raw/E1-run.txt, E1-matrix.json. Медиана по 5 seed.
\begin{table}[htbp]
\centering
\caption{Ошибка после обучения (медиана по пяти запускам) в сопоставлении с
потолком $E_0$ того же базиса, $n=10$. Приведены обе схемы инициализации.}
\label{tab:e1-matrix}
\small
\begin{tabular}{llccc}
\hline
Целевая функция & Базис & $E_0$ (потолок) & $E_1$ (init `coef') & $E_1$ (init `function') \\
\hline
""" + "\n".join(rows) + r"""
\hline
\end{tabular}
\end{table}
""")

print(f"\nТаблицы сохранены в {TAB}")
