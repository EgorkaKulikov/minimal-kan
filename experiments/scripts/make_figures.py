#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Рисунки для блока E0-E2.

Читает JSON из `../raw/`, пишет PDF в `../figures/`.
Никаких вычислений здесь не выполняется -- только визуализация уже
зафиксированных чисел, чтобы рисунок нельзя было получить иначе, чем из
опубликованных сырых данных.

Запуск: python make_figures.py
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.abspath(os.path.join(HERE, "..", "raw"))
FIG = os.path.abspath(os.path.join(HERE, "..", "figures"))
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({"font.size": 9, "figure.dpi": 130,
                     "axes.grid": True, "grid.alpha": 0.3,
                     "legend.frameon": False})

E0 = json.load(open(os.path.join(RAW, "E0-matrix.json")))
E2 = json.load(open(os.path.join(RAW, "E2-curves.json")))
try:
    E1 = json.load(open(os.path.join(RAW, "E1-matrix.json")))
except FileNotFoundError:
    E1 = None

FLOOR = 1e-13


# ======================================================================
# Рис. 1 -- окно согласования по параметру формы (E0-gamma)
# ======================================================================
fig, ax = plt.subplots(figsize=(5.4, 3.5))
scan = E0["gamma_scan"]
for n, mark in ((10, "o"), (20, "s"), (40, "^")):
    xs, ys = [], []
    for key, v in scan.items():
        nn, r = key.split("|")
        if int(nn) != n:
            continue
        xs.append(float(r))
        ys.append(v["gain"])
    pts = sorted(zip(xs, ys))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], mark + "-",
            ms=3.5, lw=1.1, label=f"$n={n}$")
ax.axhline(1.0, color="k", lw=0.8, ls=":")
ax.axvline(1.0, color="r", lw=0.8, ls="--", alpha=0.6)
ax.set_yscale("log")
ax.set_xlabel(r"$\gamma/\gamma_0$  (рассогласование по параметру формы)")
ax.set_ylabel(r"выигрыш $G=E_0(\mathcal{B})/E_0(\mathcal{T}_\gamma)$")
ax.set_title(r"Окно согласования, цель $\sin(8x)$, $\gamma_0=4$")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig-gamma-window.pdf"))
plt.close(fig)
print("fig-gamma-window.pdf")


# ======================================================================
# Рис. 2 -- ошибка против числа узлов
# ======================================================================
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
panels = [("harm1d", ["B", "T(g=4)*", "T(g=6)", "cubic"], r"$\sin(8x)$: согласовано с $\mathcal{T}_4$"),
          ("exp1d", ["B", "H(k=3)*", "H(k=1.5)", "cubic"], r"$\mathrm{sh}(3u)$: согласовано с $\mathcal{H}_3$"),
          ("mixed1d", ["B", "T(g=4)*", "H(k=3)*", "cubic"], r"смешанная: согласования нет")]
style = {"B": ("k", "o"), "cubic": ("0.55", "d"),
         "T(g=4)*": ("tab:red", "s"), "T(g=6)": ("tab:orange", "v"),
         "H(k=3)*": ("tab:blue", "^"), "H(k=1.5)": ("tab:cyan", "v")}
for ax, (nm, labs, title) in zip(axes, panels):
    for lab in labs:
        cur = E2["curves_e0"].get(f"{nm}|{lab}")
        if not cur:
            continue
        ns = sorted(int(k) for k in cur)
        ys = [max(cur[str(n)], FLOOR) for n in ns]
        c, m = style.get(lab, ("0.3", "x"))
        ax.plot(ns, ys, m + "-", color=c, ms=4, lw=1.2, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("число сеточных интервалов $n$")
    ax.set_title(title, fontsize=9)
    ax.axhline(FLOOR, color="r", ls=":", lw=0.8)
    ax.legend(fontsize=7.5, loc="lower left")
axes[0].set_ylabel(r"$E_0$ (RMSE, без обучения)")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig-error-vs-nodes.pdf"))
plt.close(fig)
print("fig-error-vs-nodes.pdf")


# ======================================================================
# Рис. 3 -- E1 против потолка E0 (разделение объяснений, проектное решение)
# ======================================================================
if E1 is not None:
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    cols = {"B": "k", "cubic": "0.55"}
    seen = set()
    for key, v in E1["res"].items():
        scheme, nm, lab = key.split("|")
        if scheme != "function" or not v.get("gate"):
            continue
        e0 = max(v["e0"], FLOOR)
        e1 = max(v["median"], FLOOR)
        if lab.endswith("*"):
            c, m, s = "tab:red", "*", 90
        elif lab == "B":
            c, m, s = "k", "o", 26
        elif lab == "cubic":
            c, m, s = "0.55", "d", 26
        else:
            c, m, s = "tab:blue", ".", 18
        key2 = (c, m)
        ax.scatter(e0, e1, c=c, marker=m, s=s, alpha=0.75,
                   label=({"tab:red*": "согласованный базис"}.get(c + m)
                          if key2 not in seen else None))
        seen.add(key2)
    lims = [1e-16, 1e0]
    ax.plot(lims, lims, "k--", lw=0.9, label=r"$E_1=E_0$ (потолок достигнут)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(*lims); ax.set_ylim(*lims)
    ax.set_xlabel(r"$E_0$ — потолок базиса (прямое НК, без обучения)")
    ax.set_ylabel(r"$E_1$ — достигнуто обучением (медиана по 5 seed)")
    ax.set_title("Разделение объяснений: аппроксимация или оптимизация")
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], ls="--", c="k", label=r"$E_1=E_0$"),
        Line2D([], [], ls="", marker="*", c="tab:red", ms=9, label="согласованный базис"),
        Line2D([], [], ls="", marker="o", c="k", ms=5, label=r"базлайн $\mathcal{B}$"),
        Line2D([], [], ls="", marker="d", c="0.55", ms=5, label="кубический ориентир"),
        Line2D([], [], ls="", marker=".", c="tab:blue", ms=8, label="рассогласованные"),
    ], fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig-e1-vs-e0.pdf"))
    plt.close(fig)
    print("fig-e1-vs-e0.pdf")

print(f"\nРисунки сохранены в {FIG}")
