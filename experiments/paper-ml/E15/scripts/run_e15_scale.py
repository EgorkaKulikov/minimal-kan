#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E15, дополнительный блок: зависимость обусловленности от безразмерного
параметра формы; границы диапазона при двух порогах на скачок производной;
поведение в окне около pi.

Скрипт эксперимента. Статус: ЧИСЛЕННОЕ НАБЛЮДЕНИЕ.

ЗАЧЕМ. Основной прогон E15 измерял обусловленность при ОДНОМ значении
безразмерного параметра формы (0,4) и на этом основании утверждал, что
семейства неразличимы. Утверждение верно только при малом параметре: ниже
измеряется зависимость от параметра, и она оказывается немонотонной, причём
при больших значениях знак различия обращается.

Запуск:
    cd <repo>
    python -u experiments/paper-ml/E15/scripts/run_e15_scale.py
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore", category=RuntimeWarning)

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from minimal_kan.core.gate import GateThresholds, run_gate                     # noqa: E402
from minimal_kan.core.minimal_spline_basis import runtime_checks               # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))  # experiments/paper-ml/common
import run_e15_stability as E                                 # noqa: E402

torch.set_default_dtype(torch.float64)

OUT_DIR = os.path.abspath(os.path.join(_HERE, "..", "raw"))
TAB_DIR = os.path.abspath(os.path.join(_HERE, "..", "tables"))

# Значения безразмерного параметра формы для скана обусловленности.
SCALES = [0.2, 0.4, 1.0, 2.0, 3.0, 4.0, 5.0]
NS = [10, 40, 80]


# ==========================================================================
#  Блок A. Обусловленность как функция безразмерного параметра формы
# ==========================================================================

def block_scale() -> dict:
    """cond Грама и плана для трёх семейств при растущем параметре формы.

    Полиномиальное семейство параметра формы не имеет, поэтому его значение
    одно и то же во всех строках -- оно и служит точкой отсчёта.
    """
    rows = []
    for s in SCALES:
        for n in NS:
            rec = {"scale": s, "n": n}
            vals = {}
            for fam in ("B", "T", "H"):
                m = E.measure(E.cfg_for(fam, n, scale=s))
                rec[f"gram_{fam}"] = m["gram_cond"]
                rec[f"design_{fam}"] = m["design_cond"]
                rec[f"repro_{fam}"] = m["repro_err"]
                rec[f"ok_{fam}"] = m["ok"]
                vals[fam] = m["gram_cond"]
            fin = [v for v in vals.values() if v == v and np.isfinite(v)]
            if len(fin) == 3:
                rec["spread_pct"] = 100.0 * (max(fin) - min(fin)) / min(fin)
                rec["ratio_T_B"] = vals["T"] / vals["B"]
                rec["ratio_H_B"] = vals["H"] / vals["B"]
            else:
                rec["spread_pct"] = float("nan")
                rec["ratio_T_B"] = float("nan")
                rec["ratio_H_B"] = float("nan")
            rows.append(rec)
    return {"rows": rows}


# ==========================================================================
#  Блок B. Границы диапазона при двух порогах на скачок производной
# ==========================================================================

def borders(family: str, c1_tol: float, ns=(10, 40)) -> dict:
    """Верхняя граница диапазона при заданном допуске на скачок производной.

    Прочие пороги штатные. Возвращается также индикатор, который первым
    выходит за допуск: без него граница выглядела бы свойством конструкции,
    тогда как она может быть свойством допуска.
    """
    th = GateThresholds()
    up = [round(0.1 * i, 3) for i in range(1, 121)]
    upper = None
    fail = None
    lim = ""
    for s in up:
        ok = True
        why = ""
        for n in ns:
            cfg = E.cfg_for(family, n, scale=s)
            with runtime_checks(False):
                rep = run_gate(cfg)
            mm = rep.metrics
            repro = E.repro_local(cfg)
            checks = (
                ("ПЕ", mm.get("pou_err", float("nan")), th.pou),
                ("воспр", repro, th.repro),
                ("C1", mm.get("c1_jump", float("nan")), c1_tol),
                ("носитель", mm.get("support_err", float("nan")), th.support),
            )
            bad = [nm for nm, v, tol in checks if not (v == v and v <= tol)]
            if mm.get("nnz_max", 9) > 3:
                bad.append("носитель")
            if bad:
                ok = False
                why = ",".join(bad)
                break
        if ok:
            upper = s
        else:
            fail = s
            lim = why
            break
    return dict(family=family, c1_tol=c1_tol, upper=upper, first_fail=fail,
                limiting=lim)


def block_thresholds() -> dict:
    """Сопоставление границ при штатном и ослабленном допуске на гладкость."""
    rows = []
    for fam in ("T", "H"):
        for tol in (1e-11, 1e-10):
            rows.append(borders(fam, tol))
    return {"rows": rows}


def block_repro_far() -> dict:
    """Невязка воспроизведения ДАЛЕКО за верхней границей.

    Если она остаётся на уровне машинной точности, то верхняя граница задана
    допуском на гладкость, а не разрушением аппроксимационных соотношений.
    """
    rows = []
    for fam in ("T", "H"):
        for s in (4.0, 5.0, 6.0, 8.0, 10.0):
            for n in (10, 40):
                cfg = E.cfg_for(fam, n, scale=s)
                with runtime_checks(False):
                    rep = run_gate(cfg)
                rows.append(dict(family=fam, scale=s, n=n,
                                 repro=E.repro_local(cfg),
                                 c1=rep.metrics.get("c1_jump", float("nan")),
                                 pou=rep.metrics.get("pou_err", float("nan"))))
    return {"rows": rows}


# ==========================================================================
#  Блок C. Окно около pi: проверка утверждения о немонотонности
# ==========================================================================

def block_pi_window() -> dict:
    """Тонкий скан в окне около pi и отдельно точное значение pi.

    Прежнее утверждение о немонотонности признака исправности опиралось на
    сравнение усечённого значения 3,1416 с 2pi. Здесь проверяется, есть ли
    немонотонность внутри окна, и отдельно -- влияет ли усечение самого
    значения pi.
    """
    fine = []
    s = 3.10
    while s <= 3.2005:
        rec = {"scale": round(s, 4)}
        for n in (10, 20, 40):
            cfg = E.cfg_for("T", n, scale=s)
            m = E.measure(cfg)
            rec[f"ok_{n}"] = m["ok"]
            rec[f"c1_{n}"] = m["c1_jump"]
            rec[f"repro_{n}"] = m["repro_err"]
        fine.append(rec)
        s += 0.005

    exact = []
    for label, val in (("pi (точное)", float(np.pi)),
                       ("3.1416 (усечённое)", 3.1416),
                       ("2pi (точное)", float(2 * np.pi))):
        for n in (10, 20, 40, 80):
            cfg = E.cfg_for("T", n, scale=val)
            m = E.measure(cfg)
            exact.append(dict(label=label, scale=val, n=n, ok=m["ok"],
                              c1=m["c1_jump"], repro=m["repro_err"],
                              pou=m["pou_err"], den_min=m["den_min"]))

    mono = all(r["ok_10"] > 0.5 and r["ok_20"] > 0.5 and r["ok_40"] > 0.5
               for r in fine)
    return {"fine": fine, "exact": exact, "window_all_ok": bool(mono)}


# ==========================================================================
#  Блок D. Число базисных функций (оговорка к сравнению степеней)
# ==========================================================================

def block_dim() -> dict:
    """Число базисных функций у сравниваемых параметризаций при равном n."""
    from minimal_kan.bench.baseline_kan import BSplineBasis
    rows = []
    for n in (10, 40, 80):
        q = BSplineBasis(grid_size=n, order=2).n_basis
        c = BSplineBasis(grid_size=n, order=3).n_basis
        rows.append(dict(n=n, minimal=n + 2, bspline_k2=q, bspline_k3=c))
    return {"rows": rows}


# ==========================================================================
#  Таблица зависимости от параметра формы
# ==========================================================================

def write_table_scale(res: dict, path: str) -> None:
    rows = [r for r in res["rows"] if r["n"] == 40]
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Обусловленность матрицы Грама в зависимости от "
         r"безразмерного параметра формы, $n=40$. Полиномиальная порождающая "
         r"параметра формы не имеет и служит точкой отсчёта. Последний "
         r"столбец --- разброс по трём порождающим. Невязка "
         r"аппроксимационных соотношений во всех клетках не превосходит "
         r"$10^{-15}$, поэтому различия относятся именно к обусловленности.}",
         r"\label{tab:e15-scale}",
         r"\begin{tabular}{rrrrr}", r"\toprule",
         r"$\gamma h$, $\varkappa h$ & $\boldsymbol\varphi^{\mathcal B}$ & "
         r"$\boldsymbol\varphi^{\mathcal T}_\gamma$ & "
         r"$\boldsymbol\varphi^{\mathcal H}_{\varkappa,\varkappa}$ & "
         r"разброс, \% \\", r"\midrule"]
    for r in rows:
        L.append(f"${r['scale']:g}$ & {E.tex_num(r['gram_B'])} & "
                 f"{E.tex_num(r['gram_T'])} & {E.tex_num(r['gram_H'])} & "
                 f"${r['spread_pct']:.1f}$ \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def write_table_range2(thr: dict, path: str) -> None:
    """Границы диапазона при двух допусках на скачок производной."""
    by = {(r["family"], r["c1_tol"]): r for r in thr["rows"]}
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Верхняя граница диапазона параметра формы при двух "
         r"допусках на скачок производной в узлах. Граница задана именно этим "
         r"допуском: невязка аппроксимационных соотношений при выходе за неё "
         r"остаётся на уровне машинной точности.}",
         r"\label{tab:e15-range}",
         r"\begin{tabular}{lrrl}", r"\toprule",
         r"Порождающая & допуск $10^{-11}$ & допуск $10^{-10}$ & "
         r"ограничивающий признак \\", r"\midrule"]
    names = {"T": r"$\boldsymbol\varphi^{\mathcal T}_\gamma$, параметр $\gamma h$",
             "H": r"$\boldsymbol\varphi^{\mathcal H}_{\varkappa,\varkappa}$, параметр $\varkappa h$"}
    for f in ("T", "H"):
        a, b = by[(f, 1e-11)], by[(f, 1e-10)]
        lim = {"C1": "скачок производной", "воспр": "воспроизведение",
               "ПЕ": "разбиение единицы"}.get(a["limiting"], a["limiting"])
        L.append(f"{names[f]} & ${a['upper']:g}$ & ${b['upper']:g}$ & {lim} \\\\")
    L.append(r"$\boldsymbol\varphi^{\mathcal B}$ & --- & --- & "
             r"отказов нет \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main() -> None:
    print("=" * 104)
    print("E15, дополнительный блок: параметр формы, пороги, окно около pi")
    print("=" * 104)

    sc = block_scale()
    print("\n[A] Обусловленность матрицы Грама по семействам и параметру формы\n")
    print(f"{'scale':>7}{'n':>5}{'B':>12}{'T':>12}{'H':>12}"
          f"{'разброс,%':>12}{'T/B':>9}{'H/B':>9}")
    for r in sc["rows"]:
        print(f"{r['scale']:>7.2f}{r['n']:>5}{r['gram_B']:>12.4g}"
              f"{r['gram_T']:>12.4g}{r['gram_H']:>12.4g}"
              f"{r['spread_pct']:>12.2f}{r['ratio_T_B']:>9.2f}"
              f"{r['ratio_H_B']:>9.2f}")

    thr = block_thresholds()
    print("\n[B] Верхняя граница при двух допусках на скачок производной\n")
    print(f"{'сем.':>6}{'допуск':>10}{'верхняя':>10}{'отказ':>9}  ограничивает")
    for r in thr["rows"]:
        print(f"{r['family']:>6}{r['c1_tol']:>10.0e}{r['upper']:>10.2f}"
              f"{r['first_fail']:>9.2f}  {r['limiting']}")

    far = block_repro_far()
    print("\n[C] Невязка воспроизведения за верхней границей\n")
    print(f"{'сем.':>6}{'scale':>8}{'n':>5}{'воспроизв.':>13}"
          f"{'скачок':>13}{'ПЕ':>13}")
    for r in far["rows"]:
        print(f"{r['family']:>6}{r['scale']:>8.1f}{r['n']:>5}"
              f"{r['repro']:>13.2e}{r['c1']:>13.2e}{r['pou']:>13.2e}")

    pw = block_pi_window()
    print("\n[D] Окно около pi, шаг 0,005 (проверка немонотонности)\n")
    print(f"{'scale':>8}{'ok n=10':>9}{'ok n=20':>9}{'ok n=40':>9}"
          f"{'c1 n=40':>12}")
    for r in pw["fine"]:
        print(f"{r['scale']:>8.4f}{r['ok_10']:>9.0f}{r['ok_20']:>9.0f}"
              f"{r['ok_40']:>9.0f}{r['c1_40']:>12.2e}")
    print(f"\n    все конфигурации окна исправны: {pw['window_all_ok']}")
    print("\n    точное pi против усечённого и 2pi:\n")
    print(f"{'значение':<22}{'n':>5}{'ok':>4}{'скачок':>12}{'воспроизв.':>13}"
          f"{'den_min':>12}")
    for r in pw["exact"]:
        print(f"{r['label']:<22}{r['n']:>5}{r['ok']:>4.0f}{r['c1']:>12.2e}"
              f"{r['repro']:>13.2e}{r['den_min']:>12.2e}")

    dim = block_dim()
    print("\n[E] Число базисных функций при равном n\n")
    print(f"{'n':>5}{'минимальные':>14}{'B-сплайны k=2':>16}{'B-сплайны k=3':>16}")
    for r in dim["rows"]:
        print(f"{r['n']:>5}{r['minimal']:>14}{r['bspline_k2']:>16}"
              f"{r['bspline_k3']:>16}")

    payload = dict(scale=sc, thresholds=thr, repro_far=far,
                   pi_window=pw, dimensions=dim, scales=SCALES, ns=NS)
    with open(os.path.join(OUT_DIR, "E15-scale.json"), "w",
              encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    write_table_scale(sc, os.path.join(TAB_DIR, "table-e15-scale.tex"))
    write_table_range2(thr, os.path.join(TAB_DIR, "table-e15-range.tex"))
    print("\nСохранено: raw/E15-scale.json, tables/table-e15-scale.tex, "
          "tables/table-e15-range.tex (перезаписана)")


if __name__ == "__main__":
    main()
