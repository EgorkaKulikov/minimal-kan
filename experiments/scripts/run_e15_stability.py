#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Эксперимент E15: устойчивость вычислений минимально-сплайновой параметризации
в сравнении с B-сплайновой.

Скрипт эксперимента.
Статус результатов: ЧИСЛЕННОЕ НАБЛЮДЕНИЕ (не теорема). Независимая проверка --
задача независимых валидационных тестов.

ЗАЧЕМ. Ось «устойчивость вычислений» сравнения с B-сплайновой параметризацией
до сих пор присутствовала только как инженерные пороги без чисел. Здесь
измеряются: обусловленность (Грам и матрица плана), близость к вырождению
(нормированные знаменатели), фактическая потеря точности (разбиение единицы
ВМЕСТЕ с воспроизведением порождающей), границы рабочего диапазона по
безразмерному параметру формы и эффект переноса начала координат.

МЕТОДИЧЕСКОЕ ПРЕДУПРЕЖДЕНИЕ (учтено в блоках 3 и 6). Разбиение единицы
выполняется автоматически при [phi]_0 = 1 и потому является ЛОЖНОПОЛОЖИТЕЛЬНЫМ
индикатором: оно проходит и на подменённом базисе. Поэтому всюду вместе с
`pou_err` приводится `repro_err` -- невязка воспроизведения НЕТРИВИАЛЬНЫХ
элементов порождающего пространства.

ЗАПУСК:
    cd <repo>
    python -u experiments/scripts/run_e15_stability.py
"""
from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from minimal_spline_basis import (BasisConfig, MinimalSplineBasis,  # noqa: E402
                                  runtime_checks)
from gate import run_gate, GateThresholds                          # noqa: E402
from baseline_kan import BSplineBasis                              # noqa: E402

torch.set_default_dtype(torch.float64)

A_LEFT, B_RIGHT = -1.0, 1.0
NS = [5, 10, 20, 40, 80]

# Безразмерные параметры формы, при которых сравниваются семейства.
# Значения взяты рабочими: gamma*h = kappa*h = 0.4 достижимо на всех n из NS
# (gamma = 0.4/h), лежит внутри диапазона, объявленного рабочим, и одинаково
# для T и H -- это и делает сравнение семейств однофакторным.
SHAPE_SCALE_REF = 0.4

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "raw"))
TAB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tables"))


# ==========================================================================
#  Служебное
# ==========================================================================

def dense_grid(n: int, per: int = 40) -> torch.Tensor:
    """Плотная контрольная сетка на [a,b) (как в gate: без правого конца)."""
    return torch.linspace(A_LEFT, B_RIGHT, per * n + 1, dtype=torch.float64)[:-1]


def design_cond(mat: torch.Tensor) -> float:
    """Число обусловленности матрицы плана в спектральной норме."""
    if not torch.isfinite(mat).all():
        return float("nan")
    try:
        s = torch.linalg.svdvals(mat.to(torch.float64))
        smin = float(s.min())
        if smin <= 0.0:
            return float("inf")
        return float(s.max()) / smin
    except Exception:
        return float("inf")


def gram_cond_from(mat: torch.Tensor, w: torch.Tensor) -> float:
    """cond матрицы Грама int omega_i omega_j по квадратуре (mat, w)."""
    G = (mat * w[:, None]).T @ mat
    try:
        return float(torch.linalg.cond(G))
    except Exception:
        return float("inf")


def gauss_grid(n: int, npt: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
    """Узлы и веса Гаусса--Лежандра по каждому из n сеточных интервалов."""
    gx, gw = np.polynomial.legendre.leggauss(npt)
    gx = torch.from_numpy(gx).to(torch.float64)
    gw = torch.from_numpy(gw).to(torch.float64)
    h = (B_RIGHT - A_LEFT) / n
    xs, ws = [], []
    for k in range(n):
        lo = A_LEFT + k * h
        hi = lo + h
        xs.append(0.5 * (hi - lo) * gx + 0.5 * (hi + lo))
        ws.append(0.5 * (hi - lo) * gw)
    return torch.cat(xs), torch.cat(ws)


def cfg_for(family: str, n: int, scale: float = SHAPE_SCALE_REF,
            **kw) -> BasisConfig:
    """Конфигурация семейства при заданном безразмерном параметре формы."""
    h = (B_RIGHT - A_LEFT) / n
    if family == "B":
        return BasisConfig(family="B", n=n, **kw)
    if family == "T":
        return BasisConfig(family="T", n=n, gamma=scale / h, **kw)
    if family == "H":
        return BasisConfig(family="H", n=n, p=scale / h, q=scale / h, **kw)
    raise ValueError(family)


# ==========================================================================
#  Независимая невязка аппроксимационных соотношений
# ==========================================================================

def repro_local(cfg: BasisConfig, per: int = 20) -> float:
    """Невязка аппроксимационных соотношений, НЕ зависящая от пути gate.

    ЗАЧЕМ ОТДЕЛЬНАЯ ФУНКЦИЯ. Штатный gate проверяет воспроизведение в
    глобальных координатах, а при непредставимых в них величинах a_j^N
    переключается на локальные. Точка переключения задана порогом по модулю
    a_j^N, поэтому при промежуточных параметрах формы (например q*h около
    единицы при малом n) невязка измеряется в глобальных координатах и растёт
    ПО ПРИЧИНЕ АРИФМЕТИКИ, а не из-за базиса: при n=10 и q*h=1.2 gate даёт
    1.6e-11, тогда как при n=40 и том же q*h -- 5.1e-16. Использование такой
    величины для границ рабочего диапазона дало бы границу порога, а не
    границу конструкции.

    Здесь соотношения всегда проверяются в ЛОКАЛЬНЫХ координатах интервала,
    причём начало координат берётся ИЗ СЕТКИ (c_k = x_k), а не из кэша
    реализации: независимость от проверяемого механизма сохраняется, и при
    подмене базиса сдвигом невязка по-прежнему растёт (проверено в блоке 4).
    Величина одинакова по построению для всех трёх семейств.
    """
    with runtime_checks(False):
        b = MinimalSplineBasis(cfg)
        td = dense_grid(cfg.n, per=per)
        W, idx = b.basis_sparse(td)

        k = torch.floor((td - cfg.a) / cfg.h).to(torch.long).clamp(0, cfg.n - 1)
        c = b.x[k + 2] if cfg.shift else torch.zeros_like(td)
        offs = torch.arange(-1, 3)
        un = b.x[(k[:, None] + offs[None, :]) + 2] - c[:, None]
        P = b.gen.phi(un, 0)
        Q = b.gen.phi(un, 1)
        D = torch.cross(P, Q, dim=-1)
        Pm, Qm, Dm = P[:, 0:3], Q[:, 0:3], D[:, 1:4]
        A = Pm - ((Dm * Pm).sum(-1) / (Dm * Qm).sum(-1)).unsqueeze(-1) * Qm
        phi_u = b.gen.phi(td - c, 0)

        # ЛОВУШКА: встроенный max() молча возвращает первый аргумент при
        # сравнении с nan (nan > 0.0 ложно), поэтому неисправная
        # конфигурация давала бы невязку 0 вместо nan. Конечность
        # проверяется явно.
        if not (torch.isfinite(W).all() and torch.isfinite(A).all()):
            return float("nan")
        err = 0.0
        an = float(A.abs().max())
        for i in range(3):
            got = (W * A[:, :, i]).sum(-1)
            want = phi_u[:, i]
            scale = max(1.0, float(want.abs().max()), an)
            e = float((got - want).abs().max()) / scale
            if not (e == e):
                return float("nan")
            err = max(err, e)
    return err


def nonneg_min(cfg: BasisConfig, per: int = 40) -> float:
    """Минимум значений базиса (контроль неотрицательности, отдельное свойство)."""
    with runtime_checks(False):
        b = MinimalSplineBasis(cfg)
        return float(b.basis(dense_grid(cfg.n, per=per)).min())


# ==========================================================================
#  Индикаторы одной конфигурации
# ==========================================================================

def measure(cfg: BasisConfig) -> Dict[str, float]:
    """Полный набор индикаторов устойчивости для одной конфигурации.

    Возвращает:
      den_min    -- нормированный минимальный знаменатель формул базиса;
      chain_min  -- нормированный определитель полноты цепочки;
      pou_err    -- невязка разбиения единицы (ЛОЖНОПОЛОЖИТЕЛЬНЫЙ индикатор);
      repro_err  -- невязка воспроизведения нетривиальных элементов V_phi;
      gram_cond  -- обусловленность матрицы Грама;
      design_cond-- обусловленность матрицы плана НК на плотной сетке;
      min_val    -- минимум значений базиса (неотрицательность);
      c1_jump    -- скачок в узлах (контроль гладкости).
    """
    r: Dict[str, float] = {}
    try:
        with runtime_checks(False):
            rep = run_gate(cfg)
            r["den_min"] = rep.diagnostics.get("den_min", float("nan"))
            r["chain_min"] = rep.diagnostics.get("chain_min", float("nan"))
            r["gram_cond"] = rep.diagnostics.get("gram_cond", float("nan"))
            r["min_val"] = rep.diagnostics.get("min_val", float("nan"))
            r["pou_err"] = rep.metrics.get("pou_err", float("nan"))
            r["c1_jump"] = rep.metrics.get("c1_jump", float("nan"))
            r["gate_repro"] = rep.metrics.get("repro_err", float("nan"))
            r["gate_reasons"] = "; ".join(rep.reasons)
            # Независимая невязка (см. `repro_local`): штатная величина gate
            # зависит от порога переключения координат и потому непригодна
            # для границ рабочего диапазона.
            r["repro_err"] = repro_local(cfg)
            # Пороги НЕ выбираются здесь: берутся из контракта реализации
            # (`GateThresholds`), иначе граница рабочего диапазона отражала бы
            # произвольный выбор измеряющего, а не свойство конструкции.
            th = GateThresholds()
            vals = (r["pou_err"], r["repro_err"], r["c1_jump"])
            finite = all(v == v for v in vals)
            r["ok"] = float(finite and r["pou_err"] <= th.pou
                            and r["repro_err"] <= th.repro
                            and r["c1_jump"] <= th.c1
                            and rep.metrics.get("support_err", 1.0) <= th.support
                            and rep.metrics.get("nnz_max", 9) <= 3)
            r["gate_ok"] = r["ok"]
            # Какой именно индикатор ограничивает конфигурацию (для отчёта).
            lim = []
            if not (r["pou_err"] <= th.pou):
                lim.append("ПЕ")
            if not (r["repro_err"] <= th.repro):
                lim.append("воспр")
            if not (r["c1_jump"] <= th.c1):
                lim.append("C1")
            if not (rep.metrics.get("support_err", 1.0) <= th.support):
                lim.append("носитель")
            r["limiting"] = ",".join(lim)

            b = MinimalSplineBasis(cfg)
            td = dense_grid(cfg.n)
            r["design_cond"] = design_cond(b.basis(td))
    except Exception as exc:                                # noqa: BLE001
        for k in ("den_min", "chain_min", "gram_cond", "min_val",
                  "pou_err", "repro_err", "c1_jump", "design_cond",
                  "gate_repro"):
            r.setdefault(k, float("nan"))
        r["gate_ok"] = 0.0
        r["ok"] = 0.0
        r["error"] = f"{type(exc).__name__}: {exc}"
    return r


def measure_bspline(n: int, order: int = 2) -> Dict[str, float]:
    """Индикаторы для КЛАССИЧЕСКОЙ B-сплайновой параметризации (внешний путь).

    Реализация независима от минимально-сплайновой: рекурсия Кокса--де Бура
    (`baseline_kan.BSplineBasis`). Это даёт вторую, независимую точку отсчёта
    для полиномиального случая: `family='B'` измеряет ТУ ЖЕ конструкцию, что
    T и H, тогда как здесь измеряется стандартный алгоритм.

    order=2 -- квадратичные (сопоставимо по гладкости с минимальными сплайнами);
    order=3 -- кубические (базовый вариант исходной архитектуры).
    """
    r: Dict[str, float] = {}
    bs = BSplineBasis(grid_size=n, order=order, a=A_LEFT, b=B_RIGHT)
    td = dense_grid(n)
    W = bs(td.reshape(-1, 1)).reshape(td.numel(), -1)
    r["pou_err"] = float((W.sum(-1) - 1.0).abs().max())
    r["min_val"] = float(W.min())
    r["design_cond"] = design_cond(W)
    tq, wq = gauss_grid(n)
    Wq = bs(tq.reshape(-1, 1)).reshape(tq.numel(), -1)
    r["gram_cond"] = gram_cond_from(Wq, wq)
    # Воспроизведение нетривиальных элементов: для B-сплайнов порядка k
    # пространство содержит 1, t, t^2 при k >= 2. Коэффициенты узловых
    # значений (Greville abscissae) дают точное представление t.
    g = bs.grid
    kk = bs.order
    grev = torch.stack([g[i + 1:i + kk + 1].mean() for i in range(bs.n_basis)])
    got = W @ grev
    r["repro_err"] = float((got - td).abs().max())
    r["den_min"] = float("nan")     # понятие не определено для этой схемы
    r["chain_min"] = float("nan")
    r["c1_jump"] = float("nan")
    r["gate_ok"] = 1.0
    return r


# ==========================================================================
#  Блок 1-2. Обусловленность и близость к вырождению по семействам и n
# ==========================================================================

def block_families() -> Dict[str, List[dict]]:
    """Сравнение трёх семейств при ОДНОМ безразмерном параметре формы.

    Однофакторность: gamma*h = q*h = SHAPE_SCALE_REF одинаково для T и H,
    полиномиальное семейство параметра формы не имеет. Различаться может
    только порождающее пространство.
    """
    out: List[dict] = []
    for n in NS:
        for fam in ("B", "T", "H"):
            cfg = cfg_for(fam, n)
            m = measure(cfg)
            m.update(family=fam, n=n, scale=(None if fam == "B" else SHAPE_SCALE_REF),
                     config=cfg.describe())
            out.append(m)
        for order, tag in ((2, "Bspl2"), (3, "Bspl3")):
            m = measure_bspline(n, order)
            m.update(family=tag, n=n, scale=None,
                     config=f"classical B-spline order={order} G={n}")
            out.append(m)
    return {"rows": out}


def block_scale_scan() -> Dict[str, List[dict]]:
    """Скан по безразмерному параметру формы: где начинается срыв.

    Для T ожидается вырождение при gamma*h кратном pi (знаменатель содержит
    sin(gamma*h)); для H -- деградация из-за катастрофического сокращения при
    росте q*h. Скан ведётся ДО ПЕРВОГО ОТКАЗА, а не бисекцией: предикат
    исправности немонотонен по gamma*h, и бисекция даёт артефакты.
    """
    grid_T = [0.01, 0.05, 0.1, 0.4, 1.0, 1.5, 2.0, 2.5, 3.0, 3.10,
              3.1415926, 3.5, 4.0, 4.1888, 4.5, 5.0, 5.6549, 6.0, 6.2831853]
    grid_H = [0.01, 0.05, 0.1, 0.4, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0,
              4.5, 5.0, 6.0, 8.0, 10.0]
    rows: List[dict] = []
    for fam, grid in (("T", grid_T), ("H", grid_H)):
        for s in grid:
            for n in (10, 40):
                cfg = cfg_for(fam, n, scale=s)
                m = measure(cfg)
                m.update(family=fam, n=n, scale=s, config=cfg.describe())
                rows.append(m)
    return {"rows": rows}


def block_scale_invariance() -> Dict[str, List[dict]]:
    """Контроль: при фиксированном безразмерном параметре индикаторы не зависят от n.

    Если это так, границы рабочего диапазона можно приводить в безразмерном
    виде, что и делается в таблице диапазонов.
    """
    rows: List[dict] = []
    for fam in ("T", "H"):
        for s in (0.4, 2.0):
            vals = []
            for n in NS:
                cfg = cfg_for(fam, n, scale=s)
                m = measure(cfg)
                vals.append((n, m["den_min"], m["chain_min"], m["gram_cond"]))
                rows.append(dict(family=fam, n=n, scale=s,
                                 den_min=m["den_min"], chain_min=m["chain_min"],
                                 gram_cond=m["gram_cond"]))
            dm = [v[1] for v in vals]
            spread = (max(dm) - min(dm)) / max(abs(max(dm)), 1e-300)
            rows.append(dict(family=fam, n=-1, scale=s, den_min_spread=spread))
    return {"rows": rows}


# ==========================================================================
#  Блок 5. Перенос начала координат
# ==========================================================================

def block_shift() -> Dict[str, List[dict]]:
    """Количественный эффект переноса начала координат и его незаконность при p != q.

    Для H_{k,k} сравниваются два пути вычисления ОДНОГО И ТОГО ЖЕ базиса:
    без переноса (глобальные координаты) и с переносом в локальный узел.
    Пространство span{1, sh kt, ch kt} инвариантно к сдвигу, поэтому базис
    обязан совпадать, а различаться может только точность вычисления.

    Для p != q пространство span{1, sh pt, ch qt} к сдвигу НЕ инвариантно,
    поэтому «перенос» даёт ДРУГОЙ базис. Это проверяется прямым сравнением
    значений, а НЕ разбиением единицы: последнее проходит и на подменённом
    базисе (ложноположительный индикатор).
    """
    rows: List[dict] = []

    # --- H_{k,k}: эффект переноса при p = q ------------------------------
    for kappa in (1.0, 2.0, 5.0, 10.0, 20.0, 50.0):
        for n in (10, 40):
            rec: Dict[str, object] = dict(family="H", kappa=kappa, n=n,
                                          kh=kappa * (B_RIGHT - A_LEFT) / n)
            for tag, shift in (("noshift", False), ("shift", True)):
                # strict=False: сравнение shift=True/False и есть предмет
                # проверки, поэтому предусловие P3 здесь отключается штатно.
                cfg = BasisConfig(family="H", n=n, p=kappa, q=kappa,
                                  shift=shift, strict=False)
                m = measure(cfg)
                rec[f"pou_{tag}"] = m["pou_err"]
                rec[f"repro_{tag}"] = m["repro_err"]
                rec[f"gate_{tag}"] = m["gate_ok"]
            rows.append(rec)

    # --- H_{p,q}, p != q: перенос подменяет базис -------------------------
    subst: List[dict] = []
    for (p, q) in ((1.0, 1.0), (1.0, 2.0), (1.0, 5.0), (2.0, 10.0)):
        n = 10
        td = dense_grid(n, per=20)
        try:
            with runtime_checks(False):
                b0 = MinimalSplineBasis(BasisConfig(family="H", n=n, p=p, q=q,
                                                    shift=False, strict=False))
                b1 = MinimalSplineBasis(BasisConfig(family="H", n=n, p=p, q=q,
                                                    shift=True, strict=False))
                W0, W1 = b0.basis(td), b1.basis(td)
                dv = float((W0 - W1).abs().max())
                pou1 = float((W1.sum(-1) - 1.0).abs().max())
                rep1 = measure(BasisConfig(family="H", n=n, p=p, q=q,
                                           shift=True, strict=False))["repro_err"]
        except Exception as exc:                            # noqa: BLE001
            dv, pou1, rep1 = float("nan"), float("nan"), float("nan")
        subst.append(dict(p=p, q=q, n=n, basis_diff=dv,
                          pou_shift=pou1, repro_shift=rep1,
                          shift_legal=bool(dv < 1e-10)))

    return {"rows": rows, "substitution": subst}


# ==========================================================================
#  Контроль повышенной точностью (mpmath)
# ==========================================================================

def block_mp_control() -> Dict[str, List[dict]]:
    """Контроль float64 повышенной точностью для гиперболического семейства.

    Величины базиса заданы ОТНОШЕНИЯМИ гиперболических выражений; при большом
    аргументе такое отношение в float64 теряет значащие разряды, тогда как сами
    значения могут совпадать. Поэтому невязка воспроизведения при больших q*h
    перепроверяется в mpmath с 50 знаками: если в повышенной точности невязка
    падает на порядки, значит наблюдаемый в float64 рост есть свойство
    АРИФМЕТИКИ, а не конструкции.
    """
    try:
        import mpmath as mp
    except ImportError:
        return {"rows": [dict(note="mpmath недоступен, контроль пропущен")]}

    mp.mp.dps = 50
    rows: List[dict] = []

    def phi_mp(t, k, deriv):
        if deriv == 0:
            return [mp.mpf(1), mp.sinh(k * t), mp.cosh(k * t)]
        return [mp.mpf(0), k * mp.cosh(k * t), k * mp.sinh(k * t)]

    def cross(u, v):
        return [u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0]]

    def dot(u, v):
        return sum(a * b for a, b in zip(u, v))

    for kh in (2.0, 3.0, 4.0, 5.0):
        n = 20
        h = mp.mpf(B_RIGHT - A_LEFT) / n
        k = mp.mpf(kh) / h
        # Локальные координаты (перенос в x_k): узлы -h, 0, h, 2h.
        nodes = [-h, mp.mpf(0), h, 2 * h]
        P = [phi_mp(u, k, 0) for u in nodes]
        Q = [phi_mp(u, k, 1) for u in nodes]
        D = [cross(P[i], Q[i]) for i in range(4)]
        # a_m^N для позиций 0..2
        A = []
        for i in range(3):
            num, den = dot(D[i + 1], P[i]), dot(D[i + 1], Q[i])
            A.append([P[i][j] - (num / den) * Q[i][j] for j in range(3)])
        # Невязка воспроизведения [phi]_1 в середине интервала
        t = h / 2
        F = phi_mp(t, k, 0)
        L, M = dot(D[1], A[2]), dot(D[0], A[1])
        Mx, R = dot(D[0], A[2]), dot(D[2], A[0])
        w_k = dot(D[1], F) / L
        w_km1 = dot(D[0], F) / M - (Mx / M) * w_k
        w_km2 = dot(D[2], F) / R
        got = w_km2 * A[0][1] + w_km1 * A[1][1] + w_k * A[2][1]
        want = F[1]
        scale = max(mp.mpf(1), abs(want), max(abs(A[i][1]) for i in range(3)))
        rows.append(dict(kh=kh, n=n, repro_mp=float(abs(got - want) / scale)))
    return {"rows": rows}


# ==========================================================================
#  Границы рабочего диапазона
# ==========================================================================

def working_range(family: str, ns=(10, 40)) -> Dict[str, object]:
    """Границы рабочего диапазона по безразмерному параметру формы.

    Нижняя граница: где невязка воспроизведения превышает 1e-11 из-за
    сокращения при малом параметре (базис стремится к полиномиальному, но
    вычисляется через разности близких величин).

    Верхняя граница: первое значение параметра, при котором конфигурация
    отвергается по прямым инвариантам. Скан ведётся возрастающим проходом
    ДО ПЕРВОГО ОТКАЗА: предикат исправности монотонен вне изолированных точек
    вырождения gamma*h in pi*Z, но бисекция по конечной сетке эти точки
    пропускает (валидация E15, Д-3).  Верхняя граница -- граница допуска на
    C^1-склейку (штатный порог GateThresholds().c1 = 1e-11), а не отказ
    конструкции (Д-1, Д-2).
    """
    lo_grid = [10 ** e for e in (-6, -5, -4, -3, -2, -1)]
    up_grid = [round(0.1 * i, 3) for i in range(1, 121)]     # 0.1 .. 12.0
    THRESH = 1e-11

    lower: Optional[float] = None
    lim: str = ""
    for s in lo_grid:
        ok = True
        for n in ns:
            m = measure(cfg_for(family, n, scale=s))
            if not (m["repro_err"] <= THRESH and m["gate_ok"] > 0.5):
                ok = False
                break
        if ok:
            lower = s
            break

    upper: Optional[float] = None
    first_fail: Optional[float] = None
    for s in up_grid:
        ok = True
        for n in ns:
            m = measure(cfg_for(family, n, scale=s))
            if not (m["gate_ok"] > 0.5):
                ok = False
                break
        if ok:
            upper = s
        else:
            first_fail = s
            lim = measure(cfg_for(family, ns[-1], scale=s)).get("limiting", "")
            break

    # Неотрицательность базиса -- СВОЙСТВО, ОТЛИЧНОЕ от исправности:
    # конфигурация может проходить аппроксимационные соотношения, но давать
    # знакопеременные базисные функции. Границы приводятся раздельно, иначе
    # одна из них была бы приписана другому механизму.
    nonneg: Optional[float] = None
    nonneg_fail: Optional[float] = None
    for s in up_grid:
        ok = True
        for n in ns:
            cfg = cfg_for(family, n, scale=s)
            m = measure(cfg)
            mv = m["min_val"]
            if not (m["ok"] > 0.5 and mv == mv and mv >= -1e-12):
                ok = False
                break
        if ok:
            nonneg = s
        else:
            nonneg_fail = s
            break

    return dict(family=family, lower=lower, upper=upper, first_fail=first_fail,
                limiting=lim, nonneg=nonneg, nonneg_fail=nonneg_fail,
                threshold=THRESH)


def block_ranges() -> Dict[str, object]:
    res = {f: working_range(f) for f in ("T", "H")}
    # Полиномиальное семейство параметра формы не имеет: диапазон не применим,
    # но исправность проверяется на всех n -- это и есть его «диапазон».
    pol = []
    for n in NS + [160, 320]:
        m = measure(cfg_for("B", n))
        pol.append(dict(n=n, gate_ok=m["gate_ok"], repro_err=m["repro_err"],
                        pou_err=m["pou_err"], gram_cond=m["gram_cond"],
                        design_cond=m["design_cond"]))
    res["B"] = dict(family="B", note="параметра формы нет", rows=pol)
    return res


# ==========================================================================
#  Печать и сохранение
# ==========================================================================

def fmt(v, w=11, prec=2) -> str:
    if v is None:
        return " " * (w - 1) + "-"
    if isinstance(v, bool):
        return f"{('да' if v else 'нет'):>{w}}"
    if isinstance(v, float) and (v != v):
        return f"{'nan':>{w}}"
    if isinstance(v, float) and v in (float("inf"), float("-inf")):
        return f"{'inf':>{w}}"
    if isinstance(v, float):
        return f"{v:>{w}.{prec}e}"
    return f"{v:>{w}}"


def print_families(res: Dict[str, List[dict]]) -> None:
    print("\n[1] Обусловленность и близость к вырождению по семействам")
    print("    Единый безразмерный параметр формы для T и H: "
          f"gamma*h = q*h = {SHAPE_SCALE_REF}")
    print("    Bspl2/Bspl3 -- классическая B-сплайновая схема (независимая "
          "реализация, рекурсия Кокса--де Бура)\n")
    hdr = (f"{'семейство':<10}{'n':>4}{'gram_cond':>11}{'design_cond':>13}"
           f"{'den_min':>11}{'chain_min':>11}{'pou_err':>11}{'repro_err':>11}"
           f"{'min_val':>11}  gate")
    print(hdr)
    for r in res["rows"]:
        print(f"{r['family']:<10}{r['n']:>4}"
              f"{fmt(r['gram_cond'])}{fmt(r['design_cond'], 13)}"
              f"{fmt(r['den_min'])}{fmt(r['chain_min'])}"
              f"{fmt(r['pou_err'])}{fmt(r['repro_err'])}{fmt(r['min_val'])}"
              f"  {'OK' if r.get('gate_ok', 0) > 0.5 else 'FAIL'}")


def print_scan(res: Dict[str, List[dict]]) -> None:
    print("\n[2] Скан по безразмерному параметру формы (до первого отказа)")
    print("    ВАЖНО: pou_err сам по себе -- ложноположительный индикатор, "
          "читать вместе с repro_err\n")
    print(f"{'сем.':<6}{'scale':>10}{'scale/pi':>10}{'n':>4}{'den_min':>11}"
          f"{'pou_err':>11}{'repro_err':>11}{'min_val':>11}  gate")
    for r in res["rows"]:
        sp = r["scale"] / np.pi if r["scale"] else float("nan")
        print(f"{r['family']:<6}{r['scale']:>10.4f}{sp:>10.3f}{r['n']:>4}"
              f"{fmt(r['den_min'])}{fmt(r['pou_err'])}{fmt(r['repro_err'])}"
              f"{fmt(r['min_val'])}"
              f"  {'OK' if r.get('gate_ok', 0) > 0.5 else 'FAIL'}")


def print_shift(res: Dict[str, List[dict]]) -> None:
    print("\n[3] Перенос начала координат: H_{k,k}")
    print("    Один и тот же базис, два пути вычисления. Различие -- "
          "только точность.\n")
    print(f"{'kappa':>7}{'n':>4}{'k*h':>8}{'pou без':>12}{'pou со':>12}"
          f"{'repro без':>12}{'repro со':>12}{'выигрыш repro':>16}")
    for r in res["rows"]:
        r0, r1 = r["repro_noshift"], r["repro_shift"]
        if isinstance(r0, float) and isinstance(r1, float) and r1 > 0 and r0 == r0:
            g = f"{r0 / r1:.1e}x"
        elif isinstance(r0, float) and r0 != r0:
            g = "inf"
        else:
            g = "-"
        print(f"{r['kappa']:>7.1f}{r['n']:>4}{r['kh']:>8.2f}"
              f"{fmt(r['pou_noshift'], 12)}{fmt(r['pou_shift'], 12)}"
              f"{fmt(r['repro_noshift'], 12)}{fmt(r['repro_shift'], 12)}{g:>16}")

    print("\n[4] H_{p,q} при p != q: перенос подменяет базис")
    print("    Разбиение единицы при подмене ПРОХОДИТ -- проверять надо "
          "воспроизведением и прямым сравнением базисов.\n")
    print(f"{'p':>6}{'q':>6}{'max|w_shift - w_noshift|':>28}"
          f"{'pou со сдвигом':>17}{'repro со сдвигом':>18}{'перенос законен':>18}")
    for r in res["substitution"]:
        print(f"{r['p']:>6.1f}{r['q']:>6.1f}{r['basis_diff']:>28.3e}"
              f"{fmt(r['pou_shift'], 17)}{fmt(r['repro_shift'], 18)}"
              f"{('да' if r['shift_legal'] else 'нет'):>18}")


def print_ranges(res: Dict[str, object]) -> None:
    print("\n[5] Границы рабочего диапазона по безразмерному параметру формы\n")
    print(f"{'семейство':<12}{'нижняя':>12}{'верхняя':>12}{'первый отказ':>16}"
          f"{'неотрицат.':>14}{'первый отказ':>16}  ограничивает")
    for f in ("T", "H"):
        r = res[f]
        print(f"{f:<12}{fmt(r['lower'], 12)}{fmt(r['upper'], 12)}"
              f"{fmt(r['first_fail'], 16)}{fmt(r['nonneg'], 14)}"
              f"{fmt(r['nonneg_fail'], 16)}  {r.get('limiting','')}")
    print("\n    Полиномиальное семейство: параметра формы нет, "
          "исправность на всех проверенных n")
    print(f"    {'n':>6}{'gram_cond':>12}{'design_cond':>14}{'repro_err':>12}  gate")
    for r in res["B"]["rows"]:
        print(f"    {r['n']:>6}{fmt(r['gram_cond'], 12)}"
              f"{fmt(r['design_cond'], 14)}{fmt(r['repro_err'], 12)}"
              f"  {'OK' if r['gate_ok'] > 0.5 else 'FAIL'}")


def print_mp(res: Dict[str, List[dict]]) -> None:
    print("\n[6] Контроль повышенной точностью (mpmath, 50 знаков)")
    print("    Невязка воспроизведения в локальных координатах для H_{k,k}.\n")
    print(f"{'k*h':>8}{'n':>5}{'repro (50 знаков)':>22}")
    for r in res["rows"]:
        if "note" in r:
            print("    " + r["note"])
            continue
        print(f"{r['kh']:>8.2f}{r['n']:>5}{r['repro_mp']:>22.3e}")


# ==========================================================================
#  Таблицы LaTeX
# ==========================================================================

def tex_num(v, prec=1) -> str:
    """Число в формате $a\\cdot10^{b}$ либо целое, либо прочерк."""
    if v is None:
        return "---"
    if isinstance(v, float) and v != v:
        return "---"
    if isinstance(v, float) and v in (float("inf"), float("-inf")):
        return r"$\infty$"
    if isinstance(v, float) and abs(v) >= 1e-3 and abs(v) < 1e4:
        return f"${v:.4g}$".replace("$", "$")
    m, e = f"{v:.{prec}e}".split("e")
    return f"${m}\\cdot10^{{{int(e)}}}$"


LABEL_TEX = {
    "B": r"$\boldsymbol\varphi^{\mathcal B}$",
    "T": r"$\boldsymbol\varphi^{\mathcal T}_\gamma$",
    "H": r"$\boldsymbol\varphi^{\mathcal H}_{\varkappa,\varkappa}$",
    "Bspl2": r"$B$-сплайны, $k=2$",
    "Bspl3": r"$B$-сплайны, $k=3$",
}


def write_table_stability(res: Dict[str, List[dict]], path: str) -> None:
    ns_show = [10, 40, 80]
    order = ["B", "T", "H", "Bspl2", "Bspl3"]
    by = {(r["family"], r["n"]): r for r in res["rows"]}

    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Индикаторы устойчивости вычислений. Для семейств "
         r"$\mathcal T$ и $\mathcal H$ безразмерный параметр формы одинаков и "
         r"равен $" + f"{SHAPE_SCALE_REF:g}" + r"$. Последние две строки каждого "
         r"блока отвечают классической $B$-сплайновой схеме, вычисляемой "
         r"независимой рекурсией. Невязка разбиения единицы приводится вместе "
         r"с невязкой воспроизведения: первая выполняется автоматически при "
         r"$[\boldsymbol\varphi]_0\equiv1$ и потому по отдельности признаком "
         r"исправности не является.}",
         r"\label{tab:e15-stability}",
         r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r"Параметризация & $n$ & $\operatorname{cond}\Gamma$ & "
         r"$\operatorname{cond}A$ & $\delta_{\min}$ & $\Delta_{\min}$ & "
         r"$\varepsilon_{\rm ПЕ}$ & $\varepsilon_{\boldsymbol\varphi}$ \\",
         r"\midrule"]
    for fam in order:
        for i, n in enumerate(ns_show):
            r = by.get((fam, n))
            if r is None:
                continue
            name = LABEL_TEX[fam] if i == 0 else ""
            L.append(f"{name} & ${n}$ & {tex_num(r['gram_cond'])} & "
                     f"{tex_num(r['design_cond'])} & {tex_num(r['den_min'])} & "
                     f"{tex_num(r['chain_min'])} & {tex_num(r['pou_err'])} & "
                     f"{tex_num(r['repro_err'])} \\\\")
        if fam != order[-1]:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def write_table_range(ranges: Dict[str, object], shift: Dict[str, List[dict]],
                      path: str) -> None:
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Границы рабочего диапазона по безразмерному параметру "
         r"формы и эффект переноса начала координат. Верхняя граница есть "
         r"наибольшее значение параметра, при котором конфигурация проходит "
         r"проверку при штатном допуске $10^{-11}$ на скачок производной; "
         r"она есть граница допуска на гладкость, а не отказ конструкции. "
         r"Сканирование ведётся возрастающим проходом: изолированные точки "
         r"вырождения $\gamma h\in\pi\mathbb Z$ бисекция пропускает.}",
         r"\label{tab:e15-range}",
         r"\begin{tabular}{lrrr}", r"\toprule",
         r"Порождающая & нижняя граница & верхняя граница & "
         r"граница неотрицательности \\",
         r"\midrule"]
    names = {"T": r"$\boldsymbol\varphi^{\mathcal T}_\gamma$, параметр $\gamma h$",
             "H": r"$\boldsymbol\varphi^{\mathcal H}_{\varkappa,\varkappa}$, параметр $\varkappa h$"}
    for f in ("T", "H"):
        r = ranges[f]
        L.append(f"{names[f]} & {tex_num(r['lower'])} & {tex_num(r['upper'])} & "
                 f"{tex_num(r['nonneg'])} \\\\")
    L.append(r"$\boldsymbol\varphi^{\mathcal B}$ & --- & --- & "
             r"без ограничения \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def write_table_shift(shift: Dict[str, List[dict]], path: str) -> None:
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Перенос начала координат для гиперболической порождающей. "
         r"Сравниваются два пути вычисления одного и того же базиса при "
         r"$n=40$; различие определяется только арифметикой. В нижнем блоке "
         r"$p\ne q$: пространство не инвариантно относительно сдвига, поэтому "
         r"перенос даёт другой базис, тогда как разбиение единицы при этом "
         r"по-прежнему выполняется.}",
         r"\label{tab:e15-shift}",
         r"\begin{tabular}{rrrrrr}", r"\toprule",
         r"$\varkappa$ & $\varkappa h$ & $\varepsilon_{\boldsymbol\varphi}$ без "
         r"переноса & $\varepsilon_{\boldsymbol\varphi}$ с переносом & "
         r"$\varepsilon_{\rm ПЕ}$ без переноса & $\varepsilon_{\rm ПЕ}$ с переносом \\",
         r"\midrule"]
    for r in shift["rows"]:
        if r["n"] != 40:
            continue
        L.append(f"${r['kappa']:g}$ & ${r['kh']:.2f}$ & "
                 f"{tex_num(r['repro_noshift'])} & {tex_num(r['repro_shift'])} & "
                 f"{tex_num(r['pou_noshift'])} & {tex_num(r['pou_shift'])} \\\\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{6}{l}{$p\ne q$, $n=10$: $\max_j\max_t"
             r"|\omega_j^{\rm перенос}-\omega_j|$ и невязки с переносом} \\")
    for r in shift["substitution"]:
        if r["p"] == r["q"]:
            continue
        L.append(f"\\multicolumn{{2}}{{l}}{{$p={r['p']:g}$, $q={r['q']:g}$}} & "
                 f"{tex_num(r['basis_diff'])} & {tex_num(r['repro_shift'])} & "
                 f"{tex_num(r['pou_shift'])} & --- \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# ==========================================================================
#  main
# ==========================================================================

def main() -> None:
    # Предупреждение W-3 (сдвиг при p != q) ожидаемо: незаконность сдвига и
    # есть предмет измерения в блоке 4. Гасится, чтобы не засорять протокол.
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    print("=" * 112)
    print("E15. УСТОЙЧИВОСТЬ ВЫЧИСЛЕНИЙ: МИНИМАЛЬНО-СПЛАЙНОВАЯ ПРОТИВ "
          "B-СПЛАЙНОВОЙ ПАРАМЕТРИЗАЦИИ")
    print("отрезок [-1,1]; float64; равномерная сетка")
    print("Статус: ЧИСЛЕННОЕ НАБЛЮДЕНИЕ (не теорема)")
    print("=" * 112)

    fam = block_families()
    print_families(fam)

    scan = block_scale_scan()
    print_scan(scan)

    inv = block_scale_invariance()

    shift = block_shift()
    print_shift(shift)

    ranges = block_ranges()
    print_ranges(ranges)

    mpc = block_mp_control()
    print_mp(mpc)

    payload = dict(
        shape_scale_ref=SHAPE_SCALE_REF,
        ns=NS,
        families=fam,
        scale_scan=scan,
        scale_invariance=inv,
        shift=shift,
        ranges=ranges,
        mp_control=mpc,
    )
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TAB_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "E15-stability.json"), "w",
              encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)

    write_table_stability(fam, os.path.join(TAB_DIR, "table-e15-stability.tex"))
    write_table_range(ranges, shift, os.path.join(TAB_DIR, "table-e15-range.tex"))
    write_table_shift(shift, os.path.join(TAB_DIR, "table-e15-shift.tex"))

    print("\n" + "=" * 112)
    print("Сохранено: raw/E15-stability.json, tables/table-e15-{stability,range,shift}.tex")
    print("=" * 112)


if __name__ == "__main__":
    main()
