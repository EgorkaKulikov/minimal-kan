#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Общая инфраструктура экспериментов E0-E2.

Содержит ровно то, что обязано быть ЕДИНЫМ для всех прогонов, чтобы
однофакторность сравнения (A7) не зависела от дисциплины отдельного скрипта:

  * NormalizedTarget -- нормировка целей на ||f||_inf = 1;
  * edge_fn          -- переход от цели на [0,1]^d к функции ребра на [-1,1];
  * BASIS_GRID       -- единый набор вариантов базиса;
  * lsq_generic      -- прямое НК для ЛЮБОГО базиса (нужно для внешнего
                       кубического ориентира, которого нет в src/lsq_fit.py);
  * safe_ratio       -- отношение ошибок с порогом машинной точности (A10).

Модуль НЕ содержит вычисления базиса и обучения: они берутся из `src/`,
который является библиотечным кодом. Здесь только протокол эксперимента.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from minimal_spline_basis import BasisConfig, MinimalSplineBasis  # noqa: E402
from targets import TARGETS, GAMMA_BASIS, KAPPA_BASIS             # noqa: E402
from baseline_kan import BSplineBasis                             # noqa: E402

__all__ = ["NormalizedTarget", "edge_fn", "normalized", "BASIS_GRID",
           "basis_configs", "lsq_generic", "safe_ratio", "EPS_FLOOR",
           "GAMMA0", "KAPPA0", "TARGETS_1D", "fmt", "cubic_basis_for",
           "convergence_order", "nodes_for_accuracy"]

torch.set_default_dtype(torch.float64)

# Порог машинной точности при вычислении отношений ошибок (A10).
# Урок родственной работы: без него отношение считается по шумовому знаменателю.
EPS_FLOOR: float = 1e-13

GAMMA0: float = GAMMA_BASIS     # согласованная частота (= 4.0)
KAPPA0: float = KAPPA_BASIS     # согласованный показатель (= 3.0)

# Одномерные цели в порядке предъявления в таблицах статьи.
TARGETS_1D: List[str] = [
    "poly1d",
    "harm1d", "harm1d_full",
    "exp1d", "exp1d_full",
    "harm1d_detuned", "harm1d_two_freq",
    "mixed1d", "runge1d",
]


# ==========================================================================
#  проектное решение: нормировка целей на единую амплитуду
# ==========================================================================

class NormalizedTarget:
    """Целевая функция, нормированная на ||f||_inf = 1.

    ЗАЧЕМ. Разведочный прогон (`raw/probe.txt`) показал разброс амплитуд
    целей от 1.00 до 10.74. При фиксированном бюджете оптимизации достигаемая
    ошибка следует за амплитудой цели сильнее, чем за выбором базиса: на
    согласованной паре exp1d x H отношение E1/E0 составляет 1.98e+13 без
    нормировки и 0.63 с нормировкой.

    ЗАКОННОСТЬ. Пространство V_phi ЛИНЕЙНО, поэтому
        f in V_phi  <=>  c*f in V_phi
    и уровень структурного согласования (D11) при нормировке НЕ МЕНЯЕТСЯ.
    Преобразование одинаково для всех семейств, поэтому однофакторность
    сравнения сохраняется.

    Интерфейс намеренно повторяет `targets.TargetFunction`, чтобы
    `training.make_dataset` и `compare_families` принимали объект без изменений.
    """

    def __init__(self, target, n_probe: int = 20001):
        u = torch.linspace(-1.0, 1.0, n_probe)
        x = ((u + 1.0) / 2.0)
        if target.d == 1:
            v = target(x.unsqueeze(-1))
        else:
            # Для d > 1 амплитуда оценивается на диагонали и на решётке углов;
            # в блоке E0-E2 используются только d = 1, но интерфейс общий.
            g = torch.stack(torch.meshgrid(*[x[::200]] * target.d, indexing="ij"), -1)
            v = target(g.reshape(-1, target.d))
        self.scale: float = float(v.abs().max())
        if not (self.scale > 0):
            raise ValueError(f"{target.name}: нулевая амплитуда, нормировка невозможна")

        self._t = target
        self.d = target.d
        self.name = target.name
        self.structure = target.structure
        self.matched = target.matched
        self.shape_hint = target.shape_hint
        self.formula = target.formula
        self.note = target.note

    def __call__(self, x: Tensor) -> Tensor:
        return self._t(x) / self.scale

    def match_level(self, family: str) -> str:
        return self._t.match_level(family)

    def describe(self) -> str:
        return f"{self.name}[norm /{self.scale:.4g}] {self.formula}"


def normalized(name: str) -> NormalizedTarget:
    """Нормированная цель по имени (единственная точка входа для E0-E2)."""
    return NormalizedTarget(TARGETS[name])


def edge_fn(target) -> Callable[[Tensor], Tensor]:
    """Функция ОДНОГО ребра на [-1,1] из одномерной цели на [0,1].

    Соответствие областей: u = 2x - 1 (предположение A6), поэтому
    x = (u+1)/2. Используется в E0, где задача ставится на одном ребре.
    """
    if target.d != 1:
        raise ValueError(f"{target.name}: edge_fn определён только для d = 1")

    def f(u: Tensor) -> Tensor:
        return target(((u + 1.0) / 2.0).unsqueeze(-1))

    return f


# ==========================================================================
#  Единый набор вариантов базиса
# ==========================================================================

# (метка, family, параметры) -- ОДИН набор для E0, E1, E2.
# Диагональ матрицы задаётся согласованными параметрами GAMMA0 / KAPPA0,
# остальные значения -- намеренное рассогласование ПО ПАРАМЕТРУ.
BASIS_GRID: List[Tuple[str, str, dict]] = [
    ("B",            "B", {}),
    ("T(g=2)",       "T", {"gamma": 2.0}),
    ("T(g=4)*",      "T", {"gamma": GAMMA0}),
    ("T(g=6)",       "T", {"gamma": 6.0}),
    ("T(g=8)",       "T", {"gamma": 8.0}),
    ("H(k=1.5)",     "H", {"p": 1.5, "q": 1.5}),
    ("H(k=3)*",      "H", {"p": KAPPA0, "q": KAPPA0}),
    ("H(k=4.5)",     "H", {"p": 4.5, "q": 4.5}),
]


def basis_configs(n: int, labels: Optional[Sequence[str]] = None
                  ) -> List[Tuple[str, BasisConfig]]:
    """Конфигурации базиса для данного n.

    Возвращает только те, что удовлетворяют предусловиям (например,
    gamma*h вне запрещённой окрестности). Отсев gate'ом выполняется отдельно
    и ЛОГИРУЕТСЯ, в том числе для family='B', где он всегда
    проходит.
    """
    out: List[Tuple[str, BasisConfig]] = []
    for lab, fam, kw in BASIS_GRID:
        if labels is not None and lab not in labels:
            continue
        try:
            out.append((lab, BasisConfig(fam, n, **kw)))
        except ValueError:
            continue          # нарушено предусловие -> конфигурация исключена
    return out


def cubic_basis_for(n: int, a: float = -1.0, b: float = 1.0) -> BSplineBasis:
    """Внешний кубический ориентир с УРАВНЕННЫМ бюджетом.

    Бюджет: G + k = n + 2 при k = 3  =>  G = n - 1.
    Тогда число коэффициентов на ребро совпадает с минимально-сплайновым.
    """
    return BSplineBasis(grid_size=n - 1, order=3, a=a, b=b)


# ==========================================================================
#  Прямое НК для произвольного базиса
# ==========================================================================

@dataclass
class LsqOut:
    """Результат прямого НК: потолок точности базиса при данном n."""
    label: str
    n: int
    n_basis: int
    rmse: float
    linf: float
    cond: float
    ok: bool = True


def lsq_generic(design: Callable[[Tensor], Tensor],
                f: Callable[[Tensor], Tensor],
                label: str,
                n: int,
                a: float = -1.0,
                b: float = 1.0,
                n_fit: int = 4001,
                n_eval: int = 20011) -> LsqOut:
    """min_c ||f - sum_j c_j w_j||_2 для ЛЮБОГО базиса, заданного `design`.

    Обобщение `src/lsq_fit.lsq_fit_edge` на внешний кубический ориентир,
    у которого нет BasisConfig. Протокол ИДЕНТИЧЕН: та же сетка подгонки,
    та же независимая контрольная сетка, тот же solver.

    Ошибка считается на сетке, НЕ совпадающей с fit-сеткой, иначе измерялась
    бы невязка подгонки, а не аппроксимационная способность.
    """
    with torch.no_grad():
        t_fit = torch.linspace(a, b, n_fit)
        A = design(t_fit)
        y = f(t_fit)
        sol = torch.linalg.lstsq(A, y.unsqueeze(-1), driver="gelsd")
        coef = sol.solution.squeeze(-1)
        try:
            cond = float(torch.linalg.cond(A))
        except Exception:
            cond = float("inf")
        t_ev = torch.linspace(a, b, n_eval)
        resid = (design(t_ev) @ coef) - f(t_ev)
        rmse = float(torch.sqrt((resid ** 2).mean()))
        linf = float(resid.abs().max())
    return LsqOut(label, n, A.shape[-1], rmse, linf, cond)


# ==========================================================================
#  Аналитические утилиты
# ==========================================================================

def safe_ratio(num: float, den: float, floor: float = EPS_FLOOR) -> float:
    """Отношение ошибок с порогом машинной точности (A10).

    Значения ниже `floor` заменяются на `floor`. Без этого отношение
    вычисляется по шумовому знаменателю: в родственной работе
    это давало «выигрыш» в несколько порядков там, где обе ошибки были на
    уровне 1e-14 и различие не имело смысла.
    """
    import math
    if math.isnan(num) or math.isnan(den):
        return float("nan")
    return max(num, floor) / max(den, floor)


def convergence_order(ns: Sequence[int], errs: Sequence[float],
                      floor: float = EPS_FLOOR) -> Optional[float]:
    """Наблюдаемый порядок сходимости: наклон log E по log n (МНК).

    Точки с ошибкой ниже `floor` ИСКЛЮЧАЮТСЯ: там измеряется шум округления,
    а не сходимость, и они систематически занижают наклон.
    Возвращает None, если пригодных точек меньше двух.
    """
    import math
    pts = [(math.log(n), math.log(e)) for n, e in zip(ns, errs)
           if e is not None and not math.isnan(e) and e > floor]
    if len(pts) < 2:
        return None
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den <= 0:
        return None
    return -sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def nodes_for_accuracy(ns: Sequence[int], errs: Sequence[float],
                       eps: float) -> Optional[float]:
    """Число узлов, нужное для достижения точности `eps` (ответ на RQ5).

    Логарифмическая интерполяция между соседними точками кривой. Если
    точность достигнута уже на минимальном n, возвращается это n. Если не
    достигнута нигде -- None (в отчёте: «не достигнуто при n <= max»).
    """
    import math
    pairs = [(n, e) for n, e in zip(ns, errs)
             if e is not None and not math.isnan(e)]
    if not pairs:
        return None
    if pairs[0][1] <= eps:
        return float(pairs[0][0])
    for (n0, e0), (n1, e1) in zip(pairs, pairs[1:]):
        if e1 <= eps < e0:
            if e0 <= 0 or e1 <= 0:
                return float(n1)
            w = (math.log(e0) - math.log(eps)) / (math.log(e0) - math.log(e1))
            return math.exp(math.log(n0) + w * (math.log(n1) - math.log(n0)))
    return None


def fmt(x: Optional[float], width: int = 9) -> str:
    """Единое форматирование чисел в таблицах."""
    import math
    if x is None:
        return "—".rjust(width)
    if isinstance(x, float) and math.isnan(x):
        return "nan".rjust(width)
    return f"{x:.2e}".rjust(width)
