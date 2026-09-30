#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Общая инфраструктура экспериментов E8-E10.

Наследует протокол блока E0-E2 (`common.py`): нормировка целей на
||f||_inf = 1, порог машинной точности при отношениях (A10),
float64, отрезок [-1,1].

Добавляет то, чего в раунде 1 не было:

  * make_target      -- цели с ПРОИЗВОЛЬНЫМ параметром формы (нужно для E8:
                        gamma* пробегает значения, которых нет в src/targets.py);
  * design_of        -- матрица плана для ЛЮБОЙ параметризации, включая
                        конкурентов (Fourier/Sine/Chebyshev) и кубический
                        ориентир: единая точка входа для потолков E0-типа;
  * split_fit_val    -- разделение выборки на подгонку/валидацию, чтобы выбор
                        параметра формы в E8 НЕ использовал тестовые данные;
  * tolerance_window -- окно допуска раунда 1, к которому прикладывается
                        точность оценки (главный критерий практичности E8).
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from minimal_spline_basis import BasisConfig, MinimalSplineBasis   # noqa: E402
from baseline_kan import BSplineBasis                              # noqa: E402
from competing_bases import (BASIS_KINDS, ChebyshevEdgeBasis,       # noqa: E402
                            FourierEdgeBasis, SineEdgeBasis)
from gate import run_gate                                          # noqa: E402

__all__ = ["EPS_FLOOR", "A", "B", "TargetSpec", "make_target", "design_of",
           "lsq_ceiling", "split_fit_val", "fit_val_error", "safe_ratio",
           "tolerance_window", "predicted_gain", "fmt", "COMPETITORS",
           "spline_labels", "log_open", "log"]

torch.set_default_dtype(torch.float64)

EPS_FLOOR: float = 1e-13
A, B = -1.0, 1.0


# ==========================================================================
#  Цели с произвольным параметром формы
# ==========================================================================

@dataclass
class TargetSpec:
    """Одномерная цель на [-1,1], нормированная на ||f||_inf = 1.

    Поля:
      name       : метка;
      fn         : нормированная функция u -> f(u);
      true_shape : истинный параметр формы (gamma либо kappa), None если его нет;
      family     : семейство, которому цель согласована ('T'|'H'|'B'|None);
      scale      : множитель нормировки (для прослеживаемости).
    """
    name: str
    fn: Callable[[Tensor], Tensor]
    true_shape: Optional[float]
    family: Optional[str]
    scale: float

    def __call__(self, u: Tensor) -> Tensor:
        return self.fn(u)


def _normalize(raw: Callable[[Tensor], Tensor], n_probe: int = 20001
               ) -> Tuple[Callable[[Tensor], Tensor], float]:
    """Разделить функцию на ||f||_inf, оценённую на плотной сетке."""
    u = torch.linspace(A, B, n_probe)
    scale = float(raw(u).abs().max())
    if not (scale > 0):
        raise ValueError("нулевая амплитуда: нормировка невозможна")
    return (lambda t: raw(t) / scale), scale


def make_target(kind: str, shape: Optional[float] = None,
                name: Optional[str] = None) -> TargetSpec:
    """Построить нормированную цель.

    Аргумент `shape` — параметр ПО ПЕРЕМЕННОЙ u (не по x): в E8 сравнение
    идёт с параметром базиса, который тоже задан в u, поэтому пересчёта
    GAMMA_X/2 (как в src/targets.py) здесь нет — это устраняет источник
    путаницы, отмеченный библиотечный код (src/) в раунде 1.

    Виды:
      'sin'        : sin(gamma u)                        -> family 'T'
      'trig_full'  : 0.7 sin + 0.4 cos + 0.2             -> family 'T'
      'sinh'       : sh(kappa u)                         -> family 'H'
      'hyp_full'   : 0.6 sh + 0.5 ch - 0.3               -> family 'H'
      'poly'       : 1 + 0.5u - 0.8u^2                   -> family 'B'
      'two_freq'   : sin(g u) + 0.6 sin(2.7 g u)         -> нет истинного
      'mixed'      : 0.4u^2 + sin(g u) + 0.3 sh(k u)     -> нет истинного
      'runge'      : 1/(1+25u^2)                         -> нет истинного
      'fourier_k'  : sin(k pi u)  (НА сетке частот Fourier)
      'fourier_mix': sin(2 pi u) + 0.5 cos(3 pi u)
      'layer'      : exp(-c(u+1))       -- погранслой (локальная особенность)
      'peak'       : exp(-50(u-0.3)^2)  -- локальный пик
      'kink'       : |u - 0.2|          -- излом
    """
    g = shape
    if kind == "sin":
        raw, fam = (lambda u: torch.sin(g * u)), "T"
    elif kind == "trig_full":
        raw = lambda u: 0.7 * torch.sin(g * u) + 0.4 * torch.cos(g * u) + 0.2
        fam = "T"
    elif kind == "sinh":
        raw, fam = (lambda u: torch.sinh(g * u)), "H"
    elif kind == "hyp_full":
        raw = lambda u: 0.6 * torch.sinh(g * u) + 0.5 * torch.cosh(g * u) - 0.3
        fam = "H"
    elif kind == "poly":
        raw, fam, g = (lambda u: 1.0 + 0.5 * u - 0.8 * u * u), "B", None
    elif kind == "two_freq":
        # ВАЖНО: базовая частота захватывается ДО обнуления g, иначе лямбда
        # получит None (ленивое замыкание).
        _g0 = float(shape if shape is not None else 4.0)
        raw = (lambda u: torch.sin(_g0 * u) + 0.6 * torch.sin(2.7 * _g0 * u))
        fam, g = None, None
    elif kind == "mixed":
        raw = (lambda u: 0.4 * u * u + torch.sin(4.0 * u)
               + 0.3 * torch.sinh(3.0 * u))
        fam, g = None, None
    elif kind == "runge":
        raw, fam, g = (lambda u: 1.0 / (1.0 + 25.0 * u * u)), None, None
    elif kind == "fourier_k":
        raw, fam = (lambda u: torch.sin(shape * math.pi * u)), "T"
        g = shape * math.pi          # для T это тоже точная частота
    elif kind == "fourier_mix":
        raw = (lambda u: torch.sin(2 * math.pi * u)
               + 0.5 * torch.cos(3 * math.pi * u))
        fam, g = None, None
    elif kind == "layer":
        c = shape if shape is not None else 8.0
        raw, fam, g = (lambda u: torch.exp(-c * (u + 1.0))), None, None
    elif kind == "peak":
        raw, fam, g = (lambda u: torch.exp(-50.0 * (u - 0.3) ** 2)), None, None
    elif kind == "kink":
        raw, fam, g = (lambda u: (u - 0.2).abs()), None, None
    elif kind == "kink_shift":
        # Излом НЕ на узле сетки при чётном n: проверка, что результат
        # категории (D) не является следствием попадания излома в узел.
        raw, fam, g = (lambda u: (u + 0.55).abs()), None, None
    elif kind == "halfwave":
        # Полуволна: непрерывна, но производная разрывна (C^0, не C^1).
        raw, fam, g = (lambda u: torch.clamp(torch.sin(4.0 * u), min=0.0)), None, None
    elif kind == "step_smooth":
        # Аналитическая, но с большой производной: пограничный случай между
        # гладкими целями категории (C) и негладкими категории (D).
        raw, fam, g = (lambda u: torch.tanh(30.0 * u)), None, None
    else:
        raise ValueError(f"неизвестный вид цели: {kind!r}")

    fn, scale = _normalize(raw)
    return TargetSpec(name or (f"{kind}" if shape is None else f"{kind}({shape:g})"),
                      fn, g, fam, scale)


# ==========================================================================
#  Единая матрица плана для всех параметризаций
# ==========================================================================

COMPETITORS: Tuple[str, ...] = BASIS_KINDS          # fourier, sine, chebyshev


def spline_labels() -> List[Tuple[str, str, dict]]:
    """Минимально-сплайновые варианты, используемые в E9."""
    return [("B", "B", {}),
            ("T(g=4)", "T", {"gamma": 4.0}),
            ("H(k=3)", "H", {"p": 3.0, "q": 3.0})]


def design_of(label: str, n: int, **kw) -> Tuple[Callable[[Tensor], Tensor], int, bool]:
    """Матрица плана параметризации по метке.

    Возвращает (design, n_basis, ok), где `ok` — прошла ли конфигурация gate
    (A3, решение: применяется одинаково ко ВСЕМ вариантам).

    Бюджет уравнен: у всех параметризаций n_basis = n + 2.
    """
    n_basis = n + 2
    if label in COMPETITORS:
        cls = {"fourier": FourierEdgeBasis, "sine": SineEdgeBasis,
               "chebyshev": ChebyshevEdgeBasis}[label]
        bas = cls(n_basis, A, B, torch.float64)
        return (lambda t: bas(t)), n_basis, True
    if label == "cubic":
        # G + k = n + 2 при k = 3  =>  G = n - 1.
        bas = BSplineBasis(grid_size=n - 1, order=3, a=A, b=B)
        return (lambda t: bas(t)), bas.n_basis, True
    # минимально-сплайновые
    cfg = kw.pop("cfg", None)
    if cfg is None:
        fam = kw.pop("family")
        cfg = BasisConfig(fam, n, a=A, b=B, **kw)
    ok = bool(run_gate(cfg).ok)
    bas = MinimalSplineBasis(cfg)
    return (lambda t: bas.basis(t)), n + 2, ok


@dataclass
class CeilOut:
    """Потолок точности параметризации при исключённой оптимизации."""
    label: str
    n: int
    n_basis: int
    rmse: float
    linf: float
    cond: float
    ok: bool = True


def lsq_ceiling(design: Callable[[Tensor], Tensor],
                f: Callable[[Tensor], Tensor],
                label: str, n: int, n_basis: int,
                n_fit: int = 4001, n_eval: int = 20011,
                ok: bool = True) -> CeilOut:
    """Прямое НК на одном ребре: потолок базиса (логика, расширение E0).

    Ошибка считается на сетке, НЕ совпадающей с fit-сеткой.
    """
    with torch.no_grad():
        t_fit = torch.linspace(A, B, n_fit)
        M = design(t_fit)
        y = f(t_fit)
        c = torch.linalg.lstsq(M, y.unsqueeze(-1), driver="gelsd").solution.squeeze(-1)
        try:
            cond = float(torch.linalg.cond(M))
        except Exception:
            cond = float("inf")
        t_ev = torch.linspace(A, B, n_eval)
        r = (design(t_ev) @ c) - f(t_ev)
        return CeilOut(label, n, n_basis, float(torch.sqrt((r ** 2).mean())),
                       float(r.abs().max()), cond, ok)


# ==========================================================================
#  E8: разделение выборок (выбор параметра НЕ по тесту)
# ==========================================================================

def split_fit_val(f: Callable[[Tensor], Tensor], n_fit: int = 600,
                  n_val: int = 600, n_test: int = 20011,
                  seed: int = 20240201
                  ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Три НЕЗАВИСИМЫЕ выборки: подгонка, валидация, тест.

    Выбор параметра формы в E8 обязан опираться ТОЛЬКО на валидационную
    выборку. Иначе тестовые числа теряют смысл (предупреждение в докстроке
    `two_stage_estimate`).
    """
    gen = torch.Generator().manual_seed(seed)
    u_fit = A + (B - A) * torch.rand(n_fit, generator=gen)
    u_val = A + (B - A) * torch.rand(n_val, generator=gen)
    u_te = torch.linspace(A, B, n_test)
    return u_fit, f(u_fit), u_val, f(u_val), u_te, f(u_te)


def fit_val_error(design: Callable[[Tensor], Tensor],
                  u_fit: Tensor, y_fit: Tensor,
                  u_val: Tensor, y_val: Tensor,
                  u_te: Tensor, y_te: Tensor) -> Tuple[float, float]:
    """Обучить коэффициенты на подгонке, вернуть (ошибка вал., ошибка теста).

    Коэффициенты — прямым НК (исключает оптимизацию, как в E0). Это делает
    ответ на (Q1) свойством БАЗИСА и данных, а не оптимизатора.
    """
    with torch.no_grad():
        c = torch.linalg.lstsq(design(u_fit), y_fit.unsqueeze(-1),
                               driver="gelsd").solution.squeeze(-1)
        e_val = float(torch.sqrt((((design(u_val) @ c) - y_val) ** 2).mean()))
        e_te = float(torch.sqrt((((design(u_te) @ c) - y_te) ** 2).mean()))
    return e_val, e_te


# ==========================================================================
#  Окно допуска раунда 1 -- критерий практичности оценки
# ==========================================================================

# Из [внутр. документ] (окно по gamma) и [внутр. документ] (допуск):
# отклонение -> наблюдавшийся выигрыш над полиномиальным базлайном.
tolerance_window: Tuple[Tuple[float, str], ...] = (
    (0.00, "точное согласование: воспроизведение до численной точности"),
    (0.01, "~50x"),
    (0.05, "~10x"),
    (0.15, "~3x"),
    (0.35, "~1.2x"),
    (0.60, "G < 1: хуже базлайна"),
)


def predicted_gain(rel_dev: float) -> str:
    """Прогноз по окну допуска раунда 1 для данного относительного отклонения."""
    best = tolerance_window[0][1]
    for thr, lab in tolerance_window:
        if rel_dev >= thr:
            best = lab
    return best


# ==========================================================================
#  Утилиты
# ==========================================================================

def safe_ratio(num: float, den: float, floor: float = EPS_FLOOR) -> Optional[float]:
    """Отношение ошибок либо None, если знаменатель на машинном полу (A10).

    ОТЛИЧИЕ ОТ РАУНДА 1: там значение ниже порога ЗАМЕНЯЛОСЬ на порог, из-за
    чего отношение всё равно печаталось (и таблица 4 сообщала 2.3e10 при
    знаменателе 1e-15 — рецензент указал на противоречие с собственным
    правилом протокола). Здесь отношение НЕ ВЫЧИСЛЯЕТСЯ: возвращается None,
    и в таблицу идёт «—» со сноской, а рядом приводятся ДВЕ абсолютные
    величины.
    """
    if math.isnan(num) or math.isnan(den):
        return None
    if den < floor:
        return None
    return num / den


def fmt(x: Optional[float], width: int = 9) -> str:
    if x is None:
        return "—".rjust(width)
    if isinstance(x, float) and math.isnan(x):
        return "nan".rjust(width)
    return f"{x:.2e}".rjust(width)


_LOG: List[str] = []


def log_open(path: str, title: str) -> None:
    _LOG.clear()
    _LOG.append(path)
    log("=" * 78)
    log(title)
    log("=" * 78)
    import platform
    log(f"torch={torch.__version__} python={platform.python_version()} "
        f"dtype=float64 отрезок=[{A},{B}] порог отношений={EPS_FLOOR:g}")
    log("")


def log(line: str = "") -> None:
    print(line, flush=True)
    if _LOG:
        with open(_LOG[0], "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
