#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Общая инфраструктура блока E3/E4/E4b/E7.

Здесь собрано то, что обязано быть ОДИНАКОВЫМ во всех прогонах блока:
нормировка амплитуды цели, порог машинной точности при отношениях
ошибок (A10), единая конфигурация обучения (A7) и замер времени.

ВАЖНО: этот модуль НЕ входит в `src/` и не меняет валидированный код.
Всё, что он делает, — оборачивает уже провалидированные объекты.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple


import torch  # noqa: E402
from torch import Tensor  # noqa: E402

from minimal_kan.core.gate import run_gate  # noqa: E402
from minimal_kan.core.init_schemes import InitConfig  # noqa: E402
from minimal_kan.core.kan_model import MinimalSplineKAN  # noqa: E402
from minimal_kan.core.lsq_fit import lsq_fit_edge  # noqa: E402
from minimal_kan.core.minimal_spline_basis import BasisConfig, runtime_checks  # noqa: E402
from minimal_kan.core.targets import TARGETS, TargetFunction, get_target  # noqa: E402
from minimal_kan.core.training import (TrainConfig, environment_info, make_dataset,  # noqa: E402
                      train_model)

__all__ = ["EPS_FLOOR", "normalize_target", "amplitude", "safe_ratio",
           "median_iqr", "timeit", "machine_info", "Tee", "GAMMA_BASIS",
           "KAPPA_BASIS", "default_train_cfg", "e0_ceiling", "edge_target"]

# ---------------------------------------------------------------------------
# A10: порог машинной точности при отношениях ошибок.
# Урок родственной работы (E1, Round 21): без порога отношение G = E_B/E_T
# считается по знаменателям ~8e-14 и даёт бессмысленные величины.
# ---------------------------------------------------------------------------
EPS_FLOOR: float = 1e-13

GAMMA_BASIS: float = 4.0    # согласованное gamma для harm1d (= GAMMA_X/2)
KAPPA_BASIS: float = 3.0    # согласованное kappa для exp1d


# ===========================================================================
#  проектное решение: нормировка амплитуды цели
# ===========================================================================

def amplitude(t: TargetFunction, n_grid: int = 201) -> float:
    """sup|f| на плотной сетке рабочей области [0,1]^d.

    Для d >= 3 сетка прореживается, иначе тензорное произведение взрывается;
    оценка остаётся консервативной (sup по подмножеству <= истинного sup),
    что для целей нормировки достаточно.
    """
    if t.d == 1:
        X = torch.linspace(0, 1, n_grid, dtype=torch.float64).unsqueeze(-1)
    else:
        m = {2: 41, 3: 17, 4: 13}.get(t.d, 9)
        g = torch.linspace(0, 1, m, dtype=torch.float64)
        X = torch.cartesian_prod(*[g] * t.d)
    return float(t(X).abs().max())


def normalize_target(t: TargetFunction, target_amp: float = 1.0
                     ) -> TargetFunction:
    """Привести цель к заданной амплитуде sup|f| = target_amp.

    Законность: V_phi линейно, поэтому f in V_phi <=> c*f in V_phi.
    Масштабирование НЕ меняет структурного согласования цели с базисом,
    но убирает систематическую связь «структура цели <-> амплитуда»
    (экспоненциальные цели по построению имеют sup|f| ~ 10..100).

    Возвращается НОВЫЙ объект TargetFunction (dataclass frozen), исходный
    реестр `TARGETS` не мутируется.
    """
    a0 = amplitude(t)
    if a0 <= 0:
        raise ValueError(f"{t.name}: нулевая амплитуда, нормировка невозможна")
    s = float(target_amp) / a0
    base_fn = t.fn
    return replace(t,
                   name=f"{t.name}@A{target_amp:g}",
                   fn=lambda x, _f=base_fn, _s=s: _s * _f(x),
                   formula=f"{s:.6g} * [{t.formula}]",
                   note=(t.note + f" | D-S14: нормирована, sup|f|={target_amp:g} "
                                  f"(исходная {a0:.4f}, множитель {s:.6g})"))


def edge_target(t: TargetFunction) -> Callable[[Tensor], Tensor]:
    """Одномерная цель как функция точки рабочего отрезка [-1,1] (для E0).

    Согласовано с `training.make_dataset`: вход edge-function u = 2x - 1,
    поэтому здесь выполняется обратное преобразование x = (u+1)/2.
    """
    if t.d != 1:
        raise ValueError(f"{t.name}: E0 применим только к d=1 (см. lsq_fit.py)")
    return lambda u, _t=t: _t(((u + 1.0) * 0.5).unsqueeze(-1))


# ===========================================================================
#  Отношения ошибок и статистика
# ===========================================================================

def safe_ratio(num: float, den: float, floor: float = EPS_FLOOR
               ) -> Tuple[float, bool]:
    """Отношение ошибок с порогом машинной точности (A10).

    Возвращает (значение, floored), где floored=True означает, что
    знаменатель упёрся в пол и отношение НЕ следует интерпретировать
    количественно — только как «оба на уровне машинной точности».
    """
    import math
    if not (math.isfinite(num) and math.isfinite(den)):
        return float("nan"), True
    floored = den < floor
    return num / max(den, floor), floored


def median_iqr(xs: Sequence[float]) -> Tuple[float, float]:
    """Медиана и межквартильный размах (устойчиво к выбросам таймингов)."""
    v = sorted(float(x) for x in xs)
    if len(v) == 1:
        return v[0], 0.0
    med = statistics.median(v)
    mid = len(v) // 2
    lo = statistics.median(v[:mid])
    hi = statistics.median(v[mid + (len(v) % 2):]) if len(v) > 1 else med
    return med, hi - lo


# ===========================================================================
#  Замер времени
# ===========================================================================

def timeit(fn: Callable[[], None], repeats: int = 7, warmup: int = 3
           ) -> Tuple[float, float]:
    """Медиана и IQR времени выполнения (секунды).

    Прогрев обязателен: первые вызовы включают аллокацию буферов и
    диспетчеризацию ядер, что искажает сравнение семейств.
    """
    for _ in range(warmup):
        fn()
    ts: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return median_iqr(ts)


def machine_info() -> Dict[str, str]:
    """Характеристики машины и окружения (обязательны в отчёте о таймингах)."""
    info = dict(environment_info())
    info.update({
        "machine": platform.machine(),
        "processor": platform.processor() or "arm64",
        "cpu_count": str(os.cpu_count()),
        "torch_threads": str(torch.get_num_threads()),
    })
    return info


# ===========================================================================
#  Единый протокол обучения (A7)
# ===========================================================================

def default_train_cfg(**kw) -> TrainConfig:
    """Протокол обучения блока: ЕДИН для всех сравниваемых вариантов.

    Значения совпадают с умолчаниями `TrainConfig`; функция существует, чтобы
    любое отклонение было видно в одном месте и применялось ко всем
    семействам сразу (запрет подбора гиперпараметров под семейство).
    """
    base = dict(epochs=2000, optimizer="adam", lr=1e-2, batch_size=None,
                n_train=1000, n_test=2000, data_seed=20240101,
                init_seed=1, dtype=torch.float64, log_every=0)
    base.update(kw)
    return TrainConfig(**base)


def e0_ceiling(cfg: BasisConfig, t: TargetFunction) -> float:
    """Потолок E0: RMSE прямого решения линейной задачи НК на одном ребре.

    Это опорная величина для интерпретации любого результата обучения
: она измеряет аппроксимационную силу базиса при
    ПОЛНОСТЬЮ исключённой оптимизации.
    """
    r = lsq_fit_edge(cfg, edge_target(t))
    return r.rmse if r.gate_ok else float("nan")


class Tee:
    """Дублирование stdout в файл (сырые выводы в `experiments/paper-ml/<E>/raw/`)."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.fh = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def __enter__(self):
        sys.stdout = self
        return self

    def write(self, s):
        self.stdout.write(s)
        self.fh.write(s)

    def flush(self):
        self.stdout.flush()
        self.fh.flush()

    def __exit__(self, *exc):
        sys.stdout = self.stdout
        self.fh.close()
        return False
