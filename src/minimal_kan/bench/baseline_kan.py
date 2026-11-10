#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Внешний ориентир: кубическая B-сплайновая KAN (`efficient-kan`-подобная).

Библиотечный код. Реализует УРОВЕНЬ 2 проектного решения
проектное решение.

------------------------------------------------------------------------------
РОЛЬ ЭТОГО МОДУЛЯ: КАЛИБРОВКА, А НЕ ПРЕДМЕТ СРАВНЕНИЯ
------------------------------------------------------------------------------
Решение вводит ДВУХУРОВНЕВЫЙ базлайн:

  Уровень 1 (ОСНОВНОЙ, внутренний). Квадратичные B-сплайны, получаемые тем же
  кодом при family='B' (`kan_layer.py`). Это единственная конфигурация,
  дающая СТРОГО ОДНОФАКТОРНОЕ сравнение: одинаковы код, сетка, число
  параметров, инициализация, оптимизатор; варьируется ровно порождающее
  пространство. Все утверждения о выигрыше формулируются ОТНОСИТЕЛЬНО НЕГО.

  Уровень 2 (ЭТОТ МОДУЛЬ, внешний ориентир). Кубическая efficient-kan-подобная
  реализация. Её роль — доказать, что наш квадратичный базлайн НЕ ОСЛАБЛЕН:
  он должен быть в той же лиге по точности при равном числе параметров.
  Без этого упрёк «сравнение с ослабленным базлайном» (риск R5
  docs/implementation-notes.md) неотразим.

ПОЧЕМУ ЭТО НЕ ПРЕДМЕТ СРАВНЕНИЯ. Отождествление D10 («B-сплайновый базлайн —
частный случай минимального сплайна») верно только для КВАДРАТИЧНЫХ (m=2)
B-сплайнов, тогда как pykan/efficient-kan используют КУБИЧЕСКИЕ (k=3).
Сравнение с ними различается не одним фактором, а тремя (степень, реализация,
протокол), поэтому оно приводится ОТДЕЛЬНОЙ таблицей и не смешивается с
основным результатом (P-2 docs/implementation-notes.md).

------------------------------------------------------------------------------
ИСТОЧНИК ПАРАМЕТРИЗАЦИИ
------------------------------------------------------------------------------
docs/implementation-notes.md (проверено по первоисточникам):

  Liu et al., arXiv:2404.19756, §2.2, ур. (2.10)-(2.12):
      phi(x) = w_b * silu(x) + w_s * sum_i c_i B_i(x)
  Сетка: G интервалов, порядок k=3, расширенная сетка с k фантомными узлами
  с каждой стороны; число базисных функций G + k.
  Базис: рекурсия Кокса-де Бура, старт с индикатора [t_i <= x < t_{i+1}].

СИММЕТРИЯ УСЛОВИЙ: `update_grid` НЕ реализован — отключён одинаково с
минимально-сплайновой параметризацией; регуляризация не применяется (вне
scope раунда 1).

ОТЛИЧИЕ ОТ ОРИГИНАЛЬНОЙ ИНИЦИАЛИЗАЦИИ (фиксируется явно, docs/implementation-notes.md):
в efficient-kan сплайновые коэффициенты получаются из шума через `curve2coeff`
(наименьшие квадраты по базису). Здесь используется c ~ N(0, sigma_c^2) —
та же схема, что и в минимально-сплайновой реализации. Причина: `curve2coeff`
ставит инициализацию в зависимость от базиса; для КАЛИБРОВОЧНОЙ роли важнее
сопоставимость с уровнем 1, чем побуквенное совпадение с efficient-kan.
Это отклонение обязано быть указано при публикации таблицы уровня 2.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["BSplineBasis", "BSplineKANLayer", "BSplineKAN"]


class BSplineBasis(nn.Module):
    """Классические B-сплайны порядка k на равномерной расширенной сетке.

    Вычисление — рекурсия Кокса-де Бура (как в `efficient-kan`, `b_splines`).

    Аргументы:
      grid_size : число интервалов G;
      order     : порядок сплайна k (3 = кубический, дефолт KAN);
      a, b      : рабочий отрезок;
      dtype     : тип данных (float64 для сопоставимости).

    Число базисных функций: G + k.
    """

    def __init__(self, grid_size: int = 5, order: int = 3,
                 a: float = -1.0, b: float = 1.0,
                 dtype: torch.dtype = torch.float64):
        super().__init__()
        if grid_size < 1:
            raise ValueError(f"grid_size >= 1 required, got {grid_size}")
        if order < 1:
            raise ValueError(f"order >= 1 required, got {order}")
        self.grid_size, self.order = int(grid_size), int(order)
        self.a, self.b, self.dtype = float(a), float(b), dtype

        h = (b - a) / grid_size
        # Расширенная сетка: k фантомных узлов с каждой стороны
        # (efficient-kan: arange(-k, G + k + 1) * h + a).
        t = torch.arange(-self.order, grid_size + self.order + 1,
                         dtype=dtype) * h + a
        self.register_buffer("grid", t)
        self.register_buffer("_clip_count", torch.zeros((), dtype=torch.float64))
        self.register_buffer("_total_count", torch.zeros((), dtype=torch.float64))

    @property
    def n_basis(self) -> int:
        """Число базисных функций G + k (§4 docs/implementation-notes.md)."""
        return self.grid_size + self.order

    def forward(self, x: Tensor) -> Tensor:
        """Значения B-сплайнов.

        Вход : x -- тензор формы (..., n_in).
        Выход: тензор формы (..., n_in, G + k).
        """
        with torch.no_grad():
            outside = ((x < self.a) | (x > self.b)).sum().to(torch.float64)
            self._clip_count += outside
            self._total_count += torch.tensor(float(x.numel()), dtype=torch.float64)
        x = x.clamp(min=self.a, max=self.b)

        g = self.grid                                   # (G + 2k + 1,)
        xu = x.unsqueeze(-1)
        # Порядок 0: индикатор [t_i <= x < t_{i+1}]
        bases = ((xu >= g[:-1]) & (xu < g[1:])).to(x.dtype)
        for k in range(1, self.order + 1):
            left = (xu - g[: -(k + 1)]) / (g[k:-1] - g[: -(k + 1)]) * bases[..., :-1]
            right = (g[k + 1:] - xu) / (g[k + 1:] - g[1:-k]) * bases[..., 1:]
            bases = left + right
        return bases.contiguous()

    def clip_fraction(self) -> float:
        tot = float(self._total_count)
        return float(self._clip_count) / tot if tot > 0 else 0.0

    def reset_clip_stats(self) -> None:
        self._clip_count.zero_()
        self._total_count.zero_()


class BSplineKANLayer(nn.Module):
    """Слой KAN с кубической B-сплайновой параметризацией (внешний ориентир).

        phi_{q,p}(x) = w_b silu(x) + sum_i c_{q,p,i} B_i(x)

    Как и в `kan_layer.py`, общий множитель w_s поглощён коэффициентами c
    (D6, замечание): множество представимых функций не меняется.
    """

    def __init__(self, n_in: int, n_out: int,
                 grid_size: int = 5, order: int = 3,
                 a: float = -1.0, b: float = 1.0,
                 use_base: bool = True, sigma_c: float = 0.1,
                 dtype: torch.dtype = torch.float64,
                 basis: Optional[BSplineBasis] = None):
        super().__init__()
        self.n_in, self.n_out = int(n_in), int(n_out)
        self.use_base = bool(use_base)
        self.sigma_c = float(sigma_c)
        self.basis = basis if basis is not None else BSplineBasis(
            grid_size, order, a, b, dtype)
        self.a, self.b = float(a), float(b)

        self.coef = nn.Parameter(
            torch.empty(self.n_out, self.n_in, self.basis.n_basis, dtype=dtype))
        if use_base:
            self.base_fun = nn.SiLU()
            self.w_base = nn.Parameter(torch.empty(self.n_out, self.n_in, dtype=dtype))
        else:
            self.base_fun = None
            self.register_parameter("w_base", None)
        self.reset_parameters()

    def reset_parameters(self, generator: Optional[torch.Generator] = None) -> None:
        """Инициализация, согласованная с уровнем 1 (см. заголовок модуля)."""
        with torch.no_grad():
            self.coef.normal_(0.0, self.sigma_c, generator=generator)
            if self.use_base:
                bound = (6.0 / (self.n_in + self.n_out)) ** 0.5
                self.w_base.uniform_(-bound, bound, generator=generator)

    def forward(self, z: Tensor) -> Tensor:
        B = self.basis(z)                                # (..., n_in, G+k)
        out = torch.einsum("...pi,qpi->...q", B, self.coef)
        if self.use_base:
            zc = z.clamp(min=self.a, max=self.b)
            out = out + torch.einsum("...p,qp->...q", self.base_fun(zc), self.w_base)
        return out

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class BSplineKAN(nn.Module):
    """Многослойная кубическая B-сплайновая KAN (внешний ориентир уровня 2).

    Интерфейс намеренно совпадает с `MinimalSplineKAN`, чтобы один и тот же
    тренировочный харнесс (`training.py`) применялся без изменений — иначе
    различие протоколов добавилось бы к различию параметризаций.

    ВАЖНО о бюджете параметров: здесь на ребро приходится G + k коэффициентов,
    тогда как у минимально-сплайновой параметризации n + 2. При сравнении
    уровня 2 бюджеты уравниваются подбором G: G + k = n + 2, то есть при k = 3
    берётся G = n - 1. Проверка равенства — обязанность вызывающего кода
    (`n_trainable`).
    """

    def __init__(self, widths: Sequence[int],
                 grid_size: int = 5, order: int = 3,
                 a: float = -1.0, b: float = 1.0,
                 use_base: bool = True, sigma_c: float = 0.1,
                 dtype: torch.dtype = torch.float64,
                 share_basis: bool = True):
        super().__init__()
        widths = list(widths)
        if len(widths) < 2:
            raise ValueError(f"widths must have >= 2 entries, got {widths}")
        self.widths = widths
        self.grid_size, self.order = int(grid_size), int(order)
        self.use_base = bool(use_base)
        self.share_basis = bool(share_basis)

        shared = BSplineBasis(grid_size, order, a, b, dtype) if share_basis else None
        self.layers = nn.ModuleList([
            BSplineKANLayer(widths[i], widths[i + 1], grid_size, order, a, b,
                            use_base=use_base, sigma_c=sigma_c, dtype=dtype,
                            basis=shared)
            for i in range(len(widths) - 1)
        ])
        # Совместимость с логированием training.py (поле cfg.family/describe).
        self.cfg = _BaselineCfgShim(grid_size, order, a, b, dtype)

    @property
    def depth(self) -> int:
        return len(self.layers)

    def forward(self, x: Tensor) -> Tensor:
        for lay in self.layers:
            x = lay(x)
        return x

    def reset_parameters(self, generator: Optional[torch.Generator] = None) -> None:
        for lay in self.layers:
            lay.reset_parameters(generator)

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def n_spline_coefficients(self) -> int:
        return sum(lay.coef.numel() for lay in self.layers)

    def clip_fractions(self) -> Dict[str, float]:
        if self.share_basis:
            return {"shared": self.layers[0].basis.clip_fraction()}
        return {f"layer{i}": lay.basis.clip_fraction()
                for i, lay in enumerate(self.layers)}

    def reset_clip_stats(self) -> None:
        seen = set()
        for lay in self.layers:
            if id(lay.basis) not in seen:
                lay.basis.reset_clip_stats()
                seen.add(id(lay.basis))

    def extra_repr(self) -> str:
        return (f"widths={self.widths}, G={self.grid_size}, k={self.order}, "
                f"use_base={self.use_base}, params={self.n_trainable()}")


class _BaselineCfgShim:
    """Минимальный адаптер под интерфейс BasisConfig для общего харнесса.

    Нужен только для того, чтобы `training.train_model` мог логировать
    внешний ориентир теми же полями, что и основную параметризацию.
    """

    def __init__(self, grid_size: int, order: int, a: float, b: float,
                 dtype: torch.dtype):
        self.family = f"Bspline-k{order}"
        self.grid_size, self.order = grid_size, order
        self.a, self.b, self.dtype = a, b, dtype

    def describe(self) -> str:
        return (f"external baseline: cubic B-spline G={self.grid_size} "
                f"k={self.order} [{self.a:g},{self.b:g}] n_basis="
                f"{self.grid_size + self.order}")
