#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Многослойная минимально-сплайновая KAN-сеть.

Библиотечный код. Реализует D8 (docs/implementation-notes.md):

    Phi = Phi_{L-1} o Phi_{L-2} o ... o Phi_0,

где каждый Phi_l — минимально-сплайновый KAN-слой (D7, `kan_layer.py`).

------------------------------------------------------------------------------
проектное решение: ГЛУБИНА КАК СОДЕРЖАТЕЛЬНЫЙ ФАКТОР, А НЕ ТЕХНИЧЕСКАЯ ДЕТАЛЬ
------------------------------------------------------------------------------
Эксперт предметной области установил (docs/implementation-notes.md,
D07-3, `major`): тождественная функция t НЕ лежит ни в span{1,sin gt,cos gt},
ни в span{1,sh pt,ch qt}, тогда как для phi^B она лежит в порождающем
пространстве ТОЧНО. Во внутренних слоях KAN функции на рёбрах часто должны
быть близки к тождественным (проброс переменной через слой), поэтому при
L >= 2 единственное априорное преимущество неполиномиальной параметризации
систематически смещено В ПОЛЬЗУ БАЗЛАЙНА.

Решение проектное решение: это не дефект, а содержательный механизм, который
статья обязана исследовать. Отсюда:
  * профиль ширин и глубина — ЯВНЫЕ параметры эксперимента;
  * режим L = 1 (при d = 1 — чистая сплайновая аппроксимация) сохраняется
    как контрольный (P-1 docs/implementation-notes.md);
  * эксперимент E5b варьирует L при прочих равных.

Реализация обязана делать глубину легко варьируемой и НЕ содержать
предположений, привязанных к L = 1.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn
from torch import Tensor

from minimal_kan.core.init_schemes import InitConfig
from minimal_kan.core.kan_layer import BasisSpec, MinimalSplineKANLayer
from minimal_kan.core.minimal_spline_basis import BasisConfig, MinimalSplineBasis

__all__ = ["MinimalSplineKAN"]


class MinimalSplineKAN(nn.Module):
    """Минимально-сплайновая KAN-сеть (D8).

    Аргументы:
      widths      : профиль ширин (N_0, N_1, ..., N_L); N_0 = d, N_L = 1.
                    Число слоёв L = len(widths) - 1.
      cfg         : конфигурация базиса. Допускаются три формы:
                    * один `BasisConfig` -- ОБЩАЯ для всех слоёв и рёбер
                      (решение D-1 docs/implementation-notes.md, поведение по умолчанию);
                    * последовательность из L конфигураций -- своя на каждый
                      СЛОЙ (ранее вне библиотеки: `HeteroDepthNet` в E12);
                    * список из L наборов -- своя порождающая на каждом
                      РЕБРЕ каждого слоя.
                    Сетка и отрезок остаются общими во всех случаях.
      use_base    : остаточный член w_b*silu, симметрично для всех вариантов
                    порождающей; флаг служит для абляции.
      sigma_c     : СКО инициализации сплайновых коэффициентов (docs/implementation-notes.md).
      init        : схема инициализации (`InitConfig`, решение).
                    'coef' -- исходная схема контракта §5 (по умолчанию);
                    'function' -- общая начальная функция g_0 для всех G.
                    Обе схемы применяются ОДИНАКОВО ко всем семействам;
                    выбор схемы по выгодности для гипотезы ЗАПРЕЩЁН (E4b
                    прогоняет обе и сравнивает выводы).
      share_basis : переиспользовать один экземпляр базиса во всех слоях.
                    Допустимо, т.к. [a,b], X и phi общие; экономит
                    предвычисление кэша. При этом статистика клиппинга
                    агрегируется по слоям (см. `clip_fractions`).
                    При разных конфигурациях по слоям разделение кэша
                    невозможно и флаг игнорируется.

    Постусловие Q7/TP-10: число обучаемых параметров при use_base=False равно
    sum_l N_{l+1} N_l (n+2) и НЕ зависит от cfg.family — структурная гарантия
    сопоставимости бюджета между вариантами порождающей (A7).

    Пример:
        cfg = BasisConfig('T', n=20, gamma=5.0)
        model = MinimalSplineKAN([2, 3, 1], cfg)
        y = model(torch.rand(64, 2, dtype=torch.float64) * 2 - 1)
    """

    def __init__(self,
                 widths: Sequence[int],
                 cfg: Union[BasisSpec, Sequence[BasisSpec]],
                 use_base: bool = False,
                 sigma_c: float = 0.1,
                 share_basis: bool = True,
                 init: Optional[InitConfig] = None):
        super().__init__()
        widths = list(widths)
        if len(widths) < 2:
            raise ValueError(f"widths must have >= 2 entries, got {widths}")
        if any(int(w) < 1 for w in widths):
            raise ValueError(f"all widths must be >= 1, got {widths}")

        n_layers = len(widths) - 1
        # Один BasisConfig -> однородная сеть (прежнее поведение без изменений).
        # Последовательность длины L -> своя спецификация на каждый слой.
        if isinstance(cfg, BasisConfig):
            per_layer: List[BasisSpec] = [cfg] * n_layers
            self.homogeneous = True
        else:
            per_layer = list(cfg)
            if len(per_layer) != n_layers:
                raise ValueError(
                    f"expected {n_layers} configurations (one per layer), "
                    f"got {len(per_layer)}")
            self.homogeneous = all(
                isinstance(s, BasisConfig) and s is per_layer[0] for s in per_layer)

        self.widths = widths
        self.cfgs = per_layer
        # Внешний код (training.py) читает model.cfg.family / model.cfg.describe():
        # сохраняется конфигурация первого ребра первого слоя.
        first = per_layer[0]
        self.cfg = first if isinstance(first, BasisConfig) else list(first)[0]
        self.use_base = bool(use_base)
        self.share_basis = bool(share_basis) and self.homogeneous
        self.init = init

        shared = MinimalSplineBasis(self.cfg) if self.share_basis else None
        self.layers = nn.ModuleList([
            MinimalSplineKANLayer(widths[i], widths[i + 1], per_layer[i],
                                  use_base=use_base, sigma_c=sigma_c,
                                  basis=shared, init=init)
            for i in range(n_layers)
        ])

    # ------------------------------------------------------------------
    @property
    def depth(self) -> int:
        """Число слоёв L (фактор эксперимента E5b, решение)."""
        return len(self.layers)

    def forward(self, x: Tensor) -> Tensor:
        """Прямой проход сети.

        Вход : x -- тензор формы (..., N_0).
        Выход: тензор формы (..., N_L).
        """
        for lay in self.layers:
            x = lay(x)
        return x

    def reset_parameters(self, generator: Optional[torch.Generator] = None) -> None:
        """Переинициализация всех слоёв единой схемой (A7, docs/implementation-notes.md)."""
        for lay in self.layers:
            lay.reset_parameters(generator)

    # ------------------------------------------------------------------
    def n_trainable(self) -> int:
        """Число обучаемых параметров сети (Q7/TP-10)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def n_spline_coefficients(self) -> int:
        """Число сплайновых коэффициентов (без базовых весов).

        Это «размер представления» в смысле §4 docs/implementation-notes.md,
        по которому уравнивается сравнение в экспериментах E2/E3.
        """
        return sum(lay.coef.numel() for lay in self.layers)

    def clip_fractions(self) -> Dict[str, float]:
        """Доли клиппированных входов (A6/TP-12).

        При share_basis=True базис общий для всех слоёв, поэтому статистика
        агрегирована и возвращается под ключом 'shared'. Это отражено ЯВНО,
        чтобы отчёт не приписывал агрегат отдельному слою.

        Значимая доля клиппинга означает насыщение (режим отказа F6) и
        обязывает пометить результат конфигурации как потенциально искажённый.

        При разных порождающих по рёбрам величина слоя есть агрегат по его
        базисам (см. `MinimalSplineKANLayer.clip_fraction`).
        """
        if self.share_basis:
            return {"shared": self.layers[0].clip_fraction()}
        return {f"layer{i}": lay.clip_fraction() for i, lay in enumerate(self.layers)}

    def reset_clip_stats(self) -> None:
        """Обнулить счётчики клиппинга (перед новым запуском)."""
        seen = set()
        for lay in self.layers:
            for bs in lay.bases:
                if id(bs) not in seen:
                    bs.reset_clip_stats()
                    seen.add(id(bs))

    # ------------------------------------------------------------------
    def layer_edge_functions(self, layer: int, t: Tensor) -> Tensor:
        """Обученные edge-functions одного слоя (для эксперимента E6, RQ10).

        Вход : layer -- индекс слоя; t -- тензор (T,) точек рабочего отрезка.
        Выход: тензор (T, N_out, N_in): [i, q, p] = g_{layer,q,p}(t_i).

        Замечание (R-A2 docs/implementation-notes.md): если обученные внутренние функции
        систематически выходят за [a,b], клиппинг перестаёт быть техническим
        приёмом и становится содержательным ограничением класса представимых
        функций. Диагностика — через `clip_fractions` вместе с этим методом.
        """
        return self.layers[layer].edge_functions(t)

    def extra_repr(self) -> str:
        desc = (self.cfg.describe() if self.homogeneous
                else "; ".join(f"L{i}[{lay.describe_edges()}]"
                               for i, lay in enumerate(self.layers)))
        return (f"widths={self.widths}, L={self.depth}, {desc}, "
                f"use_base={self.use_base}, params={self.n_trainable()}")
