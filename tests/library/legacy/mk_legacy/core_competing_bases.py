#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Конкурентные structured-basis параметризации edge-functions.

Библиотечный код. Реализует проектное решение
в ответ на замечание внешнего рецензента.

------------------------------------------------------------------------------
ЗАМЕЧАНИЕ РЕЦЕНЗЕНТА (дословно)
------------------------------------------------------------------------------
> «если я уже знаю, что цель гармоническая, почему мне вообще нужны минимальные
> сплайны, а не непосредственно Fourier/sine parametrization? Текущие
> эксперименты хорошо отвечают на вопрос "что делает matched spline space
> относительно polynomial spline space", но значительно хуже отвечают на вопрос
> "зачем именно эта parametrization среди существующих structured bases".»

Реализованы три конкурента из ландшафта KAN-вариантов
(docs/implementation-notes.md §2): Fourier (KAF/FKAN), синусоидальная
(SineKAN), Чебышёва (Chebyshev-KAN).

------------------------------------------------------------------------------
СОДЕРЖАТЕЛЬНОЕ РАЗЛИЧИЕ, КОТОРОЕ НЕЛЬЗЯ ИГНОРИРОВАТЬ ПРИ СРАВНЕНИИ
------------------------------------------------------------------------------
**Носитель.** У минимальных сплайнов носитель ЛОКАЛЬНЫЙ: supp ω_j ⊂
[x_j, x_{j+3}], на каждом интервале ненулевы ровно 3 функции. У Fourier,
Sine и Chebyshev носитель ГЛОБАЛЬНЫЙ: каждая базисная функция влияет на весь
отрезок.

Это НЕ дефект сравнения, а содержательное различие с проверяемыми
следствиями, которые скрипты экспериментов обязан учитывать, а не сравнивать слепо:

  1. **Локальность возмущений.** Изменение одного коэффициента у сплайнов
     меняет функцию на трёх интервалах, у глобальных базисов — везде.
     Следствие: разная обусловленность задачи и разная скорость обучения.
  2. **Класс представимых функций.** Глобальные гладкие базисы плохо
     приближают локальные особенности (изломы, погранслои) — и наоборот,
     локальные базисы платят за глобальную гладкость.
  3. **Стоимость.** У сплайнов стоимость на точку НЕ зависит от числа
     базисных функций (всегда 3 слагаемых), у глобальных базисов растёт
     линейно с их числом. При равном БЮДЖЕТЕ ПАРАМЕТРОВ это даёт разную
     стоимость ПРОХОДА — измеряется отдельно (E3).
  4. **Экстраполяция/клиппинг.** Сплайны определены только на [a,b] (A6,
     клиппинг), Chebyshev вне [-1,1] растёт экспоненциально, Fourier
     периодичен. Поведение вне отрезка различается качественно.

Поэтому корректная постановка вопроса — не «кто точнее вообще», а «при каком
типе структуры цели и каком бюджете что выигрывает».

------------------------------------------------------------------------------
УСЛОВИЯ СРАВНЕНИЯ (те же, что для остальных параметризаций)
------------------------------------------------------------------------------
Интерфейс намеренно совпадает с `MinimalSplineKAN`, чтобы применялся тот же
харнесс `training.py` без изменений: иначе различие протоколов добавилось бы к
различию параметризаций (A7).

  * одинаковые seed, оптимизатор, расписание шага, число эпох, данные;
  * остаточный член silu присутствует симметрично, флагом;
  * бюджет параметров уравнивается подбором числа базисных функций:
    n_basis = n + 2 (см. `equalize_budget`);
  * инициализация в том же масштабе, что у сплайнов (docs/implementation-notes.md), с
    поправкой на отсутствие разбиения единицы — см. `reset_parameters`.

Отклонение, фиксируемое явно: у глобальных базисов НЕТ разбиения единицы,
поэтому обоснование переноса σ_c («при c_j ≡ C имеем g ≡ C») к ним НЕ
применимо. Инициализация приведена к сопоставимой ДИСПЕРСИИ edge-function
делением на sqrt(n_basis) — иначе при равном σ_c глобальные базисы стартовали
бы с функции в sqrt(n_basis) раз большей амплитуды. Это тот же урок, что в
дефекте D-12-5: уравнивать надо наблюдаемое состояние, а не служебное число.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["FourierEdgeBasis", "SineEdgeBasis", "ChebyshevEdgeBasis",
           "StructuredKANLayer", "StructuredKAN", "equalize_budget",
           "BASIS_KINDS"]

BASIS_KINDS = ("fourier", "sine", "chebyshev")


def equalize_budget(n: int, kind: str) -> int:
    """Число базисных функций конкурента при равном бюджете со сплайнами.

    У минимально-сплайновой параметризации на ребро приходится n + 2
    коэффициента (n — число сеточных интервалов). Конкуренты получают ровно
    столько же обучаемых коэффициентов на ребро.

    Для 'fourier' число ГАРМОНИК равно (n+2)//2, поскольку каждая гармоника
    даёт ДВА коэффициента (sin и cos). При нечётном n+2 добавляется свободный
    член, чтобы бюджет совпал точно.
    """
    if kind not in BASIS_KINDS:
        raise ValueError(f"kind must be one of {BASIS_KINDS}, got {kind!r}")
    return n + 2


class _EdgeBasis(nn.Module):
    """Общая часть глобальных базисов: клиппинг с логированием (A6/TP-12)."""

    def __init__(self, n_basis: int, a: float, b: float, dtype: torch.dtype):
        super().__init__()
        self.n_basis = int(n_basis)
        self.a, self.b, self.dtype = float(a), float(b), dtype
        self.register_buffer("_clip_count", torch.zeros((), dtype=torch.float64))
        self.register_buffer("_total_count", torch.zeros((), dtype=torch.float64))

    def _clip(self, t: Tensor) -> Tensor:
        # Логирование безусловное — тот же вывод, что в дефекте D-12-4:
        # доля клиппинга есть условие интерпретируемости, а не диагностика.
        with torch.no_grad():
            self._clip_count += ((t < self.a) | (t > self.b)).sum().to(torch.float64)
            self._total_count += torch.tensor(float(t.numel()), dtype=torch.float64)
        return t.clamp(min=self.a, max=self.b)

    def _unit(self, t: Tensor) -> Tensor:
        """Привести к [-1, 1] (внутренняя нормированная переменная)."""
        return 2.0 * (self._clip(t) - self.a) / (self.b - self.a) - 1.0

    def clip_fraction(self) -> float:
        tot = float(self._total_count)
        return float(self._clip_count) / tot if tot > 0 else 0.0

    def reset_clip_stats(self) -> None:
        self._clip_count.zero_()
        self._total_count.zero_()

    def extra_repr(self) -> str:
        return f"n_basis={self.n_basis}, [{self.a:g},{self.b:g}]"


class FourierEdgeBasis(_EdgeBasis):
    """Фурье-базис: {1, sin(kπs), cos(kπs)} в нормированной переменной s ∈ [-1,1].

    В духе KAF (arXiv:2502.06018) и FKAN (arXiv:2409.09323): набор гармоник с
    обучаемыми коэффициентами (docs/implementation-notes.md §2).

    Носитель ГЛОБАЛЬНЫЙ. Частоты фиксированы (кратны π) — это соответствует
    цитируемым работам, где обучаются амплитуды, а не частоты. Сравнение с
    обучаемой частотой относится к задаче 1 (`shape_estimation.py`), а не сюда.
    """

    def __init__(self, n_basis: int, a: float = -1.0, b: float = 1.0,
                 dtype: torch.dtype = torch.float64):
        super().__init__(n_basis, a, b, dtype)
        self.n_harm = self.n_basis // 2
        self.has_const = (self.n_basis % 2 == 1)

    def forward(self, t: Tensor) -> Tensor:
        s = self._unit(t)
        k = torch.arange(1, self.n_harm + 1, dtype=s.dtype,
                         device=s.device) * torch.pi
        arg = s.unsqueeze(-1) * k
        cols = [torch.sin(arg), torch.cos(arg)]
        if self.has_const:
            cols.insert(0, torch.ones_like(s).unsqueeze(-1))
        return torch.cat(cols, dim=-1)


class SineEdgeBasis(_EdgeBasis):
    """Синусоидальный базис: {sin(kπ(s+1)/2)}, k = 1..n_basis.

    В духе SineKAN (arXiv:2407.04149): только синусы, без косинусов
    (docs/implementation-notes.md §2). Носитель ГЛОБАЛЬНЫЙ.
    """

    def forward(self, t: Tensor) -> Tensor:
        s = self._unit(t)
        k = torch.arange(1, self.n_basis + 1, dtype=s.dtype, device=s.device)
        return torch.sin(0.5 * torch.pi * k * (s.unsqueeze(-1) + 1.0))


class ChebyshevEdgeBasis(_EdgeBasis):
    """Полиномы Чебышёва T_0..T_{n_basis-1} в нормированной переменной.

    В духе Chebyshev-KAN (arXiv:2405.07200), docs/implementation-notes.md §2.
    Вычисление — устойчивой трёхчленной рекуррентностью
    T_{k+1} = 2 s T_k − T_{k−1} (не через cos(k·arccos s), которая теряет
    точность у концов отрезка). Носитель ГЛОБАЛЬНЫЙ.
    """

    def forward(self, t: Tensor) -> Tensor:
        s = self._unit(t)
        out = [torch.ones_like(s)]
        if self.n_basis > 1:
            out.append(s)
        for _ in range(2, self.n_basis):
            out.append(2.0 * s * out[-1] - out[-2])
        return torch.stack(out[: self.n_basis], dim=-1)


def _make_basis(kind: str, n_basis: int, a: float, b: float,
                dtype: torch.dtype) -> _EdgeBasis:
    if kind == "fourier":
        return FourierEdgeBasis(n_basis, a, b, dtype)
    if kind == "sine":
        return SineEdgeBasis(n_basis, a, b, dtype)
    if kind == "chebyshev":
        return ChebyshevEdgeBasis(n_basis, a, b, dtype)
    raise ValueError(f"kind must be one of {BASIS_KINDS}, got {kind!r}")


class StructuredKANLayer(nn.Module):
    """KAN-слой на глобальном structured-базисе (Fourier / Sine / Chebyshev).

    g_{q,p}(t) = Σ_i c_{q,p,i} B_i(t) + w^b_{q,p} silu(t)

    Форма коэффициентов и семантика флагов совпадают с
    `MinimalSplineKANLayer`, поэтому харнесс применяется без изменений.
    """

    def __init__(self, n_in: int, n_out: int, kind: str, n_basis: int,
                 a: float = -1.0, b: float = 1.0, use_base: bool = False,
                 sigma_c: float = 0.1, dtype: torch.dtype = torch.float64,
                 basis: Optional[_EdgeBasis] = None):
        super().__init__()
        self.n_in, self.n_out, self.kind = int(n_in), int(n_out), kind
        self.use_base = bool(use_base)
        self.sigma_c = float(sigma_c)
        self.a, self.b = float(a), float(b)
        self.basis = basis if basis is not None else _make_basis(
            kind, n_basis, a, b, dtype)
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
        """Инициализация, приведённая к сопоставимой ДИСПЕРСИИ edge-function.

        У глобальных базисов нет разбиения единицы, поэтому при c ~ N(0,σ²)
        амплитуда g растёт как σ·sqrt(n_basis). Деление на sqrt(n_basis)
        уравнивает НАБЛЮДАЕМОЕ начальное состояние со сплайнами — тот же
        принцип, что в решении (уравнивать функцию, а не число).
        Отклонение зафиксировано в шапке модуля.
        """
        with torch.no_grad():
            self.coef.normal_(0.0, self.sigma_c / (self.basis.n_basis ** 0.5),
                              generator=generator)
            if self.use_base:
                bound = (6.0 / (self.n_in + self.n_out)) ** 0.5
                self.w_base.uniform_(-bound, bound, generator=generator)

    def forward(self, z: Tensor) -> Tensor:
        B = self.basis(z)
        out = torch.einsum("...pi,qpi->...q", B, self.coef)
        if self.use_base:
            zc = z.clamp(min=self.a, max=self.b)
            out = out + torch.einsum("...p,qp->...q", self.base_fun(zc), self.w_base)
        return out

    def edge_functions(self, t: Tensor) -> Tensor:
        """Значения всех edge-functions на сетке точек (для E6)."""
        out = torch.einsum("ti,qpi->tqp", self.basis(t), self.coef)
        if self.use_base:
            tc = t.clamp(min=self.a, max=self.b)
            out = out + self.base_fun(tc)[:, None, None] * self.w_base[None, :, :]
        return out

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class _StructuredCfgShim:
    """Адаптер под интерфейс BasisConfig для общего харнесса `training.py`."""

    def __init__(self, kind: str, n_basis: int, a: float, b: float,
                 dtype: torch.dtype):
        self.family = kind
        self.n_basis, self.a, self.b, self.dtype = n_basis, a, b, dtype

    def describe(self) -> str:
        return (f"structured {self.family}: n_basis={self.n_basis} "
                f"[{self.a:g},{self.b:g}] (носитель ГЛОБАЛЬНЫЙ)")


class StructuredKAN(nn.Module):
    """Многослойная KAN на глобальном structured-базисе.

    Интерфейс совпадает с `MinimalSplineKAN` (`forward`, `reset_parameters`,
    `n_trainable`, `clip_fractions`, `reset_clip_stats`, `cfg.describe`),
    поэтому `training.train_model` применяется без изменений.

    Пример равного бюджета со сплайнами при n = 10:
        StructuredKAN([1,1], 'fourier', n_basis=equalize_budget(10,'fourier'))
        -> 12 коэффициентов на ребро, столько же, сколько n + 2.
    """

    def __init__(self, widths: Sequence[int], kind: str, n_basis: int,
                 a: float = -1.0, b: float = 1.0, use_base: bool = False,
                 sigma_c: float = 0.1, dtype: torch.dtype = torch.float64,
                 share_basis: bool = True):
        super().__init__()
        widths = list(widths)
        if len(widths) < 2:
            raise ValueError(f"widths must have >= 2 entries, got {widths}")
        self.widths, self.kind = widths, kind
        self.share_basis = bool(share_basis)
        shared = _make_basis(kind, n_basis, a, b, dtype) if share_basis else None
        self.layers = nn.ModuleList([
            StructuredKANLayer(widths[i], widths[i + 1], kind, n_basis, a, b,
                               use_base=use_base, sigma_c=sigma_c, dtype=dtype,
                               basis=shared)
            for i in range(len(widths) - 1)
        ])
        self.cfg = _StructuredCfgShim(kind, n_basis, a, b, dtype)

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
        """Число коэффициентов базиса (для уравнивания бюджета)."""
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

    def layer_edge_functions(self, layer: int, t: Tensor) -> Tensor:
        return self.layers[layer].edge_functions(t)

    def extra_repr(self) -> str:
        return (f"widths={self.widths}, kind={self.kind}, "
                f"n_basis={self.cfg.n_basis}, params={self.n_trainable()}")
