#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Контролируемый набор модельных целевых функций.

Библиотечный код. Реализует §5 docs/implementation-notes.md («Формализация
согласования и структура модельных задач») и определение D11.

------------------------------------------------------------------------------
ПРИНЦИП ПОСТРОЕНИЯ
------------------------------------------------------------------------------
Каждая задача строится так, чтобы для неё было ЯВНО ВЫПИСАНО композиционное
представление и ЗАРАНЕЕ ИЗВЕСТНО, с каким вариантом порождающей G она
согласована (D11). Тогда сравнение образует матрицу
«класс целевой функции x вариант базиса», в которой:
    диагональ      -- согласованные пары            (проверка гипотезы H);
    вне диагонали  -- намеренные рассогласования    (проверка H^-).

Это ограничение области применимости D11 (замечание D-2 docs/implementation-notes.md):
для произвольной f проверить структурное согласование в общем случае нельзя,
поэтому используются ТОЛЬКО задачи с известной аналитической структурой.

------------------------------------------------------------------------------
ТРИ УРОВНЯ СОГЛАСОВАНИЯ (`match` в метаданных)
------------------------------------------------------------------------------
  'exact'   -- все одномерные компоненты лежат в V_phi ТОЧНО (D11);
  'approx'  -- компоненты того же типа, но параметр формы НЕ совпадает
               (P-3 docs/implementation-notes.md: точное равенство gamma частоте цели --
               максимально благоприятный, но искусственный режим, поэтому
               режим приближённого согласования обязателен);
  'none'    -- намеренное рассогласование.

------------------------------------------------------------------------------
ВАЖНОЕ ОГРАНИЧЕНИЕ, СВЯЗАННОЕ С D07-3 / проектное решение
------------------------------------------------------------------------------
Тождественная функция t НЕ лежит в неполиномиальных порождающих
пространствах. Поэтому для КОМПОЗИЦИОННЫХ задач (L >= 2) «структурное
согласование» согласовано лишь по внешним компонентам: внутренние рёбра
вынуждены реализовывать почти тождественный проброс, который неполиномиальный
базис точно не представляет. Это отражено в поле `note` соответствующих задач
и является предметом эксперимента E5b, а не скрытым допущением.

Все функции определены на [0,1]^d (постановка), рабочий отрезок edge-function
[-1,1] получается масштабированием во входном слое (A6).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch
from torch import Tensor

__all__ = ["TargetFunction", "TARGETS", "get_target", "list_targets",
           "targets_by_structure"]


@dataclass(frozen=True)
class TargetFunction:
    """Модельная целевая функция с известной аналитической структурой.

    Поля:
      name        : уникальный идентификатор;
      d           : размерность входа;
      fn          : отображение (..., d) -> (...,);
      formula     : формула в текстовом виде (для таблиц статьи);
      structure   : 'polynomial'|'harmonic'|'exponential'|'mixed'|
                    'additive'|'separable'|'compositional';
      matched     : словарь {family: level}, level in {'exact','approx','none'},
                    задающий согласование с вариантами порождающей;
      shape_hint  : «правильные» параметры формы для согласованных семейств
                    (например {'T': gamma_цели, 'H': kappa_цели}). Нужны, чтобы
                    диагональ матрицы строилась ВОСПРОИЗВОДИМО, а не подбором;
      note        : существенные оговорки (в т.ч. по D07-3/проектное решение).
    """

    name: str
    d: int
    fn: Callable[[Tensor], Tensor]
    formula: str
    structure: str
    matched: Dict[str, str] = field(default_factory=dict)
    shape_hint: Dict[str, float] = field(default_factory=dict)
    note: str = ""

    def __call__(self, x: Tensor) -> Tensor:
        """Значение целевой функции.

        Вход : x -- тензор формы (..., d) со значениями из [0,1]^d.
        Выход: тензор формы (...).
        """
        if x.shape[-1] != self.d:
            raise ValueError(f"{self.name}: expected input (..., {self.d}), "
                             f"got {tuple(x.shape)}")
        return self.fn(x)

    def match_level(self, family: str) -> str:
        """Уровень согласования с вариантом порождающей ('exact'|'approx'|'none')."""
        return self.matched.get(family, "none")

    def describe(self) -> str:
        m = ", ".join(f"{k}:{v}" for k, v in sorted(self.matched.items()))
        return f"{self.name} [d={self.d}, {self.structure}] {self.formula}  ({m})"


# ==========================================================================
#  Опорные значения параметров формы
# ==========================================================================
# Значения выбраны так, чтобы попадать в рабочий диапазон gamma*h <= 3.0
# (docs/implementation-notes.md §6) при типичных n. Например, при n = 20 на
# [-1,1] имеем h = 0.1, поэтому gamma <= 30.
#
# --------------------------------------------------------------------------
# СОПРЯЖЕНИЕ ОБЛАСТЕЙ (источник ошибки, выявлен прогоном E0)
# --------------------------------------------------------------------------
# Цель задана на [0,1]^d, edge-function работает на [-1,1] после
# масштабирования u = 2x - 1 (A6). Согласованный параметр формы зависит
# от того, В КАКОЙ переменной записана цель:
#
#   Гармонические цели записаны через x:
#       sin(GAMMA_X * x) = sin( (GAMMA_X/2) * u + GAMMA_X/2 ),
#     т.е. частота по u ВДВОЕ МЕНЬШЕ  ->  gamma_matched = GAMMA_X / 2.
#     Сдвиг фазы допустим: span{1, sin(g u), cos(g u)} инвариантно к
#     сдвигу аргумента, поэтому сдвинутая гармоника той же частоты
#     остаётся в V_phi.
#
#   Экспоненциальные цели записаны сразу через u (симметрично относительно
#   нуля, что естественно для sh/ch):
#       sh(KAPPA_X * u)  ->  kappa_matched = KAPPA_X  (БЕЗ деления на 2).
#
# Проверено прямым прогоном E0 (n=10, прямое НК, без обучения):
#     цель sin(8x):  gamma=4.00 -> rmse 1.1e-15 ;  gamma=8.00 -> 7.6e-03
#     цель sh(3u) :  kappa=3.00 -> rmse 3.6e-15 ;  kappa=1.50 -> 3.2e-03
# Т.е. точное согласование подтверждается машинной точностью, а ошибка в
# множителе 2 дала бы 3 порядка потери и тихо исказила бы всю диагональ
# матрицы «цель x базис» (выдав согласованный случай за рассогласованный).
# Соответствие shape_hint целям обязано проверяться валидационные тесты (tests/) как часть
# валидации (предложенный тест: для каждой цели с match='exact' прямое
# НК при shape_hint обязано давать ошибку уровня машинной точности).
GAMMA_X: float = 8.0        # частота гармонических целей ПО ПЕРЕМЕННОЙ x
KAPPA_X: float = 3.0        # показатель экспоненциальных целей ПО u = 2x-1

GAMMA_BASIS: float = GAMMA_X / 2.0   # согласованное gamma для T (цель в x -> деление на 2)
KAPPA_BASIS: float = KAPPA_X         # согласованное kappa для H (цель уже в u)


def _u(x: Tensor) -> Tensor:
    """Масштабирование [0,1] -> [-1,1] (согласовано с A6)."""
    return 2.0 * x - 1.0


# ==========================================================================
#  Одномерные задачи
# ==========================================================================

def _poly(x: Tensor) -> Tensor:
    u = _u(x[..., 0])
    return 1.0 + 0.5 * u - 0.8 * u * u


def _harmonic(x: Tensor) -> Tensor:
    return torch.sin(GAMMA_X * x[..., 0])


def _harmonic_shifted(x: Tensor) -> Tensor:
    return 0.7 * torch.sin(GAMMA_X * x[..., 0]) + 0.4 * torch.cos(GAMMA_X * x[..., 0]) + 0.2


def _harmonic_detuned(x: Tensor) -> Tensor:
    # Частота отличается от базисной в 1.35 раза -- режим ПРИБЛИЖЁННОГО
    # согласования (P-3 docs/implementation-notes.md).
    return torch.sin(1.35 * GAMMA_X * x[..., 0])


def _harmonic_two_freq(x: Tensor) -> Tensor:
    # Две несоизмеримые с базисом гармоники: точное согласование невозможно
    # ни при каком одном gamma -- проверка H^-.
    xx = x[..., 0]
    return torch.sin(GAMMA_X * xx) + 0.6 * torch.sin(2.7 * GAMMA_X * xx)


def _exponential(x: Tensor) -> Tensor:
    return torch.sinh(KAPPA_X * _u(x[..., 0]))


def _exponential_ch(x: Tensor) -> Tensor:
    u = _u(x[..., 0])
    return 0.6 * torch.sinh(KAPPA_X * u) + 0.5 * torch.cosh(KAPPA_X * u) - 0.3


def _mixed(x: Tensor) -> Tensor:
    # Полином + гармоника + экспонента: НИ ОДНО из трёх пространств не
    # содержит эту функцию точно (реалистичный режим, проверка H^-).
    xx = x[..., 0]
    u = _u(xx)
    return 0.4 * u * u + torch.sin(GAMMA_X * xx) + 0.3 * torch.sinh(KAPPA_X * u)


def _runge(x: Tensor) -> Tensor:
    # Классическая «трудная» функция вне всех трёх пространств; контроль того,
    # что различия между базисами не универсальны.
    u = _u(x[..., 0])
    return 1.0 / (1.0 + 25.0 * u * u)


# ==========================================================================
#  Многомерные задачи
# ==========================================================================

def _additive_harmonic(x: Tensor) -> Tensor:
    """f(x1,x2) = sin(g x1) + cos(g x2): чисто АДДИТИВНАЯ структура.

    Представима ОДНИМ слоем KAN точно: каждое ребро реализует одну гармонику,
    лежащую в V_phi для T_{g/2}. Это самый благоприятный многомерный случай
    для проверки H и НЕ требует внутреннего проброса тождества (D07-3).
    """
    return torch.sin(GAMMA_X * x[..., 0]) + torch.cos(GAMMA_X * x[..., 1])


def _additive_mixed(x: Tensor) -> Tensor:
    """Аддитивная, но компоненты из РАЗНЫХ пространств.

    Ни одно единое G не согласовано со всеми компонентами: проверка того,
    что выигрыш требует согласования КАЖДОЙ компоненты.
    """
    return torch.sin(GAMMA_X * x[..., 0]) + torch.sinh(KAPPA_X * _u(x[..., 1]))


def _additive_poly(x: Tensor) -> Tensor:
    u1, u2 = _u(x[..., 0]), _u(x[..., 1])
    return u1 * u1 - 0.7 * u2 * u2 + 0.4 * u1


def _separable_harmonic(x: Tensor) -> Tensor:
    """f = sin(g x1) * cos(g x2): СЕПАРАБЕЛЬНАЯ (мультипликативная) структура.

    ВАЖНО: произведение НЕ является суммой одномерных функций, поэтому
    одним слоем KAN точно не представимо. Требуется L >= 2, а значит
    вступает в силу ограничение D07-3 (внутренние рёбра близки к
    тождественным / квадратичным). Классический приём
    ab = ((a+b)^2 - (a-b)^2)/4 требует КВАДРАТА во внешнем слое --
    а квадрат точно лежит в polynomial-пространстве, но не в T/H.
    Это делает задачу структурно НЕВЫГОДНОЙ для неполиномиальных базисов
    во внешнем слое, что и есть предмет E5b.
    """
    return torch.sin(GAMMA_X * x[..., 0]) * torch.cos(GAMMA_X * x[..., 1])


def _separable_exp(x: Tensor) -> Tensor:
    return torch.sinh(KAPPA_X * _u(x[..., 0])) * torch.cosh(KAPPA_X * _u(x[..., 1]))


def _compositional_harmonic(x: Tensor) -> Tensor:
    """f = sin(g * (x1 + x2) / 2): простая композиция.

    Внутренний слой обязан реализовать СУММУ (то есть тождественные рёбра
    с точностью до масштаба), внешний -- гармонику. Внутренняя часть
    неполиномиальным базисом точно не представима (D07-3): прямая проверка
    предсказания.
    """
    return torch.sin(GAMMA_X * 0.5 * (x[..., 0] + x[..., 1]))


def _compositional_exp(x: Tensor) -> Tensor:
    return torch.sinh(KAPPA_X * 0.5 * (_u(x[..., 0]) + _u(x[..., 1])))


def _additive_4d(x: Tensor) -> Tensor:
    """Аддитивная задача большей размерности (d = 4), все компоненты гармонические."""
    return (torch.sin(GAMMA_X * x[..., 0]) + torch.cos(GAMMA_X * x[..., 1])
            + torch.sin(GAMMA_X * x[..., 2]) + torch.cos(GAMMA_X * x[..., 3]))


# ==========================================================================
#  Реестр
# ==========================================================================

_T = TargetFunction

TARGETS: Dict[str, TargetFunction] = {t.name: t for t in [
    # ---------------- одномерные, диагональ ----------------
    _T("poly1d", 1, _poly, "1 + 0.5u - 0.8u^2,  u = 2x-1", "polynomial",
       matched={"B": "exact", "T": "none", "H": "none"},
       note="Точно лежит в span{1,u,u^2}. Контроль: базлайн не должен "
            "проигрывать на своей территории."),

    _T("harm1d", 1, _harmonic, f"sin({GAMMA_X:g}x)", "harmonic",
       matched={"B": "none", "T": "exact", "H": "none"},
       shape_hint={"T": GAMMA_BASIS},
       note="Лежит в span{1,sin(gu),cos(gu)} при g = GAMMA_X/2 (сдвиг фазы "
            "допустим: пространство инвариантно к сдвигу аргумента)."),

    _T("harm1d_full", 1, _harmonic_shifted,
       f"0.7sin({GAMMA_X:g}x) + 0.4cos({GAMMA_X:g}x) + 0.2", "harmonic",
       matched={"B": "none", "T": "exact", "H": "none"},
       shape_hint={"T": GAMMA_BASIS},
       note="Использует все три компоненты порождающей: наиболее прямая "
            "проверка утверждения о точной представимости V_phi (§2 problem.md)."),

    _T("exp1d", 1, _exponential, f"sh({KAPPA_X:g}u),  u = 2x-1", "exponential",
       matched={"B": "none", "T": "none", "H": "exact"},
       shape_hint={"H": KAPPA_BASIS},
       note="Лежит в span{1,sh(ku),ch(ku)} при k = KAPPA_X/2. Требует "
            "shift=True (W-2)."),

    _T("exp1d_full", 1, _exponential_ch,
       f"0.6sh({KAPPA_X:g}u) + 0.5ch({KAPPA_X:g}u) - 0.3", "exponential",
       matched={"B": "none", "T": "none", "H": "exact"},
       shape_hint={"H": KAPPA_BASIS},
       note="Все три компоненты гиперболической порождающей."),

    # ---------------- одномерные, рассогласование ----------------
    _T("harm1d_detuned", 1, _harmonic_detuned, f"sin({1.35*GAMMA_X:g}x)", "harmonic",
       matched={"B": "none", "T": "approx", "H": "none"},
       shape_hint={"T": GAMMA_BASIS},
       note="Частота цели в 1.35 раза выше базисной: ПРИБЛИЖЁННОЕ "
            "согласование (P-3). Отвечает на вопрос, требуется ли точное "
            "попадание в частоту или достаточно близости."),

    _T("harm1d_two_freq", 1, _harmonic_two_freq,
       f"sin({GAMMA_X:g}x) + 0.6sin({2.7*GAMMA_X:g}x)", "harmonic",
       matched={"B": "none", "T": "approx", "H": "none"},
       shape_hint={"T": GAMMA_BASIS},
       note="Две несоизмеримые гармоники: точное согласование невозможно ни "
            "при каком одном gamma. Проверка H^-."),

    _T("mixed1d", 1, _mixed,
       f"0.4u^2 + sin({GAMMA_X:g}x) + 0.3sh({KAPPA_X:g}u)", "mixed",
       matched={"B": "none", "T": "none", "H": "none"},
       shape_hint={"T": GAMMA_BASIS, "H": KAPPA_BASIS},
       note="Реалистичный режим: НИ ОДНО из трёх пространств не содержит "
            "функцию точно. Ключевая проверка H^-."),

    _T("runge1d", 1, _runge, "1/(1+25u^2),  u = 2x-1", "mixed",
       matched={"B": "none", "T": "none", "H": "none"},
       note="Вне всех трёх пространств; контроль неуниверсальности эффекта."),

    # ---------------- многомерные аддитивные ----------------
    _T("add2d_harm", 2, _additive_harmonic,
       f"sin({GAMMA_X:g}x1) + cos({GAMMA_X:g}x2)", "additive",
       matched={"B": "none", "T": "exact", "H": "none"},
       shape_hint={"T": GAMMA_BASIS},
       note="Точно представима ОДНИМ слоем: внутренний проброс тождества не "
            "требуется, ограничение D07-3 не действует. Наиболее "
            "благоприятный многомерный случай для H."),

    _T("add2d_poly", 2, _additive_poly, "u1^2 - 0.7u2^2 + 0.4u1", "additive",
       matched={"B": "exact", "T": "none", "H": "none"},
       note="Аддитивный аналог poly1d; контроль территории базлайна."),

    _T("add2d_mixed", 2, _additive_mixed,
       f"sin({GAMMA_X:g}x1) + sh({KAPPA_X:g}u2)", "additive",
       matched={"B": "none", "T": "none", "H": "none"},
       shape_hint={"T": GAMMA_BASIS, "H": KAPPA_BASIS},
       note="Компоненты из РАЗНЫХ пространств: единого согласованного G не "
            "существует. Проверяет, требуется ли согласование каждой компоненты."),

    _T("add4d_harm", 4, _additive_4d,
       f"sum_i sin/cos({GAMMA_X:g}x_i), i=1..4", "additive",
       matched={"B": "none", "T": "exact", "H": "none"},
       shape_hint={"T": GAMMA_BASIS},
       note="Проверка сохранения эффекта при росте d при той же структуре."),

    # ---------------- многомерные сепарабельные ----------------
    _T("sep2d_harm", 2, _separable_harmonic,
       f"sin({GAMMA_X:g}x1) * cos({GAMMA_X:g}x2)", "separable",
       matched={"B": "none", "T": "approx", "H": "none"},
       shape_hint={"T": GAMMA_BASIS},
       note="Произведение не представимо одним слоем; требуется L>=2, где "
            "внешнее ребро близко к КВАДРАТУ (лежит в polynomial-пространстве, "
            "но не в T/H). Структурно невыгодна неполиномиальным базисам -- "
            "предмет E5b, D-S7."),

    _T("sep2d_exp", 2, _separable_exp,
       f"sh({KAPPA_X:g}u1) * ch({KAPPA_X:g}u2)", "separable",
       matched={"B": "none", "T": "none", "H": "approx"},
       shape_hint={"H": KAPPA_BASIS},
       note="Та же оговорка, что и sep2d_harm."),

    # ---------------- композиционные ----------------
    _T("comp2d_harm", 2, _compositional_harmonic,
       f"sin({GAMMA_X:g}(x1+x2)/2)", "compositional",
       matched={"B": "none", "T": "approx", "H": "none"},
       shape_hint={"T": GAMMA_BASIS},
       note="Внутренний слой обязан реализовать СУММУ (тождественные рёбра), "
            "что неполиномиальный базис точно не представляет (D07-3). "
            "Прямая проверка предсказания D-S7 об ослаблении выигрыша."),

    _T("comp2d_exp", 2, _compositional_exp,
       f"sh({KAPPA_X:g}(u1+u2)/2)", "compositional",
       matched={"B": "none", "T": "none", "H": "approx"},
       shape_hint={"H": KAPPA_BASIS},
       note="Гиперболический аналог comp2d_harm."),
]}


def get_target(name: str) -> TargetFunction:
    """Получить целевую функцию по имени."""
    if name not in TARGETS:
        raise KeyError(f"unknown target {name!r}; available: {sorted(TARGETS)}")
    return TARGETS[name]


def list_targets(structure: Optional[str] = None,
                 d: Optional[int] = None) -> List[TargetFunction]:
    """Список целей с фильтрацией по структуре и размерности."""
    out = list(TARGETS.values())
    if structure is not None:
        out = [t for t in out if t.structure == structure]
    if d is not None:
        out = [t for t in out if t.d == d]
    return out


def targets_by_structure() -> Dict[str, List[str]]:
    """Группировка имён целей по типу структуры (для таблиц статьи)."""
    groups: Dict[str, List[str]] = {}
    for t in TARGETS.values():
        groups.setdefault(t.structure, []).append(t.name)
    return {k: sorted(v) for k, v in sorted(groups.items())}


if __name__ == "__main__":
    print("Реестр модельных целевых функций (papers/new-kan1)\n")
    for st, names in targets_by_structure().items():
        print(f"[{st}]")
        for nm in names:
            print("   ", TARGETS[nm].describe())
        print()
    print(f"Опорные параметры: GAMMA_X={GAMMA_X}, KAPPA_X={KAPPA_X}; "
          f"согласованные параметры формы: gamma={GAMMA_BASIS}, kappa={KAPPA_BASIS}")
