#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Минимально-сплайновый базис {omega_j} для параметризации edge-functions KAN.

Библиотечный код.
Реализует docs/implementation-notes.md (шаги 0-2, 4) и подчиняется
docs/implementation-notes.md (предупреждения W-1..W-5).

СТАТУС: реализация НЕ подтверждает собственную корректность
(docs/implementation-notes.md, пп. 6, 8). Проверка свойств
TP-1..TP-14 — задача независимых валидационных тестов (независимая валидация).

------------------------------------------------------------------------------
МАТЕМАТИЧЕСКАЯ ОСНОВА (метки формул — монография, Гл.1 §§1.1-1.5)
------------------------------------------------------------------------------

Порождающая вектор-функция  phi(t) = (1, rho(t), sigma(t))^T   (D2, условие
нормировки [phi]_0 == 1 обеспечивает разбиение единицы, A4).

    (order-m-dj)  d_j     = phi_j x phi'_j                    <-- ПРОЧТЕНИЕ D4-bis
    (ajN)         a_j^N   = phi_{j+1} - alpha_{j+1} phi'_{j+1},
                  alpha_{j+1} = (d_{j+2}^T phi_{j+1}) / (d_{j+2}^T phi'_{j+1})

Трёхкусочное представление, ОДНА формула для значения (i=0) и производной (i=1):

    (wj_left)    omega_j^(i)(t) = [d_j^T phi^(i)(t)] / [d_j^T a_j^N],
                                                        t in [x_j,   x_{j+1})
    (wj_center)  omega_j^(i)(t) = [d_j^T phi^(i)(t)] / [d_j^T a_j^N]
                                - [d_j^T a_{j+1}^N]/[d_j^T a_j^N]
                                  * [d_{j+1}^T phi^(i)(t)]/[d_{j+1}^T a_{j+1}^N],
                                                        t in [x_{j+1}, x_{j+2})
    (wj_right)   omega_j^(i)(t) = [d_{j+3}^T phi^(i)(t)] / [d_{j+3}^T a_j^N],
                                                        t in [x_{j+2}, x_{j+3})

W-1 (контракт): буквальная запись канона для d_j содержит ЧЕТЫРЁХаргументный
определитель при векторах из R^3 и нереализуема. Здесь используется
d_j = phi_j x phi'_j; контроль правильности — TP-6 (совпадение с классическими
квадратичными B-сплайнами при family='B').

------------------------------------------------------------------------------
ОРГАНИЗАЦИЯ ВЫЧИСЛЕНИЯ: ПО ИНТЕРВАЛАМ, А НЕ ПО ФУНКЦИЯМ
------------------------------------------------------------------------------

Вычисление организовано по сеточному интервалу k (см. docs/implementation-notes.md,
шаг 1, псевдокод PRECOMPUTE/EVAL_SPARSE): на интервале [x_k, x_{k+1}) отличны
от нуля ровно три функции, каждая своим куском:

    omega_k      -- (wj_left)   при j=k     -> нужен d_k
    omega_{k-1}  -- (wj_center) при j=k-1   -> нужны d_{k-1}, d_k
    omega_{k-2}  -- (wj_right)  при j=k-2   -> нужен d_{k+1}

Это ПРЯМО закрывает замечание D07-4 (docs/implementation-notes.md):
при ветвлении «по j» точка t=b попадала бы в центральную ветвь для j=n-1 и
потребовала бы a_n^N, лежащего вне канонической цепочки J_{-2,n-1}
(в отчёте 07 — KeyError(8)). При организации «по интервалу» индекс интервала
равен clamp(floor((t-a)/h), 0, n-1), поэтому t=b попадает в интервал k=n-1 и
вычисляется как левый предел; величина a_n^N не требуется НИКОГДА.
См. `implementation-notes.md`, раздел «Краевой случай t=b».

------------------------------------------------------------------------------
СТАБИЛИЗАЦИЯ ПЕРЕНОСОМ НАЧАЛА КООРДИНАТ (W-2, W-3)
------------------------------------------------------------------------------

При shift=True все величины интервала k вычисляются в локальной координате
u = t - c_k, c_k = x_k. Пространства span{1,t,t^2}, span{1,sin gt,cos gt},
span{1,sh kt,ch kt} инвариантны относительно сдвига, поэтому базис не меняется.

  W-2: для H_{k,k} сдвиг ОБЯЗАТЕЛЕН (иначе катастрофическое сокращение: при
       k>=20 разбиение единицы даёт nan).
  W-3: для H_{p,q} при p != q пространство НЕ инвариантно, сдвиг ЗАПРЕЩЁН
       (молча даёт другой базис — режим отказа F3).

ВАЖНО: утверждение об инвариантности имеет статус `pending` (Q-04-1,
контракт L-2): доказательство и его аудит — в математической части работы.
Реализация опирается на него как на несущее решение, но контролирует
результат независимыми инвариантами (gate: разбиение единицы, носитель,
воспроизведение порождающей).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

__all__ = [
    "BasisConfig",
    "GeneratingFunction",
    "PolynomialGenerating",
    "TrigonometricGenerating",
    "HyperbolicGenerating",
    "MinimalSplineBasis",
    "make_generating",
    "runtime_checks",
]

# --------------------------------------------------------------------------
# Глобальный переключатель дорогих проверок времени исполнения.
# По умолчанию включён (docs/implementation-notes.md, обязательные assertions).
# Отключается в замерах стоимости (эксперимент E3), чтобы проверки не входили
# в измеряемое время; отключение НЕ меняет численный результат.
# --------------------------------------------------------------------------
_RUNTIME_CHECKS = True

# Fraction of clipped inputs in one call above which a RuntimeWarning is issued (once per basis).
_CLIP_WARN_FRACTION = 0.01
# Largest kappa*h accepted for H_{kappa,kappa} in core (gate rejects from ~5; beyond 6 the error grows
# from 1e-9 to 1e-4 at 10 and nan at 20). minimal_kan.kan2 stays accurate up to kappa*h ~ 100.
_H_MAX_KAPPA_H = 6.0
# |omega| above this is treated like nan/inf by the runtime check (a partition of unity of a usable
# configuration stays O(1); degenerate T at gamma*h = 2*pi*m gives ~1e30 in the stable frame).
_VALUE_MAX = 1e8
# Relative size of the chain denominator d.phi' below which the gate rejects a configuration
# (family T at gamma*h = pi*m to rounding accuracy; see gate.py, criterion Q7).
ALPHA_DEN_REL_MIN = 1e-12


class runtime_checks:
    """Контекстный менеджер включения/отключения runtime-assertions.

    Пример (замер стоимости, E3):
        with runtime_checks(False):
            model(x)
    """

    def __init__(self, enabled: bool):
        self.enabled = bool(enabled)
        self._saved = None

    def __enter__(self):
        global _RUNTIME_CHECKS
        self._saved = _RUNTIME_CHECKS
        _RUNTIME_CHECKS = self.enabled
        return self

    def __exit__(self, *exc):
        global _RUNTIME_CHECKS
        _RUNTIME_CHECKS = self._saved
        return False


def checks_enabled() -> bool:
    """Активны ли runtime-проверки."""
    return _RUNTIME_CHECKS


# ==========================================================================
#  Порождающие вектор-функции (D5)
# ==========================================================================


class GeneratingFunction(nn.Module):
    """Базовый класс порождающей вектор-функции phi = (1, rho, sigma)^T (D2).

    Требования контракта к дифференцируемости (§7, D-1..D-3):
      * выбор семейства — СТРУКТУРНЫЙ (тип класса), а не `if` по значению
        параметров формы s внутри вычисления;
      * параметры формы хранятся как тензоры и участвуют в графе, если
        `trainable=True`; никаких `.detach()`/округлений в цепочке
        s -> d_j -> a_j^N -> omega_j.

    Атрибуты:
      family           : метка семейства ('B', 'T', 'H').
      shift_invariant  : инвариантно ли порождающее ПРОСТРАНСТВО к сдвигу
                         аргумента (определяет легальность стабилизации, W-2/W-3).
    """

    family: str = "?"
    shift_invariant: bool = False

    def phi(self, t: Tensor, deriv: int = 0) -> Tensor:
        """Значение phi^{(deriv)}(t).

        Вход : t      -- тензор произвольной формы (...).
               deriv  -- порядок производной, 0, 1 или 2.
        Выход: тензор формы (..., 3) со столбцами (1, rho, sigma)^{(deriv)}.
        """
        raise NotImplementedError

    def shape_params(self) -> Dict[str, Tensor]:
        """Словарь параметров формы s (для логирования и градиентных проверок)."""
        return {}

    def extra_repr(self) -> str:
        ps = ", ".join(f"{k}={float(v):g}" for k, v in self.shape_params().items())
        return f"family={self.family}" + (f", {ps}" if ps else "")


class PolynomialGenerating(GeneratingFunction):
    """phi^B(t) = (1, t, t^2)^T.  Вронскиан W == 2 (A2).

    Порождает КЛАССИЧЕСКИЕ квадратичные B-сплайны (D10, эталон TP-6).
    Параметров формы нет.
    """

    family = "B"
    shift_invariant = True

    def phi(self, t: Tensor, deriv: int = 0) -> Tensor:
        one = torch.ones_like(t)
        zero = torch.zeros_like(t)
        if deriv == 0:
            return torch.stack([one, t, t * t], dim=-1)
        if deriv == 1:
            return torch.stack([zero, one, 2.0 * t], dim=-1)
        if deriv == 2:
            return torch.stack([zero, zero, 2.0 * one], dim=-1)
        raise ValueError(f"deriv must be 0, 1 or 2, got {deriv}")


class TrigonometricGenerating(GeneratingFunction):
    """phi^T_gamma(t) = (1, sin(gamma t), cos(gamma t))^T.  W == -gamma^3 (A2).

    Параметр формы s = gamma > 0 (частота). Обозначение gamma, а НЕ omega:
    символ omega_j занят базисными функциями (docs/implementation-notes.md, решение по N-2).
    """

    family = "T"
    shift_invariant = True

    def __init__(self, gamma: float, dtype: torch.dtype = torch.float64,
                 trainable: bool = False):
        super().__init__()
        val = torch.as_tensor(float(gamma), dtype=dtype)
        if trainable:
            self.gamma = nn.Parameter(val)
        else:
            self.register_buffer("gamma", val)

    def phi(self, t: Tensor, deriv: int = 0) -> Tensor:
        g = self.gamma.to(dtype=t.dtype, device=t.device)
        gt = g * t
        s, c = torch.sin(gt), torch.cos(gt)
        zero = torch.zeros_like(t)
        if deriv == 0:
            return torch.stack([torch.ones_like(t), s, c], dim=-1)
        if deriv == 1:
            return torch.stack([zero, g * c, -g * s], dim=-1)
        if deriv == 2:
            return torch.stack([zero, -(g ** 2) * s, -(g ** 2) * c], dim=-1)
        raise ValueError(f"deriv must be 0, 1 or 2, got {deriv}")

    def shape_params(self) -> Dict[str, Tensor]:
        return {"gamma": self.gamma}


class HyperbolicGenerating(GeneratingFunction):
    """phi^H_{p,q}(t) = (1, sh(p t), ch(q t))^T,  q >= p > 0.

    W = (qp/2)[(q-p) ch((q+p)t) + (q+p) ch((q-p)t)]  (монография Гл.3 §3).

    Замечание D5.2: при p = q = kappa имеем
        span{1, sh(kappa t), ch(kappa t)} = span{1, e^{kappa t}, e^{-kappa t}}
    — это и есть ЭКСПОНЕНЦИАЛЬНОЕ порождающее пространство в смысле постановки.
    При p != q пространство экспоненциальным НЕ является и НЕ инвариантно к
    сдвигу (W-3): это семейство контроля формы, а не экспоненциальный вариант.
    """

    family = "H"

    def __init__(self, p: float, q: float, dtype: torch.dtype = torch.float64,
                 trainable: bool = False):
        super().__init__()
        vp = torch.as_tensor(float(p), dtype=dtype)
        vq = torch.as_tensor(float(q), dtype=dtype)
        if trainable:
            self.p = nn.Parameter(vp)
            self.q = nn.Parameter(vq)
        else:
            self.register_buffer("p", vp)
            self.register_buffer("q", vq)
        # Инвариантность к сдвигу определяется в момент КОНСТРУИРОВАНИЯ и далее
        # не пересматривается (см. ограничение L-11 в implementation-notes.md).
        self.shift_invariant = bool(float(p) == float(q))

    def phi(self, t: Tensor, deriv: int = 0) -> Tensor:
        p = self.p.to(dtype=t.dtype, device=t.device)
        q = self.q.to(dtype=t.dtype, device=t.device)
        pt, qt = p * t, q * t
        zero = torch.zeros_like(t)
        if deriv == 0:
            return torch.stack([torch.ones_like(t), torch.sinh(pt), torch.cosh(qt)], dim=-1)
        if deriv == 1:
            return torch.stack([zero, p * torch.cosh(pt), q * torch.sinh(qt)], dim=-1)
        if deriv == 2:
            return torch.stack([zero, (p ** 2) * torch.sinh(pt), (q ** 2) * torch.cosh(qt)], dim=-1)
        raise ValueError(f"deriv must be 0, 1 or 2, got {deriv}")

    def shape_params(self) -> Dict[str, Tensor]:
        return {"p": self.p, "q": self.q}


# ==========================================================================
#  Конфигурация базиса
# ==========================================================================


@dataclass(frozen=True)
class BasisConfig:
    """Конфигурация минимально-сплайнового базиса (docs/implementation-notes.md, «Входы»).

    Поля и ограничения — предусловия P1..P4 спецификации.

      family     : 'B' | 'T' | 'H' | 'EP' | 'ET'  -- вариант порождающей G (D5);
                   EP/ET -- модуль generating_exp (ветка grant-kan).
      n          : число сеточных интервалов, n >= 3 (P1). Число базисных
                   функций равно n+2 (D3, следствие 2).
      a, b       : рабочий отрезок, по умолчанию [-1, 1] (A6).
      gamma      : параметр формы для family='T'.
      p, q       : параметры формы для family='H', q >= p > 0.
      shift      : перенос начала координат в узел интервала (W-2/W-3).
      dtype      : ОБЯЗАТЕЛЬНО torch.float64 (P4, W-4).
      eval_mode  : 'dense' | 'sparse' | 'auto'  (шаг 2 спецификации).
      trainable_shape : перевести s в обучаемые параметры. В раунде 1 = False
                   (A8); поле присутствует, т.к. архитектура обязана допускать
                   обучение s (docs/implementation-notes.md).
      strict     : применять предусловие P3 (связь family/shift). Отключение
                   допускается ТОЛЬКО для тестов TP-9a/TP-9b, где сравнение
                   shift=True/False и есть предмет проверки.
    """

    family: str
    n: int
    a: float = -1.0
    b: float = 1.0
    gamma: Optional[float] = None
    p: Optional[float] = None
    q: Optional[float] = None
    shift: bool = True
    dtype: torch.dtype = torch.float64
    eval_mode: str = "auto"
    trainable_shape: bool = False
    strict: bool = True
    # EP = (1, e^{l1 t}, e^{l2 t}); ET = (1, e^{-mu t}cos gamma t, e^{-mu t}sin gamma t)
    # (module generating_exp; grant-kan branch, paper M families).
    l1: Optional[float] = None
    l2: Optional[float] = None
    mu: Optional[float] = None

    # ---- предусловия ----------------------------------------------------
    def __post_init__(self):
        if self.family not in ("B", "T", "H", "EP", "ET"):
            raise ValueError(f"family must be 'B'|'T'|'H'|'EP'|'ET', got {self.family!r}")
        if int(self.n) < 3:
            raise ValueError(f"P1 violated: n >= 3 required, got n={self.n}")
        if not (self.a < self.b):
            raise ValueError(f"P1 violated: a < b required, got a={self.a}, b={self.b}")
        if self.dtype is not torch.float64:
            raise ValueError(
                "the basis must be computed in float64 (dtype=torch.float64); "
                "the accuracy thresholds of the gate are unreachable in float32."
            )
        if self.eval_mode not in ("dense", "sparse", "auto"):
            raise ValueError(f"eval_mode must be 'dense'|'sparse'|'auto', got {self.eval_mode!r}")

        if self.family in ("EP", "ET"):
            self._check_exp_family()
        elif self.family == "T":
            if self.gamma is None or not (self.gamma > 0):
                raise ValueError("family='T' requires gamma > 0")
            if self.p is not None or self.q is not None:
                raise ValueError("family='T' does not take p/q")
        elif self.family == "H":
            if self.p is None or self.q is None:
                raise ValueError("family='H' requires p and q")
            if not (self.q >= self.p > 0):
                raise ValueError(f"P2 violated: q >= p > 0 required, got p={self.p}, q={self.q}")
            if self.gamma is not None:
                raise ValueError("family='H' does not take gamma")
        else:  # 'B'
            if self.gamma is not None or self.p is not None or self.q is not None:
                raise ValueError("family='B' has no shape parameters")
        if self.family in ("B", "T", "H") and any(
                v is not None for v in (self.l1, self.l2, self.mu)):
            raise ValueError(f"family={self.family!r} does not take l1/l2/mu")

        # P3: связь семейства и стабилизации сдвигом (W-2, W-3).
        if self.strict and self.family == "H":
            same = (self.p == self.q)
            if same and not self.shift:
                raise ValueError(
                    "P3/W-2 violated: H_{k,k} requires shift=True. "
                    "Without the shift the construction suffers catastrophic "
                    "cancellation (nan for k>=20)."
                )
            if (not same) and self.shift:
                raise ValueError(
                    "P3/W-3 violated: H_{p,q} with p != q must use shift=False. "
                    "span{1, sinh pt, cosh qt} is not shift-invariant; a shift "
                    "silently yields a DIFFERENT basis, while the partition of unity still holds."
                )

    def _check_exp_family(self) -> None:
        """Preconditions for EP / ET (shift-invariant spaces: shift=True required)."""
        if self.p is not None or self.q is not None:
            raise ValueError(f"family={self.family!r} does not take p/q")
        if self.family == "EP":
            if self.l1 is None or self.l2 is None:
                raise ValueError("family='EP' requires l1 and l2")
            if self.l1 == 0 or self.l2 == 0 or self.l1 == self.l2:
                raise ValueError("family='EP' requires l1 != l2, both nonzero")
            if self.gamma is not None or self.mu is not None:
                raise ValueError("family='EP' does not take gamma/mu")
        else:
            if self.mu is None or self.gamma is None or not (self.gamma > 0):
                raise ValueError("family='ET' requires mu and gamma > 0")
            if self.l1 is not None or self.l2 is not None:
                raise ValueError("family='ET' does not take l1/l2")
        if self.strict and not self.shift:
            raise ValueError(f"family={self.family!r}: shift=True is required "
                             "(shift-invariant space; global coordinates lose accuracy)")

    # ---- производные величины ------------------------------------------
    @property
    def h(self) -> float:
        """Шаг равномерной сетки (A1: K_0 = 1)."""
        return (self.b - self.a) / self.n

    @property
    def n_basis(self) -> int:
        """Число базисных функций n+2 (D3, следствие 2)."""
        return self.n + 2

    @property
    def shape_scale(self) -> Optional[float]:
        """Безразмерный параметр формы (gamma*h либо q*h), если он определён.

        docs/implementation-notes.md §2.1: величины базиса зависят от gamma и n
        только через произведение gamma*h (статус — численное наблюдение,
        доказательство — в математической части работы, см. D5 замечание 3 / R-D5).
        """
        if self.family == "T":
            return self.gamma * self.h
        if self.family == "H":
            return self.q * self.h
        if self.family == "EP":
            return max(abs(self.l1), abs(self.l2)) * self.h
        if self.family == "ET":
            return (self.mu ** 2 + self.gamma ** 2) ** 0.5 * self.h
        return None

    def describe(self) -> str:
        """Однострочное описание конфигурации (для логов запусков, docs/implementation-notes.md)."""
        s = f"{self.family}"
        if self.family == "T":
            s += f"(gamma={self.gamma:g})"
        elif self.family == "H":
            s += f"(p={self.p:g},q={self.q:g})"
        elif self.family == "EP":
            s += f"(l1={self.l1:g},l2={self.l2:g})"
        elif self.family == "ET":
            s += f"(mu={self.mu:g},gamma={self.gamma:g})"
        return (f"{s} n={self.n} [{self.a:g},{self.b:g}] h={self.h:.6g} "
                f"shift={self.shift} eval={self.eval_mode} dtype={self.dtype}")

    def with_(self, **kw) -> "BasisConfig":
        """Копия конфигурации с изменёнными полями."""
        return replace(self, **kw)


def make_generating(cfg: BasisConfig, stable: bool = True) -> GeneratingFunction:
    """Фабрика порождающей вектор-функции по конфигурации.

    Диспетчеризация по `cfg.family` — СТРУКТУРНАЯ (на этапе конструирования),
    а не ветвление по значению параметров формы внутри вычисления
    (требование D-1 контракта §7).

    stable=True (default): T_gamma, and H_{p,p} with a fixed shape, get the well-conditioned local
    frames of ``minimal_kan.core.generating_local`` when shift=True (same space, hence the same basis;
    without them the basis error grows like eps/(lambda h)^2 at small lambda h). stable=False returns
    the classical frames (1, sin, cos) / (1, sinh, cosh) — kept to reproduce results computed with them.
    A trainable H keeps the classical frame with its two parameters p, q (API of ``shape_params``);
    a bounded trainable kappa in the stable frame is ``shape_estimation.ReparamHyperbolicGenerating``.
    """
    if stable and cfg.shift and (cfg.family == "T" or (
            cfg.family == "H" and cfg.p == cfg.q and not cfg.trainable_shape)):
        from minimal_kan.core.generating_local import LocalHypGenerating, LocalTrigGenerating
        if cfg.family == "T":
            return LocalTrigGenerating(cfg.gamma, dtype=cfg.dtype, trainable=cfg.trainable_shape)
        return LocalHypGenerating(cfg.p, dtype=cfg.dtype, trainable=cfg.trainable_shape)
    if cfg.family == "B":
        return PolynomialGenerating()
    if cfg.family == "T":
        return TrigonometricGenerating(cfg.gamma, dtype=cfg.dtype,
                                       trainable=cfg.trainable_shape)
    if cfg.family == "H":
        return HyperbolicGenerating(cfg.p, cfg.q, dtype=cfg.dtype,
                                    trainable=cfg.trainable_shape)
    if cfg.family in ("EP", "ET"):
        from minimal_kan.core.generating_exp import DampedTrigGenerating, ExponentialGenerating
        if cfg.family == "EP":
            return ExponentialGenerating(cfg.l1, cfg.l2, dtype=cfg.dtype,
                                         trainable=cfg.trainable_shape)
        return DampedTrigGenerating(cfg.mu, cfg.gamma, dtype=cfg.dtype,
                                    trainable=cfg.trainable_shape)
    raise ValueError(cfg.family)


# ==========================================================================
#  Базис
# ==========================================================================


class MinimalSplineBasis(nn.Module):
    """Вычисление omega_j(t) и omega_j'(t) для минимально-сплайнового базиса.

    Relation to ``minimal_kan.kan2.MinimalSplineBasis`` (same space, see docs/api.md):
    core takes a ``BasisConfig`` on a UNIFORM grid (families B/T/H/EP/ET, gate, shape estimation)
    and returns ``basis(t)`` -> (..., n+2) or ``basis_sparse(t)`` -> (vals, idx);
    kan2 takes arbitrary nodes and an arbitrary generating function and returns ``eval(t)`` ->
    (..., n+2) or ``eval_sparse(t)`` -> (k, vals). On a common uniform grid both give the same
    values (tests/test_core_kan2_agreement.py). Use core for the ML-paper models; use kan2 for
    non-uniform grids, large shape parameters (H up to kappa*h ~ 100) or custom spaces.

    Реализует шаги 1, 2, 4 docs/implementation-notes.md. Единственное различие между
    вариантами G (`family`) — порождающая вектор-функция; вся остальная
    арифметика идентична. Это структурная гарантия однофакторности
    сравнения (A7, D10).

    Публичный интерфейс:
      basis(t, deriv=0, mode=None)  -> плотный тензор (..., n+2)
      basis_sparse(t, deriv=0)      -> (vals, idx), обе формы (..., 3)
      clip_fraction()               -> доля клиппированных входов (A6, TP-12)

    Предусловие P5 (пройденный gate) НЕ проверяется в конструкторе: gate
    вынесен в отдельный модуль `gate.py`, чтобы применяться единообразно ко
    всем семействам и логироваться (решение по замечанию
    D07-5: gate применяется одинаково, даже если для family='B' он всегда
    проходит). Вызов gate — обязанность вызывающего кода (харнесс/эксперимент).
    """

    def __init__(self, cfg: BasisConfig, generating: Optional[GeneratingFunction] = None):
        super().__init__()
        self.cfg = cfg
        self.gen = generating if generating is not None else make_generating(cfg)

        if cfg.shift and not self.gen.shift_invariant:
            # Дублирующая защита от F3 на случай strict=False.
            import warnings
            warnings.warn(
                "W-3: shift=True for a generating space that is NOT shift-invariant. "
                "The basis will be a DIFFERENT one; intended for tests only.", RuntimeWarning, stacklevel=2)

        # Узлы x_j, j = -2..n+2 (D1). Индекс массива idx = j + 2, длина n+5.
        j = torch.arange(-2, cfg.n + 3, dtype=cfg.dtype)
        self.register_buffer("x", cfg.a + j * cfg.h)

        # Счётчики клиппинга (A6, TP-12): plain Python floats, NOT buffers, so that the forward pass
        # does not mutate module state seen by autograd / torch.func / state_dict.
        self._clip_count = 0.0
        self._total_count = 0.0
        self._clip_warned = False

        if (cfg.family == "H" and cfg.p == cfg.q and cfg.shift
                and cfg.q * cfg.h > _H_MAX_KAPPA_H):
            raise ValueError(
                f"H_{{kappa,kappa}} with kappa*h = {cfg.q * cfg.h:.3g} > {_H_MAX_KAPPA_H:g} is not supported "
                "by minimal_kan.core: the basis loses accuracy (error ~1e-9 at kappa*h = 6, ~1e-4 at 10). "
                "Refine the grid or use minimal_kan.kan2 (accurate up to kappa*h ~ 100).")

        # Кэш (шаг 1). При обучаемых s пересобирается внутри графа (D-3).
        self.recompute_cache = bool(cfg.trainable_shape)
        cache = self._build_cache()
        if not self.recompute_cache:
            for k, v in cache.items():
                self.register_buffer(f"_c_{k}", v)
        self._cache_keys = tuple(cache.keys())


    # ------------------------------------------------------------------
    # Шаг 1. Предвычисление кэша
    # ------------------------------------------------------------------
    def _build_cache(self) -> Dict[str, Tensor]:
        """Предвычисление величин, НЕ зависящих от t (docs/implementation-notes.md, шаг 1).

        Всё вычисляется векторизованно по интервалам k = 0..n-1. Для интервала k
        локальное начало координат c_k = x_k (при shift=True), иначе c_k = 0.

        Возвращает словарь тензоров:
          c        (n,)    -- локальные начала координат
          Dm1, D0, Dp1  (n,3) -- d_{k-1}, d_k, d_{k+1} в локальных координатах
          inv_L    (n,)   -- 1 / (d_k^T a_k^N)              для (wj_left)
          inv_M    (n,)   -- 1 / (d_{k-1}^T a_{k-1}^N)      для (wj_center)
          MxM      (n,)   -- (d_{k-1}^T a_k^N)/(d_{k-1}^T a_{k-1}^N)
          inv_R    (n,)   -- 1 / (d_{k+1}^T a_{k-2}^N)      для (wj_right)
          den_min, chain_min (скаляры) -- диагностика (W-5: НЕ критерий gate)

        Постусловие: ни одна из величин не является nan/inf (иначе конфигурация
        отвергается gate'ом, шаг 0).
        """
        cfg = self.cfg
        n = cfg.n
        x = self.x  # (n+5,)

        k = torch.arange(n, device=x.device)                       # (n,)
        c = x[k + 2] if cfg.shift else torch.zeros(n, dtype=cfg.dtype, device=x.device)

        # Окно узлов j = k-1, k, k+1, k+2 (позиции 0..3 внутри окна).
        offs = torch.arange(-1, 3, device=x.device)                # (4,)
        node_idx = (k[:, None] + offs[None, :]) + 2                # (n,4)
        u = x[node_idx] - c[:, None]                               # (n,4) локальные узлы

        P = self.gen.phi(u, 0)                                     # (n,4,3)  phi_j
        Q = self.gen.phi(u, 1)                                     # (n,4,3)  phi'_j
        D = torch.cross(P, Q, dim=-1)                              # (n,4,3)  d_j (W-1)

        # a_m^N, m = k-2, k-1, k  (позиции 0,1,2):
        #   a_m^N = P_{m+1} - (D_{m+2}.P_{m+1})/(D_{m+2}.Q_{m+1}) * Q_{m+1}
        # где P_{m+1}, Q_{m+1} -- позиция i = m-(k-2), а D_{m+2} -- позиция i+1.
        Pm, Qm, Dm = P[:, 0:3], Q[:, 0:3], D[:, 1:4]               # (n,3,3)
        num = (Dm * Pm).sum(-1)                                    # (n,3)
        den = (Dm * Qm).sum(-1)                                    # (n,3)
        A = Pm - (num / den).unsqueeze(-1) * Qm                    # (n,3,3)
        A_km2, A_km1, A_k = A[:, 0], A[:, 1], A[:, 2]

        Dm1, D0, Dp1 = D[:, 0], D[:, 1], D[:, 2]                   # d_{k-1}, d_k, d_{k+1}

        L = (D0 * A_k).sum(-1)        # d_k^T a_k^N
        M = (Dm1 * A_km1).sum(-1)     # d_{k-1}^T a_{k-1}^N
        Mx = (Dm1 * A_k).sum(-1)      # d_{k-1}^T a_k^N
        R = (Dp1 * A_km2).sum(-1)     # d_{k+1}^T a_{k-2}^N

        # Диагностика (W-5): нормированные знаменатели и полнота цепочки A3.
        with torch.no_grad():
            nl = D0.norm(dim=-1) * A_k.norm(dim=-1)
            den_min = (L.abs() / nl.clamp_min(1e-300)).min()
            chain = torch.stack([A_km2, A_km1, A_k], dim=-1)       # (n,3,3) столбцы
            nrm = (A_km2.norm(dim=-1) * A_km1.norm(dim=-1) * A_k.norm(dim=-1))
            chain_min = (torch.linalg.det(chain).abs() / nrm.clamp_min(1e-300)).min()

        return {
            "c": c,
            "Dm1": Dm1, "D0": D0, "Dp1": Dp1,
            "inv_L": 1.0 / L,
            "inv_M": 1.0 / M,
            "MxM": Mx / M,
            "inv_R": 1.0 / R,
            "den_min": den_min.reshape(()),
            "chain_min": chain_min.reshape(()),
        }

    def alpha_den_rel_min(self) -> float:
        """min over the chain of |d_{m+2}.phi'_{m+1}| / (|d_{m+2}| |phi'_{m+1}|) (local coordinates).

        For family T it behaves like |sin(gamma*h)|: at gamma*h = pi*m the chain coefficient
        alpha = (d.phi)/(d.phi') is 0/0 and the computed basis is arbitrary (still a partition of unity).
        """
        cfg, x = self.cfg, self.x
        with torch.no_grad():
            k = torch.arange(cfg.n, device=x.device)
            c = x[k + 2] if cfg.shift else torch.zeros(cfg.n, dtype=cfg.dtype, device=x.device)
            u = x[(k[:, None] + torch.arange(-1, 3, device=x.device)[None, :]) + 2] - c[:, None]
            P, Q = self.gen.phi(u, 0), self.gen.phi(u, 1)
            D = torch.cross(P, Q, dim=-1)[:, 1:4]
            Qm = Q[:, 0:3]
            den = (D * Qm).sum(-1).abs() / (D.norm(dim=-1) * Qm.norm(dim=-1)).clamp_min(1e-300)
            return float(den.min())

    def _cache(self) -> Dict[str, Tensor]:
        """Актуальный кэш: буферы либо пересборка в графе (D-3)."""
        if self.recompute_cache:
            return self._build_cache()
        return {k: getattr(self, f"_c_{k}") for k in self._cache_keys}

    # ------------------------------------------------------------------
    # Диагностика
    # ------------------------------------------------------------------
    def diagnostics(self) -> Dict[str, float]:
        """Числовая диагностика конфигурации (в gate — ТОЛЬКО как справка, W-5)."""
        cch = self._cache()
        return {
            "den_min": float(cch["den_min"]),
            "chain_min": float(cch["chain_min"]),
            "denom_finite": bool(torch.isfinite(cch["inv_L"]).all()
                                 and torch.isfinite(cch["inv_M"]).all()
                                 and torch.isfinite(cch["inv_R"]).all()),
        }

    # ------------------------------------------------------------------
    # Клиппинг (A6, TP-12)
    # ------------------------------------------------------------------
    def _clip(self, t: Tensor) -> Tensor:
        """Оператор приведения к рабочему отрезку pi_[a,b] с учётом статистики.

        A6: вне [a,b] базис не определён; вход приводится к отрезку, градиент
        по входу вне отрезка равен нулю. Доля клиппированных точек ОБЯЗАТЕЛЬНО
        логируется (требование A6, проверяется TP-12).

        ИСПРАВЛЕНО (дефект D-12-4, `major`). Прежнее условие
        `if self.training or _RUNTIME_CHECKS` отключало счётчики ровно в
        конфигурации эксперимента E3 (`model.eval()` + `runtime_checks(False)`),
        где `clip_fraction()` возвращал 0.0 при фактическом клиппинге 50%.
        Следствие было существенным: режим отказа F6 (насыщение
        клиппингом) становился недиагностируем именно там, где измеряется
        стоимость, а ограничение R-A2 переставало контролироваться.

        Логирование клиппинга — НЕ диагностика, а условие интерпретируемости
        эксперимента (A6), поэтому оно работает ВСЕГДА, безусловно.
        Стоимость — две редукции под `no_grad`, пренебрежимая на фоне самого
        вычисления базиса; численный результат они не меняют.
        """
        cfg = self.cfg
        with torch.no_grad():
            outside = float(((t < cfg.a) | (t > cfg.b)).sum())
        self._clip_count += outside
        self._total_count += float(t.numel())
        if (not self._clip_warned and t.numel() > 0
                and outside > _CLIP_WARN_FRACTION * t.numel()):
            self._clip_warned = True
            import warnings
            warnings.warn(
                f"{100.0 * outside / t.numel():.1f}% of the inputs lie outside [{cfg.a:g}, {cfg.b:g}] and "
                "are clipped to the boundary (zero gradient there). Normalize the inputs; "
                "clip_fraction() reports the running fraction. Warned once per basis "
                "(reset_clip_stats() re-arms it).", RuntimeWarning, stacklevel=3)
        return t.clamp(min=cfg.a, max=cfg.b)

    def clip_fraction(self) -> float:
        """Доля входов, попавших на границу отрезка (A6, TP-12).

        Возвращает 0.0, если через слой ещё не прошло ни одной точки
        (никогда не None — требование TP-12).
        """
        tot = float(self._total_count)
        return float(self._clip_count) / tot if tot > 0 else 0.0

    def reset_clip_stats(self) -> None:
        """Обнулить счётчики клиппинга (перед новым запуском)."""
        self._clip_count = 0.0
        self._total_count = 0.0
        self._clip_warned = False

    # ------------------------------------------------------------------
    # Шаг 2. Прямой проход
    # ------------------------------------------------------------------
    def _eval_core(self, t: Tensor, deriv: int,
                   force_k: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """Ядро вычисления: три ненулевых значения и их индексы.

        Реализует EVAL_SPARSE (docs/implementation-notes.md §3.2).

        Вход : t     -- тензор (...) ЛЮБОЙ формы; deriv in {0,1}.
               force_k -- принудительный индекс интервала (той же формы, что t).
                        Служебный параметр для проверки C^1-склейки (TP-4):
                        позволяет вычислить ОБЕ односторонние ветви точно в
                        узле, без конечных разностей. В обычном прямом проходе
                        не используется.
        Выход: vals  -- (..., 3) значения (omega_{k-2}, omega_{k-1}, omega_k);
               idx   -- (..., 3) их индексы в кодовой нумерации idx = j+2,
                        т.е. (k, k+1, k+2). Всегда в [0, n+1].

        Краевой случай t=b (замечание D07-4): floor((b-a)/h) = n, после clamp
        даёт k = n-1, т.е. значение в правом конце вычисляется как левый предел.
        Величина a_n^N, лежащая вне цепочки J_{-2,n-1}, не требуется.
        """
        cfg = self.cfg
        cch = self._cache()

        t = self._clip(t)
        # Индекс интервала: кусочно-постоянная функция t, из графа исключена
        # (её градиент нулевой п.в.; omega_j in C^1, см. §4.3 схемы).
        with torch.no_grad():
            if force_k is None:
                k = torch.floor((t - cfg.a) / cfg.h).to(torch.long).clamp_(0, cfg.n - 1)
            else:
                k = force_k.to(torch.long).clamp(0, cfg.n - 1)

        u = t - cch["c"][k]                                # локальная координата
        F = self.gen.phi(u, deriv)                         # (...,3)

        p_m1 = (cch["Dm1"][k] * F).sum(-1)
        p_0 = (cch["D0"][k] * F).sum(-1)
        p_p1 = (cch["Dp1"][k] * F).sum(-1)

        w_k = p_0 * cch["inv_L"][k]                                  # (wj_left)
        w_km1 = p_m1 * cch["inv_M"][k] - cch["MxM"][k] * w_k         # (wj_center)
        w_km2 = p_p1 * cch["inv_R"][k]                               # (wj_right)

        vals = torch.stack([w_km2, w_km1, w_k], dim=-1)              # (...,3)
        idx = torch.stack([k, k + 1, k + 2], dim=-1)                 # (...,3)

        if _RUNTIME_CHECKS:
            # The classical frame gives nan at gamma*h = 2*pi*m; the well-conditioned default frame
            # gives finite values ~1e30 there instead. Both are the same failure mode F1/F2.
            if not torch.isfinite(vals).all() or (vals.numel() > 0
                                                     and float(vals.detach().abs().max()) > _VALUE_MAX):
                raise FloatingPointError(
                    "the basis produced nan/inf or values beyond the admissible bound. Configuration "
                    f"{cfg.describe()} should have been rejected by the gate "
                    "(minimal_kan.core.gate.run_gate; see docs/library.md).")
        return vals, idx

    def basis_sparse(self, t: Tensor, deriv: int = 0,
                     force_k: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """Разреженное представление: три ненулевых значения и индексы.

        Выход: (vals, idx), обе формы (..., 3).
        """
        return self._eval_core(t, deriv, force_k=force_k)

    def basis(self, t: Tensor, deriv: int = 0, mode: Optional[str] = None,
              force_k: Optional[Tensor] = None) -> Tensor:
        """Плотная матрица значений omega_j^{(deriv)}(t).

        Вход : t -- тензор формы (...); deriv in {0,1};
               mode -- 'dense'|'sparse'|None (None => cfg.eval_mode).
        Выход: тензор формы (..., n+2).

        Постусловия (проверяются валидационные тесты (tests/)): Q1 (разбиение единицы),
        Q2/Q3 (носитель: ровно три ненулевых), Q4 (воспроизведение phi).

        Инвариант I7: 'dense' и 'sparse' обязаны совпадать (TP-8). Здесь оба
        режима используют ОДНО ядро `_eval_core`, поэтому совпадение
        структурно гарантировано с точностью до порядка суммирования при
        рассеивании; независимая проверка — за валидационные тесты (tests/).
        """
        vals, idx = self._eval_core(t, deriv, force_k=force_k)
        out = torch.zeros(*t.shape, self.cfg.n_basis, dtype=vals.dtype, device=vals.device)
        out = out.scatter(-1, idx, vals)
        if _RUNTIME_CHECKS:
            assert out.shape == (*t.shape, self.cfg.n_basis), \
                f"unexpected output shape: {tuple(out.shape)}"
        return out

    # `mode` влияет только на путь СВЁРТКИ с коэффициентами (см. kan_layer.py):
    # само вычисление базиса общее, что исключает расхождение режимов.
    def resolve_mode(self, mode: Optional[str] = None) -> str:
        """Разрешение 'auto' в конкретный режим (шаг 2 спецификации).

        Порог n = 16 — РАБОЧЕЕ ДОПУЩЕНИЕ (Q-10-1/L-4), подлежащее измерению
        в эксперименте E3. На численный результат не влияет, только на время.
        """
        m = mode if mode is not None else self.cfg.eval_mode
        if m == "auto":
            return "dense" if self.cfg.n <= 16 else "sparse"
        return m

    def forward(self, t: Tensor, deriv: int = 0) -> Tensor:
        return self.basis(t, deriv=deriv)

    def extra_repr(self) -> str:
        return self.cfg.describe()
