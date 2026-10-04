"""Порождающие вектор-функции phi=(1,rho,sigma) и ядра интервалов.

Спецификация: `docs/kan2/algorithms/algorithm-spec.md` §1–2. Библиотечный код.

Ядро интервала I=[l,r], h=r-l: левое K_L(u), u=t-l, двойной нуль в l;
правое K_R(v), v=r-t, двойной нуль в r; производные -- по своей переменной.
Нормировка ядра -- произвольный множитель, постоянный на интервале.
Семейства с замкнутыми ядрами НИКОГДА не вычисляют phi вне интервала.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["GeneratingFunction", "Poly", "Trig", "Custom", "_shape"]


def _shape(val: float, trainable: bool, dtype=torch.float64):
    t = torch.as_tensor(float(val), dtype=dtype)
    return nn.Parameter(t) if trainable else t


class GeneratingFunction(nn.Module):
    """Базовый класс. Подклассы задают phi() и, при наличии, kernels()."""

    family: str = "?"
    shift_invariant: bool = False

    def _reg(self, name: str, val: float, trainable: bool) -> None:
        p = _shape(val, trainable)
        if isinstance(p, nn.Parameter):
            self.register_parameter(name, p)
        else:
            self.register_buffer(name, p)

    # -- глобальная порождающая (тесты, общий путь ядер) -------------------
    def phi(self, t: Tensor, deriv: int = 0) -> Tensor:
        raise NotImplementedError

    def shape_params(self) -> Dict[str, Tensor]:
        return {}

    def is_trainable(self) -> bool:
        return any(p.requires_grad for p in self.parameters())

    def scale(self) -> Optional[Tensor]:
        """Характерный масштаб (для диагностики lambda*h), None если нет."""
        return None

    def wronskian_bound(self, lo: float, hi: float) -> Optional[Tuple[int, float]]:
        """(знак W, нижняя оценка |W|) на [lo,hi] аналитически; None -- нет."""
        return None

    def wronskian_log_bound(self, lo: float, hi: float) -> Optional[Tuple[int, float]]:
        """(знак W, нижняя оценка log|W|) на [lo,hi]; None -- нет аналитической оценки.

        По умолчанию -- логарифм wronskian_bound; семейства с множителем e^{-c t}
        переопределяют её явной формулой (нет underflow при больших rate*h).
        """
        b = self.wronskian_bound(lo, hi)
        if b is None:
            return None
        sign, low = b
        return sign, (math.log(low) if low > 0 else -math.inf)

    # -- общий путь ядер через определитель --------------------------------
    def kernels(self, l: Tensor, r: Tensor, u: Tensor, v: Tensor,
                deriv: int) -> Tuple[Tensor, Tensor]:
        """K_L^{(d)}(u), K_R^{(d)}(v). Общий путь: d(x)=phi(x) x phi'(x).

        При shift_invariant -- в локальной координате (начало в l и в r),
        иначе -- в глобальной (как src/minimal_spline_basis.py при shift=False).
        """
        if self.shift_invariant:
            z = torch.zeros_like(u)
            d0 = torch.cross(self.phi(z, 0), self.phi(z, 1), dim=-1)
            KL = (d0 * self.phi(u, deriv)).sum(-1)
            KR = (d0 * self.phi(-v, deriv)).sum(-1) * (-1.0) ** deriv
            return KL, KR
        dl = torch.cross(self.phi(l, 0), self.phi(l, 1), dim=-1)
        dr = torch.cross(self.phi(r, 0), self.phi(r, 1), dim=-1)
        KL = (dl * self.phi(l + u, deriv)).sum(-1)
        KR = (dr * self.phi(r - v, deriv)).sum(-1) * (-1.0) ** deriv
        return KL, KR

    def chain_column(self, s0: Tensor, g: Tensor) -> Tensor:
        """Chain column a_j in a frame with origin c (shift-invariant families only).

        s0 = x_{j+1} - c, g = h_{j+1} (length of I_{j+1}); returns (..., 3).
        Generic form a_j = phi(s0) + (Q/Q') phi'(s0), Q = K_R(g) of I_{j+1}:
        accurate for moderate rate*h; TE and EP override it by forms without
        e^{+rate*h} cancellation (docs/kan2/algorithms/stable-chain-columns.md).
        """
        z = torch.zeros_like(g)
        Q = self.kernels(z, g, g, g, 0)[1]
        dQ = self.kernels(z, g, g, g, 1)[1]
        return self.phi(s0, 0) + (Q / dQ).unsqueeze(-1) * self.phi(s0, 1)

    def extra_repr(self) -> str:
        ps = ", ".join(f"{k}={float(v.detach()):g}" for k, v in self.shape_params().items())
        return f"family={self.family}" + (f", {ps}" if ps else "")


def _stack(a, b, c):
    return torch.stack([a, b, c], dim=-1)


class Poly(GeneratingFunction):
    """B: (1, t, t^2), W = 2."""

    family = "B"
    shift_invariant = True

    def phi(self, t, deriv=0):
        o, z = torch.ones_like(t), torch.zeros_like(t)
        return [_stack(o, t, t * t), _stack(z, o, 2 * t), _stack(z, z, 2 * o)][deriv]

    def kernels(self, l, r, u, v, deriv):
        if deriv == 0:
            return 0.5 * u * u, 0.5 * v * v
        if deriv == 1:
            return u, v
        return torch.ones_like(u), torch.ones_like(v)

    def wronskian_bound(self, lo, hi):
        return (1, 2.0)


class Trig(GeneratingFunction):
    """T_gamma: (1, sin gt, cos gt), W = -g^3. K_L = 2 sin^2(gu/2)/g^2."""

    family = "T"
    shift_invariant = True

    def __init__(self, gamma: float, trainable: bool = False):
        super().__init__()
        if not gamma > 0:
            raise ValueError("Trig: gamma > 0 required")
        self._reg("gamma", gamma, trainable)

    def phi(self, t, deriv=0):
        g = self.gamma
        s, c = torch.sin(g * t), torch.cos(g * t)
        o, z = torch.ones_like(t), torch.zeros_like(t)
        return [_stack(o, s, c), _stack(z, g * c, -g * s),
                _stack(z, -g * g * s, -g * g * c)][deriv]

    def _k(self, w, d):
        g = self.gamma
        if d == 0:
            return 2.0 * torch.sin(0.5 * g * w) ** 2 / (g * g)
        if d == 1:
            return torch.sin(g * w) / g
        return torch.cos(g * w)

    def kernels(self, l, r, u, v, deriv):
        return self._k(u, deriv), self._k(v, deriv)

    def shape_params(self):
        return {"gamma": self.gamma}

    def scale(self):
        return self.gamma

    def wronskian_bound(self, lo, hi):
        return (-1, float(self.gamma) ** 3)


class Custom(GeneratingFunction):
    """Пользовательская порождающая: rho, sigma и их производные -- callables.

    Первая компонента тождественно 1 (разбиение единицы). Доказательство
    W != 0 на [x_{-2}, x_{n+2}] -- обязанность вводящего ([внутр. документ]);
    библиотека делает только численную проверку (`check_wronskian`).
    """

    family = "CUSTOM"

    def __init__(self, rho, drho, d2rho, sigma, dsigma, d2sigma,
                 shift_invariant: bool = False):
        super().__init__()
        self._f = [(rho, sigma), (drho, dsigma), (d2rho, d2sigma)]
        self.shift_invariant = bool(shift_invariant)

    def phi(self, t, deriv=0):
        fr, fs = self._f[deriv]
        o = torch.ones_like(t) if deriv == 0 else torch.zeros_like(t)
        return _stack(o, fr(t), fs(t))
