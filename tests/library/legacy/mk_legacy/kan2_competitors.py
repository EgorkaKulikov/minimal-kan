"""Конкурирующие параметризации ребра в формате «базис ребра».

Контракт (общий с MinimalSplineBasis): атрибут n_basis и
eval(t, deriv) -> (..., n_basis), deriv in {0, 1, 2}; float64; аргумент
не обрезается по [a, b]. Слой BasisKANLayer и MLP -- в competitor_nets.py
(реэкспорт ниже).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

__all__ = ["CubicBSplineBasis", "ChebyshevBasis", "FourierBasis",
           "GaussianRBFBasis", "BasisKANLayer", "MLP", "mlp_width_for_budget",
           "mlp_param_count"]

_DT = torch.float64


class _EdgeBasis(nn.Module):
    def __init__(self, a: float, b: float):
        super().__init__()
        if not b > a:
            raise ValueError("need a < b")
        self.a, self.b = float(a), float(b)

    def eval(self, t=None, deriv: int = 0):
        """Плотная матрица (..., n_basis); eval() без t -- nn.Module.eval()."""
        if t is None:
            return super().eval()
        if deriv not in (0, 1, 2):
            raise ValueError("deriv must be 0, 1 or 2")
        return self._eval(torch.as_tensor(t, dtype=_DT), deriv)

    def forward(self, t, deriv: int = 0):
        return self.eval(t, deriv)

    def _map(self, t):
        """s in [-1, 1] и множитель цепочки ds/dt."""
        L = self.b - self.a
        return (2.0 * t - self.a - self.b) / L, 2.0 / L


class CubicBSplineBasis(_EdgeBasis):
    """Кубические B-сплайны, равномерная сетка из n интервалов, n+3 функций.

    B_j(t) = M((t-a)/h - j + 1), j = 0..n+2, M -- центрированный кардинальный
    кубический B-сплайн с носителем [-2, 2]; внешние узлы a-3h.., ..b+3h --
    продолжение шага h = (b-a)/n.
    """

    def __init__(self, n: int, a: float = 0.0, b: float = 1.0):
        super().__init__(a, b)
        self.n = int(n)
        self.h = (self.b - self.a) / self.n

    @property
    def n_basis(self) -> int:
        return self.n + 3

    def _eval(self, t, d):
        j = torch.arange(self.n + 3, dtype=_DT)
        y = ((t - self.a) / self.h)[..., None] - j + 1.0
        r = y.abs()
        w = (2.0 - r).clamp(min=0.0)
        if d == 0:
            vi, vo = 2.0 / 3.0 - y * y + 0.5 * r ** 3, w ** 3 / 6.0
        elif d == 1:
            vi, vo = -2.0 * y + 1.5 * y * r, -torch.sign(y) * w * w / 2.0
        else:
            vi, vo = -2.0 + 3.0 * r, w
        z = torch.zeros_like(y)
        out = torch.where(r < 1.0, vi, torch.where(r < 2.0, vo, z))
        return out / self.h ** d


class ChebyshevBasis(_EdgeBasis):
    """T_0..T_deg от s = (2t-a-b)/(b-a); производные -- дифференцированная
    трёхчленная рекуррентность, множитель (2/(b-a))^deriv."""

    def __init__(self, deg: int, a: float = -1.0, b: float = 1.0):
        super().__init__(a, b)
        self.deg = int(deg)

    @property
    def n_basis(self) -> int:
        return self.deg + 1

    def _eval(self, t, d):
        s, c = self._map(t)
        o, z = torch.ones_like(s), torch.zeros_like(s)
        T, D1, D2 = [o, s], [z, o], [z, z]
        for k in range(1, self.deg):
            T.append(2.0 * s * T[k] - T[k - 1])
            D1.append(2.0 * T[k] + 2.0 * s * D1[k] - D1[k - 1])
            D2.append(4.0 * D1[k] + 2.0 * s * D2[k] - D2[k - 1])
        out = [T, D1, D2][d][: self.deg + 1]
        return torch.stack(out, dim=-1) * c ** d


class FourierBasis(_EdgeBasis):
    """(1, cos(k pi s), sin(k pi s)), k = 1..K, s in [-1, 1] (как FourierKAN).
    Порядок столбцов: 1, cos_1..cos_K, sin_1..sin_K; n_basis = 2K+1."""

    def __init__(self, K: int, a: float = -1.0, b: float = 1.0):
        super().__init__(a, b)
        self.K = int(K)

    @property
    def n_basis(self) -> int:
        return 2 * self.K + 1

    def _eval(self, t, d):
        s, c = self._map(t)
        k = torch.arange(1, self.K + 1, dtype=_DT) * math.pi
        ks = s[..., None] * k
        C, S = torch.cos(ks), torch.sin(ks)
        if d == 0:
            one, A, B = torch.ones_like(s), C, S
        elif d == 1:
            one, A, B = torch.zeros_like(s), -k * S, k * C
        else:
            one, A, B = torch.zeros_like(s), -k * k * C, -k * k * S
        return torch.cat([one[..., None], A, B], dim=-1) * c ** d


class GaussianRBFBasis(_EdgeBasis):
    """m гауссиан exp(-((t-c_i)/w)^2), центры равномерно на [a, b];
    ширина по умолчанию w = (b-a)/(m-1) (шаг центров, как FastKAN)."""

    def __init__(self, m: int, a: float = -1.0, b: float = 1.0, width=None):
        super().__init__(a, b)
        if m < 2:
            raise ValueError("GaussianRBFBasis: m >= 2")
        self.m = int(m)
        self.register_buffer("centers", torch.linspace(self.a, self.b, self.m,
                                                       dtype=_DT))
        self.width = float(width) if width is not None else (self.b - self.a) / (self.m - 1)

    @property
    def n_basis(self) -> int:
        return self.m

    def _eval(self, t, d):
        w = self.width
        r = (t[..., None] - self.centers) / w
        g = torch.exp(-r * r)
        if d == 0:
            return g
        if d == 1:
            return -2.0 * r * g / w
        return (4.0 * r * r - 2.0) * g / (w * w)


from mk_legacy.kan2_competitor_nets import BasisKANLayer, MLP, mlp_param_count, mlp_width_for_budget  # noqa: E402
