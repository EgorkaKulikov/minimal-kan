"""Global competing edge bases: Chebyshev, Fourier, sine (SineKAN), Gaussian RBF (FastKAN).

One implementation per family; the variants of the former copies are explicit options
(see ``docs/migration/baselines.md``).
"""
from __future__ import annotations

import math
from typing import Optional

import torch

from ._edge import EdgeBasis

__all__ = ["ChebyshevBasis", "FourierBasis", "SineBasis", "GaussianRBFBasis"]


class ChebyshevBasis(EdgeBasis):
    """T_0..T_deg of the mapped input s; n_basis = deg + 1.

    method="recurrence": three-term recurrence T_{k+1} = 2 s T_k - T_{k-1}; derivatives 1, 2 by the
        differentiated recurrence times (ds/dt)^deriv (former kan2, core, ChebLayer).
    method="trig": T_k(s) = cos(k arccos s) with s clamped to [-1, 1]; values only (former
        compute12c.ChebVecLayer).
    """

    def __init__(self, deg: int, a: float = -1.0, b: float = 1.0, *, method: str = "recurrence",
                 **kw):
        super().__init__(a, b, **kw)
        if method not in ("recurrence", "trig"):
            raise ValueError("method must be 'recurrence' or 'trig'")
        self.deg, self.method = int(deg), method
        if method == "trig":
            self.register_buffer("k", torch.arange(self.deg + 1, dtype=self.dtype))

    @classmethod
    def from_n_basis(cls, n_basis: int, a: float = -1.0, b: float = 1.0, **kw) -> "ChebyshevBasis":
        return cls(int(n_basis) - 1, a, b, **kw)

    @property
    def n_basis(self) -> int:
        return self.deg + 1

    def _eval(self, t, d):
        s, c = self._map(t)
        if self.method == "trig":
            if d != 0:
                raise ValueError("ChebyshevBasis(method='trig'): only deriv=0")
            s = s.clamp(-1.0, 1.0)
            return torch.cos(self.k * torch.acos(s)[..., None])
        o, z = torch.ones_like(s), torch.zeros_like(s)
        T, D1, D2 = [o, s], [z, o], [z, z]
        for k in range(1, self.deg):
            T.append(2.0 * s * T[k] - T[k - 1])
            if d >= 1:
                D1.append(2.0 * T[k] + 2.0 * s * D1[k] - D1[k - 1])
            if d == 2:
                D2.append(4.0 * D1[k] + 2.0 * s * D2[k] - D2[k - 1])
        out = [T, D1, D2][d][: self.deg + 1]
        return self._chain(torch.stack(out, dim=-1), c, d)


class FourierBasis(EdgeBasis):
    """Harmonics cos(k w s), sin(k w s), k = 1..K, of the mapped input s; optional constant column.

    order="cos_sin": [1], cos_1..cos_K, sin_1..sin_K   (former kan2 FourierBasis, edges_own FourierLayer)
    order="sin_cos": [1], sin_1..sin_K, cos_1..cos_K   (former core FourierEdgeBasis)
    omega: base frequency w (pi for s in [-1, 1]; FourierLayer used w0 on the raw input).
    n_basis = 2K + constant.
    """

    def __init__(self, K: int, a: float = -1.0, b: float = 1.0, *, omega: float = math.pi,
                 constant: bool = True, order: str = "cos_sin", **kw):
        super().__init__(a, b, **kw)
        if order not in ("cos_sin", "sin_cos"):
            raise ValueError("order must be 'cos_sin' or 'sin_cos'")
        self.K, self.omega, self.constant, self.order = int(K), float(omega), bool(constant), order
        self.register_buffer("freq", torch.arange(1, self.K + 1, dtype=self.dtype) * self.omega)

    @classmethod
    def from_n_basis(cls, n_basis: int, a: float = -1.0, b: float = 1.0, **kw) -> "FourierBasis":
        """K = n_basis // 2 harmonics plus a constant column when n_basis is odd (former core rule)."""
        n = int(n_basis)
        return cls(n // 2, a, b, constant=(n % 2 == 1), **kw)

    @property
    def n_basis(self) -> int:
        return 2 * self.K + int(self.constant)

    def _eval(self, t, d):
        s, c = self._map(t)
        k = self.freq.to(dtype=s.dtype, device=s.device)
        ks = s[..., None] * k
        C, S = torch.cos(ks), torch.sin(ks)
        if d == 0:
            one, A, B = torch.ones_like(s), C, S
        elif d == 1:
            one, A, B = torch.zeros_like(s), -k * S, k * C
        else:
            one, A, B = torch.zeros_like(s), -k * k * C, -k * k * S
        cols = [A, B] if self.order == "cos_sin" else [B, A]
        if self.constant:
            cols.insert(0, one[..., None])
        return self._chain(torch.cat(cols, dim=-1), c, d)


class SineBasis(EdgeBasis):
    """sin(k pi (s + 1)/2), k = 1..n_basis (SineKAN type; former core SineEdgeBasis). deriv 0 only."""

    def __init__(self, n_basis: int, a: float = -1.0, b: float = 1.0, **kw):
        super().__init__(a, b, **kw)
        self._n = int(n_basis)

    @property
    def n_basis(self) -> int:
        return self._n

    def _eval(self, t, d):
        if d != 0:
            raise ValueError("SineBasis: only deriv=0")
        s, _ = self._map(t)
        k = torch.arange(1, self._n + 1, dtype=s.dtype, device=s.device)
        return torch.sin(0.5 * torch.pi * k * (s.unsqueeze(-1) + 1.0))


class GaussianRBFBasis(EdgeBasis):
    """m Gaussians exp(-((t - c_i)/w)^2), centres uniform on [a, b] (FastKAN type).

    The input is used as is (input_map="identity" by default). Width: explicit ``width``, else
    w = width_ratio * (b - a)/(m - 1) (width_ratio = 1: the centre step; former kan2 default and
    edges_own RBFLayer with centers=(a, b)).
    """

    def __init__(self, m: int, a: float = -1.0, b: float = 1.0, width: Optional[float] = None,
                 *, width_ratio: float = 1.0, **kw):
        kw.setdefault("input_map", "identity")
        super().__init__(a, b, **kw)
        if m < 2:
            raise ValueError("GaussianRBFBasis: m >= 2")
        self.m = int(m)
        self.register_buffer("centers", torch.linspace(self.a, self.b, self.m, dtype=self.dtype))
        if width is not None:
            self.width = float(width)
        elif width_ratio == 1.0:
            self.width = (self.b - self.a) / (self.m - 1)
        else:
            self.width = width_ratio * (self.b - self.a) / (self.m - 1)

    @property
    def n_basis(self) -> int:
        return self.m

    def _eval(self, t, d):
        s, c = self._map(t)
        w = self.width
        r = (s[..., None] - self.centers) / w
        g = torch.exp(-r * r)
        if d == 0:
            return g
        if d == 1:
            out = -2.0 * r * g / w
        else:
            out = (4.0 * r * r - 2.0) * g / (w * w)
        return out if self.input_map == "identity" else self._chain(out, c, d)
