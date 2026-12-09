"""Global competing edge bases: Chebyshev, Fourier, sine (SineKAN), Gaussian RBF (FastKAN).

One implementation per family; input map, clamping, constant column and column order are explicit
options.
"""
from __future__ import annotations

import math
from typing import Optional

import torch

from ._edge import EdgeBasis

__all__ = ["ChebyshevBasis", "FourierBasis", "SineBasis", "GaussianRBFBasis"]


def _chebyshev_trig_slope(s, k):
    """Vectorized T'_k(s), using parity and the exact endpoint limits."""
    r = s.abs()
    endpoint = r == 1.0
    safe = torch.where(endpoint, torch.zeros_like(r), r)
    angle = torch.acos(safe)[..., None]
    slope = k * torch.sin(k * angle) / ((1.0 - safe) * (1.0 + safe)).sqrt()[..., None]
    slope = torch.where(endpoint[..., None], k.square(), slope)
    # Reflect negative arguments to avoid cancellation in sin(k*acos(s)) near -1.
    parity = torch.where(k.remainder(2) == 0, -torch.ones_like(k), torch.ones_like(k))
    return torch.where(s[..., None] < 0, parity * slope, slope)


def _chebyshev_poly_slope(s, k):
    """T'_k(s) = k U_{k-1}(s), with a differentiable polynomial recurrence.

    Used for higher-order AD: differentiating the trigonometric quotient
    itself is ill-conditioned near the endpoints, even away from +/-1 exactly.
    """
    s = s.to(dtype=torch.promote_types(s.dtype, k.dtype))
    zero = s * 0.0
    values = [zero]
    if k.numel() > 1:
        prev, curr = zero, zero + 1.0
        for i in range(1, k.numel()):
            values.append(i * curr)
            prev, curr = curr, 2.0 * s * curr - prev
    return torch.stack(values, dim=-1)


def _chebyshev_clamped_slope(s, k, *, polynomial):
    """Differentiate the mapped-input clamp with the interior endpoint convention.

    Strict comparisons explicitly select the polynomial at +/-1 and zero
    derivatives outside. Do not differentiate torch.clamp: its endpoint
    subgradient is an implementation detail of PyTorch. Using a safe argument
    also prevents overflow in the polynomial recurrence for large outside inputs.
    """
    outside = (s < -1.0) | (s > 1.0)
    safe = torch.where(outside, torch.zeros_like(s), s)
    slope = _chebyshev_poly_slope(safe, k) if polynomial else _chebyshev_trig_slope(safe, k)
    return torch.where(outside[..., None], torch.zeros_like(slope), slope)


class _ChebyshevTrig(torch.autograd.Function):
    """Keep the original vectorized forward; differentiate the clamped polynomial."""

    generate_vmap_rule = True

    @staticmethod
    def forward(s, k):
        return torch.cos(k * torch.acos(s.clamp(-1.0, 1.0))[..., None])

    @staticmethod
    def setup_context(ctx, inputs, output):
        s, k = inputs
        ctx.save_for_backward(s, k)
        ctx.save_for_forward(s, k)

    @staticmethod
    def backward(ctx, grad_output):
        s, k = ctx.saved_tensors
        # create_graph=True needs the stable polynomial derivative, not a
        # derivative of the potentially ill-conditioned trigonometric ratio.
        slope = _chebyshev_clamped_slope(s, k, polynomial=torch.is_grad_enabled())
        grad_s = (grad_output * slope).sum(-1)
        # k is the fixed buffer of integer polynomial degrees.
        return grad_s, None

    @staticmethod
    def jvp(ctx, s_tangent, k_tangent):
        s, k = ctx.saved_tensors
        return s_tangent[..., None] * _chebyshev_clamped_slope(s, k, polynomial=True)


class ChebyshevBasis(EdgeBasis):
    """T_0..T_deg of the mapped input s; n_basis = deg + 1.

    method="recurrence": three-term recurrence T_{k+1} = 2 s T_k - T_{k-1}; derivatives 1, 2 by the
        differentiated recurrence times (ds/dt)^deriv.
    method="trig": T_k(s) = cos(k arccos s) with s clamped to [-1, 1]; explicit deriv=0 only.
        Autograd for this mapped-input clamp uses the interior polynomial derivative at the
        endpoints and zero strictly outside; any separate domain clamp precedes this map.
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
            return _ChebyshevTrig.apply(s, self.k)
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

    order="cos_sin": [1], cos_1..cos_K, sin_1..sin_K
    order="sin_cos": [1], sin_1..sin_K, cos_1..cos_K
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
        """K = n_basis // 2 harmonics plus a constant column when n_basis is odd."""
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
    """sin(k pi (s + 1)/2), k = 1..n_basis (SineKAN type). deriv 0 only."""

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
    w = width_ratio * (b - a)/(m - 1) (width_ratio = 1: the centre step).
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
