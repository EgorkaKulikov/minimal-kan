#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Well-conditioned generating functions for T_gamma and H_{kappa,kappa} at small lambda*h.

Defect fixed (grant-kan, 2026-10-22): ``TrigonometricGenerating`` evaluates (1, sin gu, cos gu) in the
local coordinate u = t - x_k. For c = gamma*h << 1 the components are nearly dependent
(cos gu = 1 - (gu)^2/2 + ...), so the chain vectors d_j, a_j^N and the denominators are computed by
cancellation: the basis is off by ~eps/c^2 (4.6e-12 at c = 1e-2, 5.9e-10 at 1e-3, 3e-4 at 1e-6 against
mpmath) and the partition of unity by the same amount. ``HyperbolicGenerating`` with p = q has the same
defect. In least squares the defect lifts the structural null direction (sum of the basis minus the
intercept) above the lstsq cutoff, and the fit can put coefficients of size 1e4..1e6 along it
(scout L2: flat 3e-4 error of T at gamma*h = 0.008).

Fix: the frame below spans the SAME space (property (T) of paper M: a constant nonsingular change of the
generating function leaves the basis unchanged); its components tend to (1, u, u^2/2) as lambda -> 0
(the local frame of the Kotlin library):

    T_gamma :  (1, sin(g u)/g,  2 sin^2(g u/2)/g^2)
    H_kappa :  (1, sinh(k u)/k, 2 sinh^2(k u/2)/k^2)

Derivatives in u are exact; derivatives in the shape parameter use series for |lambda u| < 0.5 to avoid
the cancellation x cos x - sin x. Use with ``shift=True`` (local coordinates).

Since 2026-11-10 these frames are the default of ``make_generating`` (``stable=True``); the classical
frames are ``make_generating(cfg, stable=False)``. ``make_generating_stable`` is kept for compatibility
(it also gives the stable frame to a trainable H_{p,p}, with the single parameter ``kappa``).
"""
from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
from torch import Tensor

from minimal_kan.core.minimal_spline_basis import BasisConfig, GeneratingFunction, make_generating

__all__ = ["LocalTrigGenerating", "LocalHypGenerating", "make_generating_stable", "local_frame_phi"]

_SERIES_X = 0.5
_NTERMS = 10


def _series(x2: Tensor, coefs) -> Tensor:
    out = torch.zeros_like(x2)
    for c in reversed(coefs):
        out = out * x2 + c
    return out


# S(x) = (x cos x - sin x)/x^3 = sum_{k>=1} (-1)^k 2k/(2k+1)! x^{2k-2}
# C(x) = (x sin x - 2(1 - cos x))/x^3 = sum_{m>=1} (-1)^m 2m/(2m+2)! x^{2m-1}
_S_TRIG = [(-1) ** k * 2 * k / math.factorial(2 * k + 1) for k in range(1, _NTERMS + 1)]
_C_TRIG = [(-1) ** m * 2 * m / math.factorial(2 * m + 2) for m in range(1, _NTERMS + 1)]
_S_HYP = [2 * k / math.factorial(2 * k + 1) for k in range(1, _NTERMS + 1)]
_C_HYP = [2 * m / math.factorial(2 * m + 2) for m in range(1, _NTERMS + 1)]


def _S(x: Tensor, hyp: bool) -> Tensor:
    small = x.abs() < _SERIES_X
    xs = torch.where(small, torch.ones_like(x), x)
    if hyp:
        direct = (xs * torch.cosh(xs) - torch.sinh(xs)) / xs ** 3
    else:
        direct = (xs * torch.cos(xs) - torch.sin(xs)) / xs ** 3
    return torch.where(small, _series(x * x, _S_HYP if hyp else _S_TRIG), direct)


def _C(x: Tensor, hyp: bool) -> Tensor:
    small = x.abs() < _SERIES_X
    xs = torch.where(small, torch.ones_like(x), x)
    if hyp:
        direct = (xs * torch.sinh(xs) - 4.0 * torch.sinh(0.5 * xs) ** 2) / xs ** 3
    else:
        direct = (xs * torch.sin(xs) - 4.0 * torch.sin(0.5 * xs) ** 2) / xs ** 3
    return torch.where(small, x * _series(x * x, _C_HYP if hyp else _C_TRIG), direct)


# f(x) = s(x)/x and F(x) = 2 s^2(x/2)/x^2 (s = sin or sinh): s(gt)/g = t f(gt), v(gt)/g^2 = t^2 F(gt)
_F1_TRIG = [(-1) ** k / math.factorial(2 * k + 1) for k in range(_NTERMS + 2)]
_F2_TRIG = [(-1) ** k / math.factorial(2 * k + 2) for k in range(_NTERMS + 2)]
_F1_HYP = [1.0 / math.factorial(2 * k + 1) for k in range(_NTERMS + 2)]
_F2_HYP = [1.0 / math.factorial(2 * k + 2) for k in range(_NTERMS + 2)]


def _grad_via_series(direct: Tensor, series: Tensor, small: Tensor) -> Tensor:
    """Value of `direct` (bitwise), gradient of `series` where `small` (no cancellation in autograd)."""
    return torch.where(small, direct.detach() + (series - series.detach()), direct)


def local_frame_phi(g: Tensor, t: Tensor, deriv: int, hyp: bool) -> Tensor:
    """phi^{(deriv)}(t) of the frame (1, s(gt)/g, 2 s^2(gt/2)/g^2), s = sin (hyp=False) / sinh (hyp=True).

    Values are the closed forms. Their autograd derivatives (in g and in t) are taken from the Taylor
    series for |g t| < 0.5: differentiating s(gt)/g directly gives (gt c - s)/g^2, which cancels like
    eps/(g t)^2 — the defect of the classical frame moved into the shape derivative.
    """
    x = g * t
    if hyp:
        s, c, v = torch.sinh(x), torch.cosh(x), 2.0 * torch.sinh(0.5 * x) ** 2
    else:
        s, c, v = torch.sin(x), torch.cos(x), 2.0 * torch.sin(0.5 * x) ** 2
    one, zero = torch.ones_like(t), torch.zeros_like(t)
    if deriv == 2:
        return torch.stack([zero, (1.0 if hyp else -1.0) * g * s, c], dim=-1)
    if deriv not in (0, 1):
        raise ValueError(f"deriv must be 0, 1 or 2, got {deriv}")
    small = x.abs() < _SERIES_X
    xs2 = torch.where(small, x, torch.zeros_like(x)) ** 2
    r = _grad_via_series(s / g, t * _series(xs2, _F1_HYP if hyp else _F1_TRIG), small)
    if deriv == 1:
        return torch.stack([zero, c, r], dim=-1)
    w = _grad_via_series(v / (g * g), t * t * _series(xs2, _F2_HYP if hyp else _F2_TRIG), small)
    return torch.stack([one, r, w], dim=-1)


class _LocalFrame(GeneratingFunction):
    hyp = False
    shift_invariant = True
    _name = "gamma"
    _names = ("gamma",)

    def __init__(self, lam: float, dtype: torch.dtype = torch.float64, trainable: bool = False):
        super().__init__()
        if not lam > 0:
            raise ValueError(f"{self.family}: shape parameter must be > 0, got {lam}")
        v = torch.as_tensor(float(lam), dtype=dtype)
        if trainable:
            self.register_parameter(self._name, nn.Parameter(v))
        else:
            self.register_buffer(self._name, v)

    def _lam(self, t: Tensor) -> Tensor:
        return getattr(self, self._name).to(dtype=t.dtype, device=t.device)

    def _sc(self, x: Tensor):
        # (sin, cos, 1 - cos) for T; (sinh, cosh, cosh - 1) for H; the third without cancellation
        if self.hyp:
            return torch.sinh(x), torch.cosh(x), 2.0 * torch.sinh(0.5 * x) ** 2
        return torch.sin(x), torch.cos(x), 2.0 * torch.sin(0.5 * x) ** 2

    def phi(self, t: Tensor, deriv: int = 0) -> Tensor:
        return local_frame_phi(self._lam(t), t, deriv, self.hyp)

    def dphi_ds(self, t: Tensor, deriv: int, name: str) -> Tensor:
        """d/ds of phi^{(deriv)}(t) for the frame's own parameter (paper M, eq:ds-omega needs it)."""
        if name not in self._names:
            raise ValueError(f"{self.family}: shape parameters {self._names}, got {name!r}")
        g = self._lam(t)
        x = g * t
        z = torch.zeros_like(t)
        s = self._sc(x)[0]
        sgn = 1.0 if self.hyp else -1.0
        dr = g * t ** 3 * _S(x, self.hyp)   # d/dg [s(gt)/g] = (x c(x) - s(x))/g^2 = g t^3 S(x)
        if deriv == 0:                       # d/dg [v(gt)/g^2] = (x s(x) - 2 v(x))/g^3 = t^3 C(x)
            return torch.stack([z, dr, t ** 3 * _C(x, self.hyp)], dim=-1)
        if deriv == 1:                       # d/dg c(gt) = sgn t s(gt)
            return torch.stack([z, sgn * t * s, dr], dim=-1)
        raise ValueError(f"deriv must be 0 or 1, got {deriv}")

    def shape_params(self) -> Dict[str, Tensor]:
        return {self._name: getattr(self, self._name)}


class LocalTrigGenerating(_LocalFrame):
    """T_gamma in the frame (1, sin(gu)/g, 2 sin^2(gu/2)/g^2); same space as (1, sin gu, cos gu)."""
    family = "T"
    hyp = False
    _name = "gamma"
    _names = ("gamma",)


class LocalHypGenerating(_LocalFrame):
    """H_{kappa,kappa} in the frame (1, sinh(ku)/k, 2 sinh^2(ku/2)/k^2)."""
    family = "H"
    hyp = True
    _name = "kappa"
    _names = ("kappa",)

    # Read-only aliases: code written for HyperbolicGenerating reads gen.p / gen.q (p = q = kappa).
    @property
    def p(self) -> Tensor:
        return self.kappa

    @property
    def q(self) -> Tensor:
        return self.kappa


def make_generating_stable(cfg: BasisConfig) -> GeneratingFunction:
    """T and H_{p,p} with shift=True get the well-conditioned frame (also when trainable)."""
    if cfg.shift and cfg.family == "T":
        return LocalTrigGenerating(cfg.gamma, dtype=cfg.dtype, trainable=cfg.trainable_shape)
    if cfg.shift and cfg.family == "H" and cfg.p == cfg.q:
        return LocalHypGenerating(cfg.p, dtype=cfg.dtype, trainable=cfg.trainable_shape)
    return make_generating(cfg)
