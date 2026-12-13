"""Well-conditioned local frames T/H, exponential families EP (rates) and ET (damped trig).

Local frames (the same spaces as (1, sin gt, cos gt) and (1, sinh kt, cosh kt), hence the same basis):

    LocalTrig(gamma) :  (1, sin(g u)/g,  2 sin^2(g u/2)/g^2)
    LocalHyp(kappa)  :  (1, sinh(k u)/k, 2 sinh^2(k u/2)/k^2)

Their components tend to (1, u, u^2/2) as the shape parameter -> 0, so the basis keeps full accuracy at
small lambda*h (the classical frames lose accuracy like eps/(lambda h)^2). Derivatives in the shape
parameter use Taylor series for |lambda u| < 0.5. Use them in local coordinates (shift-invariant).

Exponential families in divided-difference frames:

EP : V = span{1, e^{l1 t}, e^{l2 t}},                      l1 != l2 real, nonzero.
ET : V = span{1, e^{-mu t} cos(gamma t), e^{-mu t} sin(gamma t)},     gamma > 0.

Both spaces are shift-invariant (roots {0, l1, l2} and {0, -mu +- i gamma}),
so the basis is computed in the local coordinate of each interval
(cfg.shift=True is required), as for B, T and H_{k,k}.

Conditioning. The basis depends on phi only through V = span{1, rho, sigma}.
Near u = 0 the raw columns (1, e^{l1 u}, e^{l2 u}) are almost collinear and
the cross products d_j lose accuracy (observed 3e-12 already at n = 32,
paper M numerics, README note 2). We therefore use a local basis of the
same space built by divided differences:

  EP: f1(u) = expm1(l1 u)/l1                                  ~ u
      f2(u) = (expm1(l2 u)/l2 - expm1(l1 u)/l1)/(l2 - l1)     ~ u^2/2
  ET: rho(u)   = e^{-mu u} cos(gamma u) - 1   (expm1 form, no cancellation)
      sigma(u) = e^{-mu u} sin(gamma u)

`dphi_ds(t, deriv, name)` returns the derivative of this parametrisation with
respect to a shape parameter; it is the input d_s phi of eq:ds-omega
(paper M, P5), valid for any smooth parametrisation of V_s (S1, S2).

TE = (1, t, e^{-l t}) is deliberately NOT provided (year-2 object).
"""
from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
from torch import Tensor

from .generating import GeneratingFunction

__all__ = ["LocalTrig", "LocalHyp", "ExpRates", "DampedTrig", "local_frame_phi"]

_SERIES_X = 0.5
_NTERMS = 10
# EP / ET: series kernels on intervals with lambda*h below this value (the plain forms lose
# ~eps/(lambda h), i.e. <= 2e-14 above it); larger intervals keep the plain forms bitwise.
_EXP_SERIES_H = 0.02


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


def trig_kernel_stable(g: Tensor, w: Tensor, d: int) -> Tensor:
    """Kernel of T_gamma: 2 sin^2(gw/2)/g^2, sin(gw)/g, cos(gw) for d = 0, 1, 2; values are the closed
    forms, autograd derivatives for |g w| < 0.5 are those of the Taylor series (no cancellation)."""
    x = g * w
    if d == 2:
        return torch.cos(x)
    small = x.abs() < _SERIES_X
    xs2 = torch.where(small, x, torch.zeros_like(x)) ** 2
    if d == 1:
        return _grad_via_series(torch.sin(x) / g, w * _series(xs2, _F1_TRIG), small)
    return _grad_via_series(2.0 * torch.sin(0.5 * x) ** 2 / (g * g), w * w * _series(xs2, _F2_TRIG), small)


class _LocalFrame(GeneratingFunction):
    """Common code of LocalTrig / LocalHyp."""

    hyp = False
    shift_invariant = True
    _name = "gamma"
    _names = ("gamma",)

    def __init__(self, lam: float, trainable: bool = False, dtype: torch.dtype = torch.float64):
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

    def wronskian_bound(self, lo, hi):
        """W = c(x)^2 -+ s(x)^2 = 1 identically (x = lambda u): the frame is used in the local coordinate
        u of each interval, so the Wronskian is checked there, not at the global t (where sinh/cosh of
        the global frame overflow and a numerical check rejects admissible kappa*h, review NU-02)."""
        return (1, 1.0)


class LocalTrig(_LocalFrame):
    """T_gamma in the frame (1, sin(gu)/g, 2 sin^2(gu/2)/g^2); same space as (1, sin gu, cos gu)."""
    family = "T"
    hyp = False
    _name = "gamma"
    _names = ("gamma",)

    GH_MARGIN = 0.05

    def step_check(self, h_max):
        """Same admissibility rule as ``Trig``: gamma*h_max <= 2*pi - GH_MARGIN."""
        gh = float(self.gamma.detach()) * float(h_max)
        if gh > 2.0 * math.pi - self.GH_MARGIN:
            return (f"LocalTrig: gamma*h_max = {gh:.6g} > 2*pi - {self.GH_MARGIN:g}; the basis is "
                    f"degenerate at gamma*h = 2*pi*m (chain denominators vanish)")
        return None

    def _grid_step_check(self, steps):
        from ._families import _trig_interval_check

        return (super()._grid_step_check(steps)
                or _trig_interval_check("LocalTrig", float(self.gamma.detach()), steps.tolist(), parameter="gamma"))


class LocalHyp(_LocalFrame):
    """H_{kappa,kappa} in the frame (1, sinh(ku)/k, 2 sinh^2(ku/2)/k^2)."""
    family = "H"
    hyp = True
    _name = "kappa"
    _names = ("kappa",)

    # Read-only aliases: code written for Hyp reads gen.p / gen.q (p = q = kappa).
    @property
    def p(self) -> Tensor:
        return self.kappa

    @property
    def q(self) -> Tensor:
        return self.kappa


def _phi1_dd(z1: Tensor, z2: Tensor) -> Tensor:
    """Divided difference [z1, z2] phi_1, phi_1(z) = expm1(z)/z = sum_k z^k/(k+1)!, for small |z|.

    = sum_{k>=1} h_{k-1}(z1, z2)/(k+1)!, h_k complete homogeneous (h_0 = 1, h_k = z2 h_{k-1} + z1^k).
    """
    hk, zk, acc = torch.ones_like(z1), torch.ones_like(z1), torch.zeros_like(z1)
    for k in range(1, 2 * _NTERMS + 1):
        acc = acc + hk * (1.0 / math.factorial(k + 1))
        zk = zk * z1
        hk = z2 * hk + zk
    return acc


def _phi1_complex(z: Tensor) -> Tensor:
    """phi_1(z) = sum_k z^k/(k+1)! (complex z, small |z|)."""
    acc = torch.zeros_like(z)
    for k in range(2 * _NTERMS, -1, -1):
        acc = acc * z + 1.0 / math.factorial(k + 1)
    return acc


def _param(module: nn.Module, name: str, val: float, dtype, trainable: bool) -> None:
    v = torch.as_tensor(float(val), dtype=dtype)
    if trainable:
        module.register_parameter(name, nn.Parameter(v))
    else:
        module.register_buffer(name, v)


class ExpRates(GeneratingFunction):
    """EP: phi = (1, f1, f2) spanning {1, e^{l1 t}, e^{l2 t}}; W = e^{(l1 + l2) t} != 0 everywhere.

    Kernels: K = f2 (and f2') of the local coordinate. For max |l| h < 0.02 they are evaluated without
    cancellation (f2 = w^2 [l1 w, l2 w] phi_1, f2' = e^{l1 w} expm1((l2 - l1) w)/(l2 - l1)); the plain
    divided difference lost accuracy like eps/(lambda h) at small lambda*h (review NU-05).
    """

    family = "EP"
    shift_invariant = True

    def __init__(self, l1: float, l2: float, trainable: bool = False,
                 dtype: torch.dtype = torch.float64):
        super().__init__()
        if l1 == 0 or l2 == 0 or l1 == l2:
            raise ValueError(f"EP requires l1 != l2, both nonzero; got {l1}, {l2}")
        _param(self, "l1", l1, dtype, trainable)
        _param(self, "l2", l2, dtype, trainable)

    def _lam(self, t: Tensor):
        return (self.l1.to(dtype=t.dtype, device=t.device),
                self.l2.to(dtype=t.dtype, device=t.device))

    def phi(self, t: Tensor, deriv: int = 0) -> Tensor:
        l1, l2 = self._lam(t)
        dl = l2 - l1
        z = torch.zeros_like(t)
        if deriv == 0:
            g1, g2 = torch.expm1(l1 * t) / l1, torch.expm1(l2 * t) / l2
            return torch.stack([torch.ones_like(t), g1, (g2 - g1) / dl], dim=-1)
        e1, e2 = torch.exp(l1 * t), torch.exp(l2 * t)
        if deriv == 1:
            return torch.stack([z, e1, (e2 - e1) / dl], dim=-1)
        if deriv == 2:
            return torch.stack([z, l1 * e1, (l2 * e2 - l1 * e1) / dl], dim=-1)
        raise ValueError(f"deriv must be 0, 1 or 2, got {deriv}")

    def dphi_ds(self, t: Tensor, deriv: int, name: str) -> Tensor:
        """d/ds of phi^{(deriv)}(t), s in {'l1', 'l2'}, deriv in {0, 1}."""
        l1, l2 = self._lam(t)
        dl = l2 - l1
        z = torch.zeros_like(t)
        e1, e2 = torch.exp(l1 * t), torch.exp(l2 * t)
        if deriv == 0:
            g1, g2 = torch.expm1(l1 * t) / l1, torch.expm1(l2 * t) / l2
            f2 = (g2 - g1) / dl
            if name == "l1":
                dg1 = (t * e1 - g1) / l1
                return torch.stack([z, dg1, (f2 - dg1) / dl], dim=-1)
            if name == "l2":
                dg2 = (t * e2 - g2) / l2
                return torch.stack([z, z, (dg2 - f2) / dl], dim=-1)
        elif deriv == 1:
            f2p = (e2 - e1) / dl
            if name == "l1":
                return torch.stack([z, t * e1, (f2p - t * e1) / dl], dim=-1)
            if name == "l2":
                return torch.stack([z, z, (t * e2 - f2p) / dl], dim=-1)
        raise ValueError(f"EP: unsupported (deriv={deriv}, name={name!r})")

    def shape_params(self) -> Dict[str, Tensor]:
        return {"l1": self.l1, "l2": self.l2}

    def _stable(self, w: Tensor, h: Tensor, d: int, generic: Tensor) -> Tensor:
        if d == 2:
            return generic
        l1, l2 = self._lam(w)
        small = torch.maximum(l1.abs(), l2.abs()) * h < _EXP_SERIES_H
        ws = torch.where(small, w, torch.zeros_like(w))
        if d == 0:
            s = ws * ws * _phi1_dd(l1 * ws, l2 * ws)
        else:
            s = torch.exp(l1 * ws) * torch.expm1((l2 - l1) * ws) / (l2 - l1)
        return torch.where(small, s, generic)

    def kernels(self, l, r, u, v, deriv):
        KL, KR = super().kernels(l, r, u, v, deriv)
        sg = (-1.0) ** deriv
        h = r - l
        return self._stable(u, h, deriv, KL), self._stable(-v, h, deriv, KR * sg) * sg

    def wronskian_log_bound(self, lo, hi):
        s = float(self.l1.detach()) + float(self.l2.detach())
        return (1, min(s * lo, s * hi))


class DampedTrig(GeneratingFunction):
    """ET: phi = (1, e^{-mu t}cos(gamma t) - 1, e^{-mu t} sin(gamma t)), gamma > 0.

    W = gamma (mu^2 + gamma^2) e^{-2 mu t}. Kernels K = -gamma rho - mu sigma and K' for |r| h < 0.02
    (r = -mu + i gamma) in the forms (mu^2 + gamma^2) w Im phi_1(r w) and (mu^2 + gamma^2) e^{-mu w}
    sin(gamma w), without the O(w) cancellation (eps/(lambda h) at small lambda*h, review NU-05).
    """

    family = "ET"
    shift_invariant = True

    def __init__(self, mu: float, gamma: float, trainable: bool = False,
                 dtype: torch.dtype = torch.float64):
        super().__init__()
        if not gamma > 0:
            raise ValueError(f"ET requires gamma > 0, got {gamma}")
        _param(self, "mu", mu, dtype, trainable)
        _param(self, "gamma", gamma, dtype, trainable)

    def _prm(self, t: Tensor):
        mu = self.mu.to(dtype=t.dtype, device=t.device)
        g = self.gamma.to(dtype=t.dtype, device=t.device)
        return mu, g, torch.exp(-mu * t), torch.cos(g * t), torch.sin(g * t)

    def phi(self, t: Tensor, deriv: int = 0) -> Tensor:
        mu, g, e, c, s = self._prm(t)
        z = torch.zeros_like(t)
        if deriv == 0:
            rho = torch.expm1(-mu * t) * c - 2.0 * torch.sin(0.5 * g * t) ** 2
            return torch.stack([torch.ones_like(t), rho, e * s], dim=-1)
        if deriv == 1:
            return torch.stack([z, e * (-mu * c - g * s), e * (-mu * s + g * c)], dim=-1)
        if deriv == 2:
            a, b = mu * mu - g * g, 2.0 * mu * g
            return torch.stack([z, e * (a * c + b * s), e * (a * s - b * c)], dim=-1)
        raise ValueError(f"deriv must be 0, 1 or 2, got {deriv}")

    def dphi_ds(self, t: Tensor, deriv: int, name: str) -> Tensor:
        """d/ds of phi^{(deriv)}(t), s in {'mu', 'gamma'}, deriv in {0, 1}."""
        mu, g, e, c, s = self._prm(t)
        z = torch.zeros_like(t)
        if deriv == 0:
            if name == "mu":
                return torch.stack([z, -t * e * c, -t * e * s], dim=-1)
            if name == "gamma":
                return torch.stack([z, -t * e * s, t * e * c], dim=-1)
        elif deriv == 1:
            if name == "mu":
                return torch.stack([z, e * (t * (mu * c + g * s) - c),
                                    e * (t * (mu * s - g * c) - s)], dim=-1)
            if name == "gamma":
                return torch.stack([z, e * (mu * t * s - s - g * t * c),
                                    e * (-mu * t * c + c - g * t * s)], dim=-1)
        raise ValueError(f"ET: unsupported (deriv={deriv}, name={name!r})")

    def shape_params(self) -> Dict[str, Tensor]:
        return {"mu": self.mu, "gamma": self.gamma}

    def _stable(self, w: Tensor, h: Tensor, d: int, generic: Tensor) -> Tensor:
        if d == 2:
            return generic
        mu = self.mu.to(dtype=w.dtype, device=w.device)
        g = self.gamma.to(dtype=w.dtype, device=w.device)
        r2 = mu * mu + g * g
        small = torch.sqrt(r2) * h < _EXP_SERIES_H
        ws = torch.where(small, w, torch.zeros_like(w))
        if d == 0:
            z = torch.complex(-mu * ws, g * ws)
            s = r2 * ws * torch.imag(_phi1_complex(z))
        else:
            s = r2 * torch.exp(-mu * ws) * torch.sin(g * ws)
        return torch.where(small, s, generic)

    def kernels(self, l, r, u, v, deriv):
        KL, KR = super().kernels(l, r, u, v, deriv)
        sg = (-1.0) ** deriv
        h = r - l
        return self._stable(u, h, deriv, KL), self._stable(-v, h, deriv, KR * sg) * sg

    def wronskian_log_bound(self, lo, hi):
        mu, g = float(self.mu.detach()), float(self.gamma.detach())
        return (1, math.log(g * (mu * mu + g * g)) - 2.0 * max(mu * lo, mu * hi))

    GH_MARGIN = 0.05

    def step_check(self, h_max):
        """Reject local resonance and apply the ``Trig`` step bound in the nearly undamped regime."""
        from ._families import _trig_interval_check, _undamped_step_check
        gamma, h = float(self.gamma.detach()), float(h_max)
        return (_trig_interval_check("DampedTrig", gamma, (h,))
                or _undamped_step_check("DampedTrig", float(self.mu.detach()), gamma, h, self.GH_MARGIN))

    def _grid_step_check(self, steps):
        from ._families import _trig_interval_check
        return (super()._grid_step_check(steps)
                or _trig_interval_check("DampedTrig", float(self.gamma.detach()), steps.tolist()))
