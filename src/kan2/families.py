"""Экспоненциальные семейства: H_{p,q}, EP_{p,q}, TE_lambda, ET_{alpha,beta}.

Ядра -- через E_k(z,s)=e^{-s}phi_k(z) (`_phi.ephi`), см. docs/kan2/algorithms/algorithm-spec.md §2.
Переполнения нет: в K_L показатели <= 0, в K_R масштаб s >= Re z.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from ._phi import ephi
from .generating import GeneratingFunction, _stack

__all__ = ["Hyp", "ExpPair", "TExp", "ExpTrig"]


def _chm1(z: Tensor) -> Tensor:
    """ch z - 1 = 2 sh^2(z/2) (no cancellation)."""
    return 2.0 * torch.sinh(0.5 * z) ** 2


def _shmz(z: Tensor) -> Tensor:
    """sh z - z: series sum_{m=1}^{11} z^{2m+1}/(2m+1)! for |z| < 1, else direct."""
    small = z.abs() < 1.0
    zs = torch.where(small, z, torch.zeros_like(z))
    z2 = zs * zs
    acc = torch.full_like(z, 1.0 / math.factorial(23))
    for m in range(10, 0, -1):
        acc = acc * z2 + 1.0 / math.factorial(2 * m + 1)
    zd = torch.where(small, torch.ones_like(z), z)
    return torch.where(small, acc * z2 * zs, torch.sinh(zd) - zd)


class Hyp(GeneratingFunction):
    """H_{p,q}: (1, sh pt, ch qt), 0 < p <= q.

    p == q: инвариантно к сдвигу, замкнутые ядра (норм. e^{-kh}).
    p != q: НЕ инвариантно (thm:L1 первой статьи) -- глобальные координаты, но ядро
    K = d(x0).(phi(x0+w) - phi(x0) - w phi'(x0)) считается по формулам сложения
    без сокращения O(1)-величин (находка F1 валидации r1: общий путь терял
    eps/h^2); переполнение ch(q t) при больших |q t| не устранено.
    """

    family = "H"

    def __init__(self, p: float, q: float, trainable: bool = False):
        super().__init__()
        if not (0 < p <= q):
            raise ValueError("Hyp: 0 < p <= q required")
        self._reg("p", p, trainable)
        self._reg("q", q, trainable)
        self.shift_invariant = bool(float(p) == float(q))

    def phi(self, t, deriv=0):
        p, q = self.p, self.q
        o, z = torch.ones_like(t), torch.zeros_like(t)
        sp, cp = torch.sinh(p * t), torch.cosh(p * t)
        sq, cq = torch.sinh(q * t), torch.cosh(q * t)
        return [_stack(o, sp, cq), _stack(z, p * cp, q * sq),
                _stack(z, p * p * sp, q * q * cq)][deriv]

    def _k(self, w, h, d):
        k = self.p
        if d == 0:
            return 0.5 * torch.exp(k * (w - h)) * torch.expm1(-k * w) ** 2 / (k * k)
        if d == 1:
            return -0.5 * torch.exp(k * (w - h)) * torch.expm1(-2 * k * w) / k
        return 0.5 * (torch.exp(k * (w - h)) + torch.exp(-k * (w + h)))

    def _delta(self, x0, w, d):
        """(rho, sigma) parts of phi(x0+w)-phi(x0)-w phi'(x0) (d=0), phi'(x0+w)-phi'(x0)
        (d=1), phi''(x0+w) (d=2): addition formulas, _chm1, _shmz."""
        p, q = self.p, self.q
        sp, cp = torch.sinh(p * x0), torch.cosh(p * x0)
        sq, cq = torch.sinh(q * x0), torch.cosh(q * x0)
        if d == 0:
            return (sp * _chm1(p * w) + cp * _shmz(p * w),
                    cq * _chm1(q * w) + sq * _shmz(q * w))
        if d == 1:
            return (p * (cp * _chm1(p * w) + sp * torch.sinh(p * w)),
                    q * (sq * _chm1(q * w) + cq * torch.sinh(q * w)))
        return p * p * torch.sinh(p * (x0 + w)), q * q * torch.cosh(q * (x0 + w))

    def _kglob(self, x0, w, d):
        """d(x0).Delta_d, d(x0) = phi(x0) x phi'(x0) = (*, -q sh qx0, p ch px0)."""
        dr, ds = self._delta(x0, w, d)
        return -self.q * torch.sinh(self.q * x0) * dr + self.p * torch.cosh(self.p * x0) * ds

    def kernels(self, l, r, u, v, deriv):
        if not self.shift_invariant:   # p != q: global frame, stable form (F1)
            return self._kglob(l, u, deriv), self._kglob(r, -v, deriv) * (-1.0) ** deriv
        h = r - l
        return self._k(u, h, deriv), self._k(v, h, deriv)

    def chain_column(self, s0, g):
        """p == q: a_j = (1, sh(pm), ch(pm))/ch(pg/2), m = s0+g/2 (no cancellation)."""
        k = self.p
        m, c = s0 + 0.5 * g, torch.cosh(0.5 * k * g)
        return _stack(torch.ones_like(s0), torch.sinh(k * m) / c, torch.cosh(k * m) / c)

    def shape_params(self):
        return {"p": self.p, "q": self.q}

    def scale(self):
        return self.q

    def wronskian_bound(self, lo, hi):
        p, q = float(self.p.detach()), float(self.q.detach())
        return (1, p * q * q)


class ExpPair(GeneratingFunction):
    """EP_{p,q}: (1, e^{-pt}, e^{-qt}), 0 < p < q. W = -pq(q-p)e^{-(p+q)t}."""

    family = "EP"
    shift_invariant = True

    def __init__(self, p: float, q: float, trainable: bool = False):
        super().__init__()
        if not (0 < p < q):
            raise ValueError("ExpPair: 0 < p < q required")
        self._reg("p", p, trainable)
        self._reg("q", q, trainable)

    def phi(self, t, deriv=0):
        p, q = self.p, self.q
        o, z = torch.ones_like(t), torch.zeros_like(t)
        ep, eq = torch.exp(-p * t), torch.exp(-q * t)
        return [_stack(o, ep, eq), _stack(z, -p * ep, -q * eq),
                _stack(z, p * p * ep, q * q * eq)][deriv]

    def kernels(self, l, r, u, v, deriv):
        p, q = self.p, self.q
        h = r - l
        dq = q - p
        z0 = torch.zeros_like(u)
        sh = q * h
        if deriv == 0:
            # phi_2 form cancels u - u at large p*u (loss ~ p*u); there use
            # K_L = ((1-e^{-pu})/p - (1-e^{-qu})/q)/dq
            KLs = u * u * (q * ephi(2, -q * u, z0) - p * ephi(2, -p * u, z0)) / dq
            KLl = (torch.expm1(-q * u) / q - torch.expm1(-p * u) / p) / dq
            KL = torch.where(p * u < 1, KLs, KLl)
            KR = v * v * (q * ephi(2, q * v, sh) - p * ephi(2, p * v, sh)) / dq
        elif deriv == 1:
            # (e^{-pu}-e^{-qu})/dq and e^{-qh}(e^{qv}-e^{pv})/dq without the
            # cancellation 1/h - 1/h of the phi_1 form (lost e^{-ph} tails, step 2)
            KL = -torch.exp(-p * u) * torch.expm1(-dq * u) / dq
            # e^{-qh}(e^{qv}-e^{pv}) = -e^{q(v-h)} expm1(-dq v); the old form
            # e^{pv-qh} expm1(dq v) gave 0*inf=nan at dq*h > 709 (cache Q'_k)
            KR = -torch.exp(q * (v - h)) * torch.expm1(-dq * v) / dq
        else:
            KL = (q * torch.exp(-q * u) - p * torch.exp(-p * u)) / dq
            KR = (q * torch.exp(q * (v - h)) - p * torch.exp(p * v - q * h)) / dq
        return KL, KR

    def chain_column(self, s0, g):
        """Stable a_j ~ d(s0) x d(s0+g), first component 1 (docs/kan2/algorithms/stable-chain-columns.md)."""
        p, q = self.p, self.q
        dq = q - p
        den = torch.expm1(-dq * g)
        c2 = dq * torch.exp(-p * s0) * torch.expm1(-q * g) / (q * den)
        c3 = dq * torch.exp(-q * s0 - dq * g) * torch.expm1(-p * g) / (p * den)
        col = _stack(torch.ones_like(s0), c2, c3)
        if not bool(torch.isfinite(col).all()):
            # a_{k-2} in the frame of x_k has components ~e^{p h_{k-1}} (true size)
            raise FloatingPointError(
                "ExpPair.chain_column: column a_{k-2} has components ~exp(p*h) in the "
                f"local frame; max p*h = {float((p * g).detach().max()):.4g} exceeds the "
                "float64 range (~709). Basis values omega_j are not affected.")
        return col

    def shape_params(self):
        return {"p": self.p, "q": self.q}

    def scale(self):
        return self.q

    def wronskian_bound(self, lo, hi):
        p, q = float(self.p.detach()), float(self.q.detach())
        return (-1, p * q * (q - p) * math.exp(-(p + q) * hi))

    def wronskian_log_bound(self, lo, hi):
        """log form: no underflow at (p+q)*hi > 745."""
        p, q = float(self.p.detach()), float(self.q.detach())
        return (-1, math.log(p * q * (q - p)) - (p + q) * hi)


class TExp(GeneratingFunction):
    """TE_lambda: (1, t, e^{-lambda t}), W = lambda^2 e^{-lambda t}."""

    family = "TE"
    shift_invariant = True

    def __init__(self, lam: float, trainable: bool = False):
        super().__init__()
        if not lam > 0:
            raise ValueError("TExp: lambda > 0 required")
        self._reg("lam", lam, trainable)

    def phi(self, t, deriv=0):
        lam = self.lam
        o, z = torch.ones_like(t), torch.zeros_like(t)
        e = torch.exp(-lam * t)
        return [_stack(o, t, e), _stack(z, o, -lam * e),
                _stack(z, z, lam * lam * e)][deriv]

    def kernels(self, l, r, u, v, deriv):
        lam = self.lam
        h = r - l
        z0 = torch.zeros_like(u)
        if deriv == 0:
            return u * u * ephi(2, -lam * u, z0), v * v * ephi(2, lam * v, lam * h)
        if deriv == 1:
            return u * ephi(1, -lam * u, z0), v * ephi(1, lam * v, lam * h)
        return torch.exp(-lam * u), torch.exp(lam * (v - h))

    def chain_column(self, s0, g):
        """Stable a_j = (1, s0+(1-B(z))/lam, e^{-lam s0} B(z)), B(z)=z/(e^z-1), z=lam g."""
        lam = self.lam
        z = lam * g
        om = -torch.expm1(-z)                       # 1 - e^{-z}
        c2 = s0 + g * z * ephi(2, z, z) / om        # (1-B(z))/lam = g z e^{-z}phi_2(z)/(1-e^{-z})
        c3 = z * torch.exp(-lam * (s0 + g)) / om    # e^{-lam s0} B(z)
        return _stack(torch.ones_like(s0), c2, c3)

    def shape_params(self):
        return {"lam": self.lam}

    def scale(self):
        return self.lam

    def wronskian_bound(self, lo, hi):
        lam = float(self.lam.detach())
        return (1, lam * lam * math.exp(-lam * hi))

    def wronskian_log_bound(self, lo, hi):
        lam = float(self.lam.detach())
        return (1, 2 * math.log(lam) - lam * hi)


class ExpTrig(GeneratingFunction):
    """ET: (1, e^{-at}cos bt, e^{-at}sin bt), a>=0, b>0. W = b(a^2+b^2)e^{-2at}."""

    family = "ET"
    shift_invariant = True

    def __init__(self, alpha: float, beta: float, trainable: bool = False):
        super().__init__()
        if not (alpha >= 0 and beta > 0):
            raise ValueError("ExpTrig: alpha >= 0, beta > 0 required")
        self._reg("alpha", alpha, trainable)
        self._reg("beta", beta, trainable)

    def phi(self, t, deriv=0):
        a, b = self.alpha, self.beta
        e = torch.exp(-a * t)
        c, s = e * torch.cos(b * t), e * torch.sin(b * t)
        o, z = torch.ones_like(t), torch.zeros_like(t)
        if deriv == 0:
            return _stack(o, c, s)
        if deriv == 1:
            return _stack(z, -a * c - b * s, -a * s + b * c)
        aa, bb = a * a - b * b, 2 * a * b
        return _stack(z, aa * c + bb * s, aa * s - bb * c)

    def kernels(self, l, r, u, v, deriv):
        a, b = self.alpha, self.beta
        h = r - l
        if deriv == 0:
            rl = torch.complex(-a + 0 * u, b + 0 * u)
            rr = torch.complex(a + 0 * v, b + 0 * v)
            KL = u * u * torch.imag(rl * ephi(2, rl * u, torch.zeros_like(u))) / b
            KR = v * v * torch.imag(rr * ephi(2, rr * v, a * h)) / b
            return KL, KR
        el, er = torch.exp(-a * u), torch.exp(a * (v - h))
        if deriv == 1:
            return el * torch.sin(b * u) / b, er * torch.sin(b * v) / b
        return (el * (torch.cos(b * u) - (a / b) * torch.sin(b * u)),
                er * (torch.cos(b * v) + (a / b) * torch.sin(b * v)))

    def shape_params(self):
        return {"alpha": self.alpha, "beta": self.beta}

    def scale(self):
        return torch.sqrt(self.alpha ** 2 + self.beta ** 2)

    def wronskian_bound(self, lo, hi):
        a, b = float(self.alpha.detach()), float(self.beta.detach())
        return (1, b * (a * a + b * b) * math.exp(-2 * a * hi))

    def wronskian_log_bound(self, lo, hi):
        a, b = float(self.alpha.detach()), float(self.beta.detach())
        return (1, math.log(b * (a * a + b * b)) - 2 * a * hi)
