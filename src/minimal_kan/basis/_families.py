"""Exponential families with closed-form kernels: H_{p,q}, EP_{p,q}, TE_lambda, ET_{alpha,beta}.

Kernels use E_k(z, s) = e^{-s} phi_k(z) (``_phi.ephi``), docs/algorithms/basis-algorithm.md sec. 2.
No overflow: exponents in K_L are <= 0, in K_R the scale s >= Re z.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from ._phi import ephi
from .generating import GeneratingFunction, _stack

__all__ = ["Hyp", "ExpPair", "TExp", "ExpTrig"]


def _em1z(z: Tensor) -> Tensor:
    """e^z - 1 - z: series sum_{m=2}^{20} z^m/m! for |z| < 1, else expm1(z) - z."""
    small = z.abs() < 1.0
    zs = torch.where(small, z, torch.zeros_like(z))
    acc = torch.full_like(z, 1.0 / math.factorial(20))
    for m in range(19, 1, -1):
        acc = acc * zs + 1.0 / math.factorial(m)
    zd = torch.where(small, torch.zeros_like(z), z)
    return torch.where(small, acc * zs * zs, torch.expm1(zd) - zd)


class Hyp(GeneratingFunction):
    """H_{p,q}: (1, sh pt, ch qt), 0 < p <= q.

    p == q (fixed shape): shift-invariant, closed-form kernels (normalized by e^{-kh}).
    Trainable p, q: always the global frame below (``shift_invariant`` is decided on every call from
    the current p, q and their trainability), so the basis follows any step of p or q and autograd
    gives both partial derivatives (the closed p == q kernels depend on p only).
    p != q: NOT shift-invariant (thm:L1 of the first paper) -- use global coordinates.
    The kernel K = d(x0).(phi(x0+w) - phi(x0) - w phi'(x0)) is expanded into four terms
    e^{(+-p +-q) x0} G(w), each G evaluated without cancellation (E(z) = e^z - 1 - z, `_em1z`;
    p E(qw) - q E(pw), `_fdiff`): neither O(1) terms (validation r1, finding F1)
    nor terms ~e^{q|w|} are lost (review 2026-11-10: the direct sh*(ch-1) + ch*(sh-z) form gave
    errors of 1e-3 at q h = 30 and 1e4 at q h = 50). At x0 the kernel is normalized by
    e^{-(p+q)|x0|} (kernel normalization is arbitrary): no overflow even for q|x| > 700.
    Basis values agree with reference_mp to 1e-14 for q h <= 50, p/q in [0.1, 0.9]
    (tests/library/basis).
    """

    family = "H"
    SHAPE_GRAD_MIN_LH = 1e-4     # trainable: use LocalHyp (p == q) at smaller q*h

    def __init__(self, p: float, q: float, trainable: bool = False, dtype=torch.float64):
        super().__init__()
        if not (0 < p <= q):
            raise ValueError("Hyp: 0 < p <= q required")
        self._reg("p", p, trainable, dtype)
        self._reg("q", q, trainable, dtype)

    @property
    def shift_invariant(self) -> bool:
        """True only for a fixed shape with p == q (current values, checked on every call)."""
        if self.p.requires_grad or self.q.requires_grad:
            return False
        return bool(float(self.p) == float(self.q))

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

    def _fdiff(self, w):
        """F(w) = p E(q w) - q E(p w) = p e^{qw} - q e^{pw} + (q - p), E(z) = e^z - 1 - z.

        |q w| < 1: series p q w sum_{m>=2} ((qw)^{m-1} - (pw)^{m-1}) / m! (no cancellation);
        otherwise the closed form (the p q w terms cancel exactly, no loss ~ q|w|).
        """
        p, q = self.p, self.q
        small = (q * w).abs() < 1.0
        ws = torch.where(small, w, torch.zeros_like(w))
        a, b = q * ws, p * ws
        # sum_{m>=2} (a^{m-1} - b^{m-1})/m! = (a - b) sum_{m>=2} h_{m-1}/m!,
        # h_k = sum_{i<k} a^i b^{k-1-i} (h_1 = 1, h_k = a h_{k-1} + b^{k-1}).
        hk, bk, acc = torch.ones_like(w), torch.ones_like(w), torch.zeros_like(w)
        for m in range(2, 26):
            acc = acc + hk * (1.0 / math.factorial(m))
            bk = bk * b
            hk = a * hk + bk
        wl = torch.where(small, torch.zeros_like(w), w)
        big = p * torch.exp(q * wl) - q * torch.exp(p * wl) + (q - p)
        return torch.where(small, p * q * ws * ((q - p) * ws) * acc, big)

    def _kglob(self, x0, w, d):
        """d(x0).(phi^{(d)}(x0+w) - Taylor part) times e^{-(p+q)|x0|}, d(x0) = phi(x0) x phi'(x0).

        With e^{+-p x0}, e^{+-q x0} the kernel is a sum of four products
        e^{(+-p +-q) x0} G(w); each G is evaluated without cancellation and each
        exponential prefactor is scaled to <= 1/4 (no overflow, no O(1) or e^{s|w|}
        cancellation -- the old form sh*(ch-1) + ch*(sh-z) lost ~e^{qh}, review 2026-11-10).
        """
        p, q = self.p, self.q
        a = x0.abs()
        s = p + q
        cpp = 0.25 * torch.exp(s * (x0 - a))            # e^{(p+q)x0}
        cmm = 0.25 * torch.exp(-s * (x0 + a))           # e^{-(p+q)x0}
        cpm = 0.25 * torch.exp((p - q) * x0 - s * a)    # e^{(p-q)x0}
        cmp = 0.25 * torch.exp((q - p) * x0 - s * a)    # e^{(q-p)x0}
        if d == 0:
            return (cpp * self._fdiff(w) + cmm * self._fdiff(-w)
                    + cpm * (q * _em1z(p * w) + p * _em1z(-q * w))
                    + cmp * (q * _em1z(-p * w) + p * _em1z(q * w)))
        pq = p * q
        if d == 1:
            dq = (q - p) * w
            return pq * (cpp * torch.exp(p * w) * torch.expm1(dq)
                         + cmm * torch.exp(-q * w) * torch.expm1(dq)
                         + cpm * torch.exp(-q * w) * torch.expm1(s * w)
                         + cmp * torch.exp(-p * w) * torch.expm1(s * w))
        return pq * (cpp * (q * torch.exp(q * w) - p * torch.exp(p * w))
                     + cmm * (q * torch.exp(-q * w) - p * torch.exp(-p * w))
                     + cpm * (p * torch.exp(p * w) + q * torch.exp(-q * w))
                     + cmp * (p * torch.exp(-p * w) + q * torch.exp(q * w)))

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
    SHAPE_GRAD_MIN_LH = 1e-4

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
        """Stable a_j ~ d(s0) x d(s0+g), first component 1 (docs/algorithms/stable-chain-columns.md)."""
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


def _trig_interval_check(name: str, beta: float, steps, parameter: str = "beta"):
    for h in steps:
        phase = beta * h
        # When sin(beta*h) vanishes, the two local kernels are dependent modulo constants.
        if (math.isfinite(phase) and abs(phase) >= math.pi / 2
                and abs(math.remainder(phase, math.pi)) <= 8 * math.ulp(phase)):
            return (f"{name}: {parameter}*h = {phase:.6g} at h = {h:.6g}; "
                    "resonance at a nonzero multiple of pi")
    return None


def _undamped_step_check(name: str, alpha: float, beta: float, h_max: float, margin: float):
    if abs(alpha) * h_max >= margin:
        return None
    bh = beta * h_max
    if bh > 2.0 * math.pi - margin:
        return (f"{name}: |alpha|*h_max = {abs(alpha) * h_max:.3g} (almost undamped) and beta*h_max = "
                f"{bh:.6g} > 2*pi - {margin:g}; the basis is degenerate at beta*h = 2*pi*m")
    return None


class ExpTrig(GeneratingFunction):
    """ET: (1, e^{-at}cos bt, e^{-at}sin bt), a>=0, b>0. W = b(a^2+b^2)e^{-2at}."""

    family = "ET"
    shift_invariant = True
    SHAPE_GRAD_MIN_LH = 1e-4     # trainable: use DampedTrig / LocalTrig at smaller lambda*h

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

    GH_MARGIN = 0.05

    def step_check(self, h_max):
        """Reject local resonance and apply the ``Trig`` step bound in the nearly undamped regime."""
        beta, h = float(self.beta.detach()), float(h_max)
        return (_trig_interval_check("ExpTrig", beta, (h,))
                or _undamped_step_check("ExpTrig", float(self.alpha.detach()), beta, h, self.GH_MARGIN))

    def _grid_step_check(self, steps):
        return (super()._grid_step_check(steps)
                or _trig_interval_check("ExpTrig", float(self.beta.detach()), steps.tolist()))
