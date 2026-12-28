"""Generating vector functions phi = (1, rho, sigma) and interval kernels (one hierarchy).

All generating spaces of the package derive from ``GeneratingFunction``:

  Poly            (1, t, t^2)                                   -- quadratic B-splines
  Trig(gamma)     (1, sin gt, cos gt)                           -- global frame
  LocalTrig       (1, sin(gt)/g, 2 sin^2(gt/2)/g^2)             -- same space, well conditioned at small g h
  Hyp(p, q)       (1, sinh pt, cosh qt), 0 < p <= q              -- p = q shift-invariant, p != q global frame
  LocalHyp        (1, sinh(kt)/k, 2 sinh^2(kt/2)/k^2)           -- H_{k,k}, well conditioned at small k h
  ExpPair(p, q)   (1, e^{-pt}, e^{-qt}), 0 < p < q
  ExpRates(l1,l2) (1, e^{l1 t}, e^{l2 t}) in a divided-difference frame, any nonzero l1 != l2
  TExp(lam)       (1, t, e^{-lam t})
  ExpTrig(a, b)   (1, e^{-at} cos bt, e^{-at} sin bt), a >= 0
  DampedTrig(mu,g) (1, e^{-mu t} cos gt - 1, e^{-mu t} sin gt), any mu
  ReparamTrig / ReparamHyp  -- bounded trainable shape (``shape.py``)
  Custom          user-supplied rho, sigma

Kernels of an interval I = [l, r], h = r - l: left K_L(u), u = t - l, double zero at l; right K_R(v),
v = r - t, double zero at r; derivatives are taken in their own variable. A kernel is defined up to a
factor constant on the interval. Families with closed-form kernels never evaluate phi outside the
interval; the others use the generic determinant path ``kernels``.
Specification: docs/algorithms/basis-algorithm.md sec. 1-2.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

__all__ = ["GeneratingFunction", "Poly", "Trig", "LocalTrig", "Hyp", "LocalHyp", "ExpPair", "ExpRates",
           "TExp", "ExpTrig", "DampedTrig", "Custom", "local_frame_phi"]


def _shape(val: float, trainable: bool, dtype=torch.float64):
    t = torch.as_tensor(float(val), dtype=dtype)
    return nn.Parameter(t) if trainable else t


class GeneratingFunction(nn.Module):
    """Base class: subclasses define phi() and, when available, closed-form kernels()."""

    order: int = 2
    family: str = "?"
    shift_invariant: bool = False
    _load_revision: int = 0

    def __init__(self) -> None:
        super().__init__()
        self.register_load_state_dict_post_hook(self._bump_load_revision)

    def _bump_load_revision(self, module, incompatible_keys) -> None:
        # A load through one owner also changes the generator seen by its other owners.
        self._load_revision += 1

    def _reg(self, name: str, val: float, trainable: bool, dtype=torch.float64) -> None:
        p = _shape(val, trainable, dtype)
        if isinstance(p, nn.Parameter):
            self.register_parameter(name, p)
        else:
            self.register_buffer(name, p)

    # -- global generating vector function (tests, generic kernel path) -------------------
    def phi(self, t: Tensor, deriv: int = 0) -> Tensor:
        raise NotImplementedError

    def shape_params(self) -> Dict[str, Tensor]:
        return {}

    def is_trainable(self) -> bool:
        return any(p.requires_grad for p in self.parameters())

    def scale(self) -> Optional[Tensor]:
        """Characteristic scale (for lambda*h diagnostics), or None if unavailable."""
        return None

    def wronskian_bound(self, lo: float, hi: float) -> Optional[Tuple[int, float]]:
        """Analytic (sign of W, lower bound on |W|) on [lo,hi]; None if unavailable."""
        return None

    def wronskian_log_bound(self, lo: float, hi: float) -> Optional[Tuple[int, float]]:
        """(sign of W, lower bound on log|W|) on [lo,hi]; None if no analytic bound is available.

        By default, the logarithm of wronskian_bound; families containing e^{-c t}
        override it with an explicit formula (no underflow for large rate*h).
        """
        b = self.wronskian_bound(lo, hi)
        if b is None:
            return None
        sign, low = b
        return sign, (math.log(low) if low > 0 else -math.inf)

    # Trainable families whose shape derivative is taken by autograd through global closed-form kernels
    # set the smallest lambda*h at which it is accurate; below it MinimalSplineBasis warns (review NU-06).
    SHAPE_GRAD_MIN_LH: Optional[float] = None

    def step_check(self, h_max: float) -> Optional[str]:
        """Reason why the chain is degenerate at the largest step h_max, None if fine.

        W != 0 alone does not guarantee a nondegenerate basis: the chain
        denominators can vanish for some steps (Trig at gamma*h = 2*pi*m).
        """
        return None

    def _grid_step_check(self, steps: Tensor) -> Optional[str]:
        return self.step_check(float(steps.max()))

    # -- generic determinant-based kernel path --------------------------------
    def kernels(self, l: Tensor, r: Tensor, u: Tensor, v: Tensor,
                deriv: int) -> Tuple[Tensor, Tensor]:
        """K_L^{(d)}(u), K_R^{(d)}(v). Generic path: d(x)=phi(x) x phi'(x).

        With shift_invariant, use local coordinates (origins at l and r);
        otherwise use global coordinates (as in src/minimal_spline_basis.py with shift=False).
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
        e^{+rate*h} cancellation (docs/algorithms/stable-chain-columns.md).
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
    """Polynomial vector of degree order."""

    family = "B"
    shift_invariant = True

    def __init__(self, order: int = 2):
        super().__init__()
        if type(order) is not int or order < 1:
            raise ValueError("order must be a positive integer")
        self.order = order

    def wronskian_log_bound(self, lo, hi):
        if self.order == 2:
            return super().wronskian_log_bound(lo, hi)
        return 1, sum(math.lgamma(i + 1) for i in range(1, self.order + 1))

    def phi(self, t, deriv=0):
        o, z = torch.ones_like(t), torch.zeros_like(t)
        if self.order != 2:
            if not 0 <= deriv <= self.order:
                raise ValueError("invalid derivative order")
            return torch.stack([z if i < deriv else math.perm(i, deriv) * t.pow(i - deriv)
                                for i in range(self.order + 1)], -1)
        return [_stack(o, t, t * t), _stack(z, o, 2 * t), _stack(z, z, 2 * o)][deriv]

    def kernels(self, l, r, u, v, deriv):
        if self.order != 2:
            power = self.order - deriv
            scale = math.factorial(power)
            return u.pow(power) / scale, v.pow(power) / scale
        if deriv == 0:
            return 0.5 * u * u, 0.5 * v * v
        if deriv == 1:
            return u, v
        return torch.ones_like(u), torch.ones_like(v)

    def wronskian_bound(self, lo, hi):
        return (1, math.prod(math.factorial(i) for i in range(1, self.order + 1)))


class Trig(GeneratingFunction):
    """T_gamma: (1, sin gt, cos gt), W = -g^3. K_L = 2 sin^2(gu/2)/g^2.

    The chain denominators P_k Q'_{k+1} + P'_k Q_{k+1} vanish at gamma*h = 2*pi*m
    (W = -g^3 does not see this), and the basis grows like 1/(2*pi - gamma*h) near
    2*pi. Admissible steps: gamma*h_max <= 2*pi - GH_MARGIN (`step_check`).
    """

    family = "T"
    shift_invariant = True
    GH_MARGIN = 0.05

    def __init__(self, gamma: float, trainable: bool = False, dtype=torch.float64):
        super().__init__()
        if not gamma > 0:
            raise ValueError("Trig: gamma > 0 required")
        self._reg("gamma", gamma, trainable, dtype)

    def phi(self, t, deriv=0):
        g = self.gamma
        s, c = torch.sin(g * t), torch.cos(g * t)
        o, z = torch.ones_like(t), torch.zeros_like(t)
        return [_stack(o, s, c), _stack(z, g * c, -g * s),
                _stack(z, -g * g * s, -g * g * c)][deriv]

    def _k(self, w, d):
        # Values are the closed forms (bitwise); for |g w| < 0.5 their autograd derivatives (in g and w)
        # come from the Taylor series, as in LocalTrig: d/dg of sin(gw)/g cancels like eps/(g w)^2.
        from ._local import trig_kernel_stable
        return trig_kernel_stable(self.gamma, w, d)

    def kernels(self, l, r, u, v, deriv):
        return self._k(u, deriv), self._k(v, deriv)

    def shape_params(self):
        return {"gamma": self.gamma}

    def scale(self):
        return self.gamma

    def wronskian_bound(self, lo, hi):
        return (-1, float(self.gamma.detach()) ** 3)

    def step_check(self, h_max):
        gh = float(self.gamma.detach()) * float(h_max)
        if gh > 2.0 * math.pi - self.GH_MARGIN:
            return (f"Trig: gamma*h_max = {gh:.6g} > 2*pi - {self.GH_MARGIN:g}; the basis is "
                    f"degenerate at gamma*h = 2*pi*m (chain denominators vanish)")
        return None

    def _grid_step_check(self, steps):
        from ._families import _trig_interval_check

        return (super()._grid_step_check(steps)
                or _trig_interval_check("Trig", float(self.gamma.detach()), steps.tolist(), parameter="gamma"))


class Custom(GeneratingFunction):
    """Custom generating vector function: rho, sigma and their derivatives are callables.

    The first component is identically 1 (partition of unity). The caller must prove
    W != 0 on [x_{-2}, x_{n+2}] (docs/math.md);
    the library performs only a numerical check (`check_wronskian`).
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


# The other families live in private modules; they subclass GeneratingFunction above.
from ._families import ExpPair, ExpTrig, Hyp, TExp  # noqa: E402
from ._local import DampedTrig, ExpRates, LocalHyp, LocalTrig, local_frame_phi  # noqa: E402
