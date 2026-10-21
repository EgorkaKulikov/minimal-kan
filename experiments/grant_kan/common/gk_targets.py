# -*- coding: utf-8 -*-
"""Target functions of protocols T-ML-3, T-ML-4, T-ML-6, T-ML-8 (grant-kan, paper ML).

All targets are defined directly on t in [-1, 1]^d (the working segment of the
edges; no affine rescaling of the input) and normalised so that ||f||_inf = 1
on [-1, 1]^d.  The normalising constant is computed once on a dense grid
(1D: 200001 points; 2D: 801 x 801) and stored with the target.

One-dimensional targets carry an analytic derivative f'(t) (needed by T-ML-6);
two-dimensional targets expose the gradient through autograd only.

The formulas are copied verbatim from the protocols (r3/r4):
  f_T        = sin(3t + 0.4)                       (T, gamma* = 3)
  f_T(delta) = sin(3(1 + delta)t + 0.4)            (detunings of T-ML-6)
  f_Tdelta   = sin(3.15t + 0.4)                    (T-ML-4, delta = +5 %)
  f_H        = sinh 3t                             (H, kappa* = 3)
  f_EP       = 0.3 + e^{-t} - 0.6 e^{-3t}          (EP, s* = (p, q) = (1, 3))
  f_ET       = e^{-t} sin(1.4t + 0.4)              (ET, s* = (mu, gamma) = (1, 1.4))
  runge      = 1 / (1 + 25 t^2)
  mixed      = 0.4 t^2 + sin(4t + 4) + 0.3 sinh 3t
  sep2d_harm = sin(4t1 + 4) cos(4t2 + 4)           comp2d_harm = sin(2(t1 + t2) + 4)
  sep2d_harm3= sin 3t1 cos 3t2                     sep2d_exp   = sinh 3t1 cosh 3t2
  comp2d_exp = sinh(1.5(t1 + t2))
  sep2d_et   = e^{-t1} sin(1.4t1 + 0.4) e^{-t2} cos 1.4t2
  comp2d_et  = e^{-u/2} sin(0.7u + 0.4), u = t1 + t2
  add2d_tet  = sin(3t1 + 0.4) + e^{-t2} sin(1.4t2 + 0.4)
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Optional

import torch
from torch import Tensor

__all__ = ["Target", "TARGETS_1D", "TARGETS_2D", "get_target", "f_T_detuned"]


class Target:
    """Normalised target f: [-1, 1]^d -> R.

    __call__(t) takes t of shape (..., d) and returns (...,).
    grad(t) returns (..., d): analytic for d = 1 when given, autograd otherwise.
    """

    def __init__(self, name: str, d: int, f: Callable[..., Tensor],
                 df: Optional[Callable[..., Tensor]] = None, formula: str = ""):
        self.name, self.d, self._f, self._df, self.formula = name, d, f, df, formula
        self.scale = 1.0
        self.scale = 1.0 / self._raw_sup()

    def _raw(self, t: Tensor) -> Tensor:
        if self.d == 1:
            return self._f(t[..., 0])
        return self._f(*[t[..., i] for i in range(self.d)])

    def _raw_sup(self) -> float:
        with torch.no_grad():
            if self.d == 1:
                t = torch.linspace(-1.0, 1.0, 200001, dtype=torch.float64)[:, None]
            else:
                g = torch.linspace(-1.0, 1.0, 801, dtype=torch.float64)
                t = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
            return float(self._raw(t).abs().max())

    def __call__(self, t: Tensor) -> Tensor:
        return self.scale * self._raw(t)

    def grad(self, t: Tensor) -> Tensor:
        if self.d == 1 and self._df is not None:
            return (self.scale * self._df(t[..., 0]))[..., None]
        tt = t.detach().clone().requires_grad_(True)
        y = self(tt).sum()
        (g,) = torch.autograd.grad(y, tt)
        return g

    def info(self) -> Dict[str, object]:
        return {"name": self.name, "d": self.d, "formula": self.formula, "scale": self.scale}


def f_T_detuned(delta: float) -> Target:
    w = 3.0 * (1.0 + delta)
    return Target(f"f_T{delta:+.2f}", 1,
                  lambda t: torch.sin(w * t + 0.4),
                  lambda t: w * torch.cos(w * t + 0.4),
                  f"sin(3(1{delta:+.2f})t + 0.4)")


def _one_d() -> Dict[str, Target]:
    ex, sin, cos = torch.exp, torch.sin, torch.cos
    T = {
        "f_T": Target("f_T", 1, lambda t: sin(3 * t + 0.4), lambda t: 3 * cos(3 * t + 0.4),
                      "sin(3t + 0.4)"),
        "f_Tdelta": Target("f_Tdelta", 1, lambda t: sin(3.15 * t + 0.4),
                           lambda t: 3.15 * cos(3.15 * t + 0.4), "sin(3.15t + 0.4)"),
        "f_H": Target("f_H", 1, lambda t: torch.sinh(3 * t), lambda t: 3 * torch.cosh(3 * t),
                      "sinh 3t"),
        "f_EP": Target("f_EP", 1, lambda t: 0.3 + ex(-t) - 0.6 * ex(-3 * t),
                       lambda t: -ex(-t) + 1.8 * ex(-3 * t), "0.3 + e^{-t} - 0.6 e^{-3t}"),
        "f_ET": Target("f_ET", 1, lambda t: ex(-t) * sin(1.4 * t + 0.4),
                       lambda t: ex(-t) * (1.4 * cos(1.4 * t + 0.4) - sin(1.4 * t + 0.4)),
                       "e^{-t} sin(1.4t + 0.4)"),
        "runge": Target("runge", 1, lambda t: 1.0 / (1.0 + 25 * t * t),
                        lambda t: -50 * t / (1.0 + 25 * t * t) ** 2, "1/(1 + 25t^2)"),
        "mixed": Target("mixed", 1, lambda t: 0.4 * t * t + sin(4 * t + 4) + 0.3 * torch.sinh(3 * t),
                        lambda t: 0.8 * t + 4 * cos(4 * t + 4) + 0.9 * torch.cosh(3 * t),
                        "0.4t^2 + sin(4t + 4) + 0.3 sinh 3t"),
    }
    return T


def _two_d() -> Dict[str, Target]:
    ex, sin, cos = torch.exp, torch.sin, torch.cos
    return {
        "sep2d_harm": Target("sep2d_harm", 2, lambda a, b: sin(4 * a + 4) * cos(4 * b + 4),
                             formula="sin(4t1 + 4) cos(4t2 + 4)"),
        "comp2d_harm": Target("comp2d_harm", 2, lambda a, b: sin(2 * (a + b) + 4),
                              formula="sin(2(t1 + t2) + 4)"),
        "sep2d_harm3": Target("sep2d_harm3", 2, lambda a, b: sin(3 * a) * cos(3 * b),
                              formula="sin 3t1 cos 3t2"),
        "sep2d_exp": Target("sep2d_exp", 2, lambda a, b: torch.sinh(3 * a) * torch.cosh(3 * b),
                            formula="sinh 3t1 cosh 3t2"),
        "comp2d_exp": Target("comp2d_exp", 2, lambda a, b: torch.sinh(1.5 * (a + b)),
                             formula="sinh(1.5(t1 + t2))"),
        "sep2d_et": Target("sep2d_et", 2,
                           lambda a, b: ex(-a) * sin(1.4 * a + 0.4) * ex(-b) * cos(1.4 * b),
                           formula="e^{-t1} sin(1.4t1 + 0.4) e^{-t2} cos 1.4t2"),
        "comp2d_et": Target("comp2d_et", 2,
                            lambda a, b: ex(-(a + b) / 2) * sin(0.7 * (a + b) + 0.4),
                            formula="e^{-u/2} sin(0.7u + 0.4), u = t1 + t2"),
        "add2d_tet": Target("add2d_tet", 2,
                            lambda a, b: sin(3 * a + 0.4) + ex(-b) * sin(1.4 * b + 0.4),
                            formula="sin(3t1 + 0.4) + e^{-t2} sin(1.4t2 + 0.4)"),
    }


TARGETS_1D = _one_d()
TARGETS_2D = _two_d()


def get_target(name: str) -> Target:
    if name in TARGETS_1D:
        return TARGETS_1D[name]
    if name in TARGETS_2D:
        return TARGETS_2D[name]
    if name.startswith("f_T") and name[3:4] in "+-":
        return f_T_detuned(float(name[3:]))
    raise KeyError(name)
