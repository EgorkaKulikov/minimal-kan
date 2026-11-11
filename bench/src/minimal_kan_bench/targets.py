"""Target functions on [-1, 1]^d, normalised so that ||f||_inf = 1 (one copy for all experiments).

The formulas and the normalisation (dense grid: 1D 200001 points, 2D 801 x 801) are those of the
synthetic protocols (formerly ``experiments/paper-ml/common/gk_targets.py``); values agree with
that module exactly (tests/bench_pkg/test_targets_metrics.py).

    f_T        = sin(3t + 0.4)                   f_H      = sinh 3t
    f_Tdelta   = sin(3.15t + 0.4)                f_EP     = 0.3 + e^{-t} - 0.6 e^{-3t}
    f_ET       = e^{-t} sin(1.4t + 0.4)          runge    = 1 / (1 + 25 t^2)
    mixed      = 0.4 t^2 + sin(4t + 4) + 0.3 sinh 3t
    sep2d_harm = sin(4t1 + 4) cos(4t2 + 4)       comp2d_harm = sin(2(t1 + t2) + 4)
    sep2d_harm3= sin 3t1 cos 3t2                 sep2d_exp   = sinh 3t1 cosh 3t2
    comp2d_exp = sinh(1.5(t1 + t2))
    sep2d_et   = e^{-t1} sin(1.4t1 + 0.4) e^{-t2} cos 1.4t2
    comp2d_et  = e^{-u/2} sin(0.7u + 0.4), u = t1 + t2
    add2d_tet  = sin(3t1 + 0.4) + e^{-t2} sin(1.4t2 + 0.4)
    f_T+0.05 etc.: detuned sin(3(1 + delta) t + 0.4) (any name f_T<signed delta>)
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import torch
from torch import Tensor

from .registry import REGISTRY

__all__ = ["Target", "get_target", "f_T_detuned", "TARGETS"]


class Target:
    """Normalised target f: [-1, 1]^d -> R; ``__call__`` maps (..., d) to (...,)."""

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
        (g,) = torch.autograd.grad(self(tt).sum(), tt)
        return g

    def info(self) -> Dict[str, object]:
        return {"name": self.name, "d": self.d, "formula": self.formula, "scale": self.scale}


def f_T_detuned(delta: float) -> Target:
    w = 3.0 * (1.0 + delta)
    return Target(f"f_T{delta:+.2f}", 1, lambda t: torch.sin(w * t + 0.4),
                  lambda t: w * torch.cos(w * t + 0.4), f"sin(3(1{delta:+.2f})t + 0.4)")


_SPECS = {
    "f_T": (1, lambda t: torch.sin(3 * t + 0.4), lambda t: 3 * torch.cos(3 * t + 0.4), "sin(3t + 0.4)"),
    "f_Tdelta": (1, lambda t: torch.sin(3.15 * t + 0.4), lambda t: 3.15 * torch.cos(3.15 * t + 0.4),
                 "sin(3.15t + 0.4)"),
    "f_H": (1, lambda t: torch.sinh(3 * t), lambda t: 3 * torch.cosh(3 * t), "sinh 3t"),
    "f_EP": (1, lambda t: 0.3 + torch.exp(-t) - 0.6 * torch.exp(-3 * t),
             lambda t: -torch.exp(-t) + 1.8 * torch.exp(-3 * t), "0.3 + e^{-t} - 0.6 e^{-3t}"),
    "f_ET": (1, lambda t: torch.exp(-t) * torch.sin(1.4 * t + 0.4),
             lambda t: torch.exp(-t) * (1.4 * torch.cos(1.4 * t + 0.4) - torch.sin(1.4 * t + 0.4)),
             "e^{-t} sin(1.4t + 0.4)"),
    "runge": (1, lambda t: 1.0 / (1.0 + 25 * t * t), lambda t: -50 * t / (1.0 + 25 * t * t) ** 2,
              "1/(1 + 25t^2)"),
    "mixed": (1, lambda t: 0.4 * t * t + torch.sin(4 * t + 4) + 0.3 * torch.sinh(3 * t),
              lambda t: 0.8 * t + 4 * torch.cos(4 * t + 4) + 0.9 * torch.cosh(3 * t),
              "0.4t^2 + sin(4t + 4) + 0.3 sinh 3t"),
    "sep2d_harm": (2, lambda a, b: torch.sin(4 * a + 4) * torch.cos(4 * b + 4), None,
                   "sin(4t1 + 4) cos(4t2 + 4)"),
    "comp2d_harm": (2, lambda a, b: torch.sin(2 * (a + b) + 4), None, "sin(2(t1 + t2) + 4)"),
    "sep2d_harm3": (2, lambda a, b: torch.sin(3 * a) * torch.cos(3 * b), None, "sin 3t1 cos 3t2"),
    "sep2d_exp": (2, lambda a, b: torch.sinh(3 * a) * torch.cosh(3 * b), None, "sinh 3t1 cosh 3t2"),
    "comp2d_exp": (2, lambda a, b: torch.sinh(1.5 * (a + b)), None, "sinh(1.5(t1 + t2))"),
    "sep2d_et": (2, lambda a, b: torch.exp(-a) * torch.sin(1.4 * a + 0.4) * torch.exp(-b)
                 * torch.cos(1.4 * b), None, "e^{-t1} sin(1.4t1 + 0.4) e^{-t2} cos 1.4t2"),
    "comp2d_et": (2, lambda a, b: torch.exp(-(a + b) / 2) * torch.sin(0.7 * (a + b) + 0.4), None,
                  "e^{-u/2} sin(0.7u + 0.4), u = t1 + t2"),
    "add2d_tet": (2, lambda a, b: torch.sin(3 * a + 0.4) + torch.exp(-b) * torch.sin(1.4 * b + 0.4),
                  None, "sin(3t1 + 0.4) + e^{-t2} sin(1.4t2 + 0.4)"),
}

TARGETS: Dict[str, Target] = {}


def get_target(name: str) -> Target:
    """Target by name (built lazily: the normalisation grid costs ~0.1 s per target)."""
    if name in TARGETS:
        return TARGETS[name]
    if name in _SPECS:
        d, f, df, formula = _SPECS[name]
        TARGETS[name] = Target(name, d, f, df, formula)
        return TARGETS[name]
    if name.startswith("f_T") and name[3:4] in "+-":
        TARGETS[name] = f_T_detuned(float(name[3:]))
        return TARGETS[name]
    raise KeyError(f"unknown target {name!r}")


for _name, (_d, _f, _df, _formula) in _SPECS.items():
    REGISTRY.add("target", _name, (lambda n=_name: get_target(n)), doc=f"d={_d}: {_formula}")
REGISTRY.add_pattern("target", lambda n: n.startswith("f_T") and n[3:4] in "+-" and _is_float(n[3:]),
                     get_target, doc="f_T<+delta>: detuned sin(3(1 + delta)t + 0.4)")


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False
