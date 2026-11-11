"""Targets of the E3 / E4 / E4b / E7 block (former ``minimal_kan.core.targets`` normalised by
``experiments/paper-ml/common/common_e347.normalize_target``).

A target is defined on [0, 1] (input of shape (..., 1)) and multiplied by s = 1 / sup|f|, the sup taken on
``linspace(0, 1, 201)`` (former ``amplitude``; multiplication ``s * f(x)`` as before, for bitwise equality).
Registered names carry the prefix ``e347:``.  Formulas are copied verbatim from the former module.
"""
from __future__ import annotations

from typing import Callable, Dict

import torch
from torch import Tensor

GAMMA_X = 8.0                 # frequency of the harmonic targets in x
KAPPA_X = 3.0                 # rate of the exponential targets in u = 2x - 1
GAMMA_BASIS = GAMMA_X / 2.0   # matched gamma of T (= 4)
KAPPA_BASIS = KAPPA_X         # matched kappa of H (= 3)
_DT = torch.float64


def _u(x: Tensor) -> Tensor:
    return 2.0 * x - 1.0


def _poly(x: Tensor) -> Tensor:
    u = _u(x[..., 0])
    return 1.0 + 0.5 * u - 0.8 * u * u


def _harmonic(x: Tensor) -> Tensor:
    return torch.sin(GAMMA_X * x[..., 0])


def _exponential(x: Tensor) -> Tensor:
    return torch.sinh(KAPPA_X * _u(x[..., 0]))


def _mixed(x: Tensor) -> Tensor:
    xx = x[..., 0]
    u = _u(xx)
    return 0.4 * u * u + torch.sin(GAMMA_X * xx) + 0.3 * torch.sinh(KAPPA_X * u)


SPECS: Dict[str, tuple] = {
    "poly1d": (_poly, "1 + 0.5u - 0.8u^2,  u = 2x-1"),
    "harm1d": (_harmonic, f"sin({GAMMA_X:g}x)"),
    "exp1d": (_exponential, f"sh({KAPPA_X:g}u),  u = 2x-1"),
    "mixed1d": (_mixed, f"0.4u^2 + sin({GAMMA_X:g}x) + 0.3sh({KAPPA_X:g}u)"),
}


class SupTarget:
    """f(x) * s with s = 1 / max |f| on linspace(0, 1, 201); d = 1."""

    d = 1

    def __init__(self, name: str, fn: Callable[[Tensor], Tensor], formula: str, amp: float = 1.0):
        X = torch.linspace(0, 1, 201, dtype=_DT).unsqueeze(-1)
        a0 = float(fn(X).abs().max())
        if a0 <= 0:
            raise ValueError(f"{name}: zero amplitude")
        self.name, self.formula, self.amplitude0 = name, formula, a0
        self.scale = float(amp) / a0
        self._fn = fn

    def __call__(self, x: Tensor) -> Tensor:
        return self.scale * self._fn(x)

    def edge(self, u: Tensor) -> Tensor:
        """Function of one edge on [-1, 1] (former ``common_e347.edge_target``): x = (u + 1) * 0.5."""
        return self(((u + 1.0) * 0.5).unsqueeze(-1))


def make_targets() -> Dict[str, SupTarget]:
    return {f"e347:{k}": SupTarget(k, fn, f) for k, (fn, f) in SPECS.items()}
