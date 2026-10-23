"""Targets of protocol T-ML-10 (T-ML-10-p2.md), t in [-1, 1]^d, scaled to sup|f| = 1.

The sup is taken on a uniform grid (4001 points in 1-D, 401 x 401 in 2-D).
Classes: 'a' detuned (in the tests), 'a0' on the phi-hat grid (verification only),
'b' outside the spaces, 'c' depth L = 2. Architectures: [1,1], [2,1], [2,5,1].
"""
from __future__ import annotations

import math
from typing import Callable, Dict, List

import torch

E = torch.exp


def _s(z):
    return torch.sin(z)


RAW: Dict[str, Callable] = {
    # class (a): detuned
    "a1": lambda x: _s(3.3 * x[:, 0] + 0.4),
    "a2": lambda x: torch.sinh(2.4 * x[:, 0]),
    "a3": lambda x: 0.3 + E(-1.2 * x[:, 0]) - 0.6 * E(-3.3 * x[:, 0]),
    "a4": lambda x: E(-1.1 * x[:, 0]) * _s(1.3 * x[:, 0] + 0.4),
    "a5": lambda x: _s(3.3 * x[:, 0] + 0.4) + torch.cos(3.3 * x[:, 1] + 0.4),
    # class (a0): on the phi-hat grid
    "a0_poly": lambda x: 1 + 0.5 * x[:, 0] - 0.8 * x[:, 0] ** 2,
    "a0_ep": lambda x: 0.3 + E(-x[:, 0]) - 0.6 * E(-3 * x[:, 0]),
    "a0_et": lambda x: E(-x[:, 0]) * _s(1.4 * x[:, 0] + 0.4),
    # class (b): outside the spaces
    "runge": lambda x: 1.0 / (1 + 25 * x[:, 0] ** 2),
    "mixed": lambda x: 0.4 * x[:, 0] ** 2 + _s(4 * x[:, 0] + 4) + 0.3 * torch.sinh(3 * x[:, 0]),
    "two_freq": lambda x: _s(4 * x[:, 0] + 4) + 0.6 * _s(10.8 * x[:, 0] + 10.8),
    "add2d_mixed": lambda x: _s(4 * x[:, 0] + 4) + torch.sinh(3 * x[:, 1]),
    # class (c): L = 2
    "sep2d_harm3": lambda x: _s(3 * x[:, 0]) * torch.cos(3 * x[:, 1]),
    "comp2d_harm": lambda x: _s(2 * (x[:, 0] + x[:, 1]) + 4),
    "sep2d_exp": lambda x: torch.sinh(3 * x[:, 0]) * torch.cosh(3 * x[:, 1]),
    "comp2d_exp": lambda x: torch.sinh(1.5 * (x[:, 0] + x[:, 1])),
}

CLASS = {"a1": "a", "a2": "a", "a3": "a", "a4": "a", "a5": "a",
         "a0_poly": "a0", "a0_ep": "a0", "a0_et": "a0",
         "runge": "b", "mixed": "b", "two_freq": "b", "add2d_mixed": "b",
         "sep2d_harm3": "c", "comp2d_harm": "c", "sep2d_exp": "c", "comp2d_exp": "c"}

ARCH = {k: [1, 1] for k in RAW}
ARCH.update({"a5": [2, 1], "add2d_mixed": [2, 1]})
ARCH.update({k: [2, 5, 1] for k, c in CLASS.items() if c == "c"})

P_GRID = {"[1, 1]": [25, 50, 100, 200, 400], "[2, 1]": [25, 50, 100, 200, 400],
          "[2, 5, 1]": [100, 200, 400]}


def dim(name: str) -> int:
    return ARCH[name][0]


def _sup(name: str) -> float:
    d = dim(name)
    if d == 1:
        x = torch.linspace(-1, 1, 4001, dtype=torch.float64)[:, None]
    else:
        g = torch.linspace(-1, 1, 401, dtype=torch.float64)
        x = torch.cartesian_prod(g, g)
    return float(RAW[name](x).abs().max())


_SUP: Dict[str, float] = {}


def target(name: str, x: torch.Tensor) -> torch.Tensor:
    """f(x) / sup|f|, shape (B, 1)."""
    if name not in _SUP:
        _SUP[name] = _sup(name)
    return (RAW[name](x) / _SUP[name])[:, None]


def cells() -> List[tuple]:
    """All 72 selection cells (target, P) of the protocol, (a0) included."""
    out = []
    for name in RAW:
        for P in P_GRID[str(ARCH[name])]:
            out.append((name, P))
    return out
