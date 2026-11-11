"""Targets of the E0 / E5 / E5b / E16 group (former ``minimal_kan.core.targets`` and E16 local targets).

A target is defined on [0, 1]^d (input of shape (..., d)) and normalised to ||f||_inf = 1 on a probe set.
Two probe sets were used by the former experiments and are kept as ``norm``:
  'e0'  -- experiments/paper-ml/common/common.py: u = linspace(-1, 1, 20001), x = (u + 1)/2 (d = 1 only);
  'e56' -- common_e56.py: d = 1 linspace(0, 1, 20001); d = 2 a 601 x 601 grid; d > 2 400000 uniform points
           (torch generator seed 991) plus the corners of the cube.
Registered names carry the prefix ``e:`` (``e:sep2d_harm`` differs from the bench target ``sep2d_harm``).
The formulas are copied verbatim from the former module; the shape constants are those of the papers.
"""
from __future__ import annotations

from typing import Callable, Dict, NamedTuple

import torch
from torch import Tensor

GAMMA_X = 8.0                 # frequency of the harmonic targets in x
KAPPA_X = 3.0                 # rate of the exponential targets in u = 2x - 1
GAMMA0 = GAMMA_X / 2.0        # matched gamma of T (= 4)
KAPPA0 = KAPPA_X              # matched kappa of H (= 3)
_DT = torch.float64


def _u(x: Tensor) -> Tensor:
    return 2.0 * x - 1.0


def _poly(x):
    u = _u(x[..., 0])
    return 1.0 + 0.5 * u - 0.8 * u * u


def _harm(x):
    return torch.sin(GAMMA_X * x[..., 0])


def _harm_full(x):
    return 0.7 * torch.sin(GAMMA_X * x[..., 0]) + 0.4 * torch.cos(GAMMA_X * x[..., 0]) + 0.2


def _harm_detuned(x):
    return torch.sin(1.35 * GAMMA_X * x[..., 0])


def _harm_two(x):
    xx = x[..., 0]
    return torch.sin(GAMMA_X * xx) + 0.6 * torch.sin(2.7 * GAMMA_X * xx)


def _exp(x):
    return torch.sinh(KAPPA_X * _u(x[..., 0]))


def _exp_full(x):
    u = _u(x[..., 0])
    return 0.6 * torch.sinh(KAPPA_X * u) + 0.5 * torch.cosh(KAPPA_X * u) - 0.3


def _mixed(x):
    xx = x[..., 0]
    u = _u(xx)
    return 0.4 * u * u + torch.sin(GAMMA_X * xx) + 0.3 * torch.sinh(KAPPA_X * u)


def _runge(x):
    u = _u(x[..., 0])
    return 1.0 / (1.0 + 25.0 * u * u)


def _add_harm(x):
    return torch.sin(GAMMA_X * x[..., 0]) + torch.cos(GAMMA_X * x[..., 1])


def _add_mixed(x):
    return torch.sin(GAMMA_X * x[..., 0]) + torch.sinh(KAPPA_X * _u(x[..., 1]))


def _add_poly(x):
    u1, u2 = _u(x[..., 0]), _u(x[..., 1])
    return u1 * u1 - 0.7 * u2 * u2 + 0.4 * u1


def _sep_harm(x):
    return torch.sin(GAMMA_X * x[..., 0]) * torch.cos(GAMMA_X * x[..., 1])


def _sep_exp(x):
    return torch.sinh(KAPPA_X * _u(x[..., 0])) * torch.cosh(KAPPA_X * _u(x[..., 1]))


def _comp_harm(x):
    return torch.sin(GAMMA_X * 0.5 * (x[..., 0] + x[..., 1]))


def _comp_exp(x):
    return torch.sinh(KAPPA_X * 0.5 * (_u(x[..., 0]) + _u(x[..., 1])))


def _add4d(x):
    return (torch.sin(GAMMA_X * x[..., 0]) + torch.cos(GAMMA_X * x[..., 1])
            + torch.sin(GAMMA_X * x[..., 2]) + torch.cos(GAMMA_X * x[..., 3]))


def _mix2d_three(x):          # E16 local target
    u1, u2 = _u(x[..., 0]), _u(x[..., 1])
    return 0.4 * u1 * u1 + torch.sin(GAMMA_X * x[..., 0]) + 0.3 * torch.sinh(KAPPA_X * u2)


def _comp2d_poly(x):          # E16 local target
    return (0.5 * (_u(x[..., 0]) + _u(x[..., 1]))) ** 2


# -- registry part (the formulas above are the former ones verbatim) -------------------------------------------

class _Spec(NamedTuple):
    d: int
    fn: Callable[[Tensor], Tensor]
    formula: str


# 1-D targets of E0 (former TARGETS_1D, table order). Multivariate targets (E5, E5b, E16) are registered
# together with the 'e56' probe set when those experiments are ported.
SPECS_1D: Dict[str, _Spec] = {
    "poly1d": _Spec(1, _poly, "1 + 0.5u - 0.8u^2, u = 2x - 1"),
    "harm1d": _Spec(1, _harm, "sin(8x)"),
    "harm1d_full": _Spec(1, _harm_full, "0.7 sin(8x) + 0.4 cos(8x) + 0.2"),
    "exp1d": _Spec(1, _exp, "sinh(3u)"),
    "exp1d_full": _Spec(1, _exp_full, "0.6 sinh(3u) + 0.5 cosh(3u) - 0.3"),
    "harm1d_detuned": _Spec(1, _harm_detuned, "sin(10.8x)"),
    "harm1d_two_freq": _Spec(1, _harm_two, "sin(8x) + 0.6 sin(21.6x)"),
    "mixed1d": _Spec(1, _mixed, "0.4u^2 + sin(8x) + 0.3 sinh(3u)"),
    "runge1d": _Spec(1, _runge, "1 / (1 + 25u^2)"),
}


class ETarget:
    """Target of the group on [0, 1]^d, divided by its sup on the probe set of ``norm`` (former
    ``common.NormalizedTarget``: division, not multiplication by the reciprocal, for bitwise equality)."""

    def __init__(self, name: str, spec: _Spec, norm: str = "e0", n_probe: int = 20001):
        if norm != "e0" or spec.d != 1:
            raise ValueError(f"{name}: only the 'e0' probe set of 1-D targets is implemented (E0)")
        u = torch.linspace(-1.0, 1.0, n_probe, dtype=_DT)
        x = (u + 1.0) / 2.0
        self.scale: float = float(spec.fn(x.unsqueeze(-1)).abs().max())
        if not self.scale > 0:
            raise ValueError(f"{name}: zero amplitude")
        self.name, self.d, self.formula, self.norm = name, spec.d, spec.formula, norm
        self._fn = spec.fn

    def __call__(self, x: Tensor) -> Tensor:
        return self._fn(x) / self.scale

    def edge(self, u: Tensor) -> Tensor:
        """Function of one edge on [-1, 1] (former ``common.edge_fn``): x = (u + 1)/2."""
        return self(((u + 1.0) / 2.0).unsqueeze(-1))


def make_targets() -> Dict[str, ETarget]:
    """Registered name ('e:<former name>') -> target."""
    return {f"e:{k}": ETarget(k, s) for k, s in SPECS_1D.items()}
