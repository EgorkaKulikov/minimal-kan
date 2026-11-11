"""Additive targets of the layer experiments (former ``E12/scripts/run_e12_hetero.py``).

f(u) = sum_i comp_i(u_i) / S on [-1, 1]^d, S = exact sup norm (the variables are independent, so the max of
the sum is the sum of the maxima; 200001 probe points per component).  Components lie exactly in one
generating space: rho_T, rho_T2 in V_{T, gamma*} = span{1, sin 2u, cos 2u}; rho_H in V_{H, kappa*} =
span{1, sinh 2u, cosh 2u}; rho_B in V_B = span{1, u, u^2}; runge25 / runge16 lie outside all of them.
Registered as ``he:<name>``; ``oracle`` is the family matched to each component ('-' = none).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Sequence

import torch
from torch import Tensor

DT = torch.float64
A_LEFT, B_RIGHT = -1.0, 1.0
GAMMA_STAR = 2.0        # gamma*(b - a) = 4 < 2 pi
KAPPA_STAR = 2.0


def rho_T(u: Tensor) -> Tensor:
    return 0.2 + 0.7 * torch.sin(GAMMA_STAR * u) + 0.3 * torch.cos(GAMMA_STAR * u)


def rho_T2(u: Tensor) -> Tensor:
    return 0.1 + 0.5 * torch.sin(GAMMA_STAR * u) - 0.6 * torch.cos(GAMMA_STAR * u)


def rho_H(u: Tensor) -> Tensor:
    return 0.3 + 0.6 * torch.sinh(KAPPA_STAR * u) + 0.4 * torch.cosh(KAPPA_STAR * u)


def rho_B(u: Tensor) -> Tensor:
    return 0.4 + 0.5 * u - 0.8 * u * u


def runge25(u: Tensor) -> Tensor:
    return 1.0 / (1.0 + 25.0 * u * u)


def runge16(u: Tensor) -> Tensor:
    return 1.0 / (1.0 + 16.0 * u * u)


@dataclass
class AdditiveTarget:
    """f(u) = sum_i comp_i(u_i) / S, S = exact sup norm on [-1, 1]^d."""
    name: str
    comps: Sequence[Callable[[Tensor], Tensor]]
    oracle: Sequence[str]
    note: str = ""

    @property
    def d(self) -> int:
        return len(self.comps)

    def _scale(self) -> float:
        g = torch.linspace(A_LEFT, B_RIGHT, 200001, dtype=DT)
        lo = sum(float(c(g).min()) for c in self.comps)
        hi = sum(float(c(g).max()) for c in self.comps)
        return max(abs(lo), abs(hi))

    def __call__(self, u: Tensor) -> Tensor:
        s = self._scale()
        out = torch.zeros(u.shape[:-1], dtype=DT)
        for i, c in enumerate(self.comps):
            out = out + c(u[..., i])
        return out / s


def make_targets() -> Dict[str, AdditiveTarget]:
    """The four targets of the edge comparison and the pilot target ``add_harm`` (both components in V_T)."""
    return {
        "mix2": AdditiveTarget("mix2", [rho_T, rho_H], ["T", "H"], "компоненты из РАЗНЫХ пространств"),
        "mix3": AdditiveTarget("mix3", [rho_T, rho_H, rho_B], ["T", "H", "B"], "три семейства в одном слое"),
        "same2": AdditiveTarget("same2", [rho_T, rho_T2], ["T", "T"],
                                "КОНТРОЛЬ: обе компоненты в одном пространстве"),
        "none2": AdditiveTarget("none2", [runge25, runge16], ["-", "-"], "КОНТРОЛЬ: вне всех пространств"),
        "add_harm": AdditiveTarget("add_harm", [rho_T, rho_T2], ["T", "T"], "ОБЕ компоненты в V_{T}; НЕ mix2"),
    }
