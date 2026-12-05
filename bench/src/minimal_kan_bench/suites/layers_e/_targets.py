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
        "mix2": AdditiveTarget("mix2", [rho_T, rho_H], ["T", "H"], "\u043a\u043e\u043c\u043f\u043e\u043d\u0435\u043d\u0442\u044b \u0438\u0437 \u0420\u0410\u0417\u041d\u042b\u0425 \u043f\u0440\u043e\u0441\u0442\u0440\u0430\u043d\u0441\u0442\u0432"),
        "mix3": AdditiveTarget("mix3", [rho_T, rho_H, rho_B], ["T", "H", "B"], "\u0442\u0440\u0438 \u0441\u0435\u043c\u0435\u0439\u0441\u0442\u0432\u0430 \u0432 \u043e\u0434\u043d\u043e\u043c \u0441\u043b\u043e\u0435"),
        "same2": AdditiveTarget("same2", [rho_T, rho_T2], ["T", "T"],
                                "\u041a\u041e\u041d\u0422\u0420\u041e\u041b\u042c: \u043e\u0431\u0435 \u043a\u043e\u043c\u043f\u043e\u043d\u0435\u043d\u0442\u044b \u0432 \u043e\u0434\u043d\u043e\u043c \u043f\u0440\u043e\u0441\u0442\u0440\u0430\u043d\u0441\u0442\u0432\u0435"),
        "none2": AdditiveTarget("none2", [runge25, runge16], ["-", "-"], "\u041a\u041e\u041d\u0422\u0420\u041e\u041b\u042c: \u0432\u043d\u0435 \u0432\u0441\u0435\u0445 \u043f\u0440\u043e\u0441\u0442\u0440\u0430\u043d\u0441\u0442\u0432"),
        "add_harm": AdditiveTarget("add_harm", [rho_T, rho_T2], ["T", "T"], "\u041e\u0411\u0415 \u043a\u043e\u043c\u043f\u043e\u043d\u0435\u043d\u0442\u044b \u0432 V_{T}; \u041d\u0415 mix2"),
    }
