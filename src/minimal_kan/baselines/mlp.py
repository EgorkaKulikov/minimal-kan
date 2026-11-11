"""Multilayer perceptron baseline and parameter-budget helpers (one copy).

Former copies: kan2.competitor_nets.MLP (default act "tanh"), bench.grant_bench.edges_own.MLP
(default act "silu"), T-ML-13 t13core.MLP(n_in, depth, width, act) with a scalar output. The
activation has no default here (the former defaults differed); ``squeeze_output=True`` reproduces
the T-ML-13 scalar output.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

__all__ = ["MLP", "ACTIVATIONS", "mlp_param_count", "mlp_width_for_budget"]

ACTIVATIONS = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU}


class MLP(nn.Module):
    """Fully connected net widths = [n_in, w_1, ..., w_D, n_out] with bias, float64 by default."""

    def __init__(self, widths: List[int], act: str, *, squeeze_output: bool = False,
                 dtype: torch.dtype = torch.float64):
        super().__init__()
        if act not in ACTIVATIONS:
            raise ValueError(f"act must be one of {sorted(ACTIVATIONS)}, got {act!r}")
        if len(widths) < 2:
            raise ValueError("widths must have >= 2 entries")
        layers = []
        for i in range(len(widths) - 1):
            layers.append(nn.Linear(widths[i], widths[i + 1], dtype=dtype))
            if i < len(widths) - 2:
                layers.append(ACTIVATIONS[act]())
        self.widths, self.act, self.squeeze_output = list(widths), act, bool(squeeze_output)
        self.net = nn.Sequential(*layers)

    @classmethod
    def from_depth(cls, n_in: int, depth: int, width: int, act: str, n_out: int = 1,
                   **kw) -> "MLP":
        return cls([n_in] + [width] * depth + [n_out], act, **kw)

    def forward(self, x):
        y = self.net(x)
        return y[:, 0] if self.squeeze_output else y

    def n_params(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())


def mlp_param_count(n_in: int, n_out: int, depth: int, width: int) -> int:
    """Number of parameters of an MLP with ``depth`` hidden layers of ``width`` (with bias)."""
    w = [n_in] + [width] * depth + [n_out]
    return sum((w[i] + 1) * w[i + 1] for i in range(len(w) - 1))


def mlp_width_for_budget(n_in: int, n_out: int, depth: int, budget: int,
                         max_width: int = 100000) -> Tuple[int, int]:
    """(width, n_params) with the parameter count closest to ``budget``; ties -> smaller width.

    The count is increasing in the width, so the search stops at the first width reaching the
    budget (former kan2 rule). The former T-ML-13 ``mlp_width`` is this rule with max_width=399.
    """
    if depth < 1:
        raise ValueError("depth >= 1")
    best: Optional[Tuple[int, int]] = None
    for w in range(1, max_width + 1):
        p = mlp_param_count(n_in, n_out, depth, w)
        if best is None or abs(p - budget) < abs(best[1] - budget):
            best = (w, p)
        if p >= budget:
            break
    return best
