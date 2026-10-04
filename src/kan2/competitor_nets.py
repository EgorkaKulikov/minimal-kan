"""Простой слой на произвольном «базисе ребра» и MLP с подбором ширины."""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

__all__ = ["BasisKANLayer", "MLP", "mlp_param_count", "mlp_width_for_budget"]

_DT = torch.float64


class BasisKANLayer(nn.Module):
    """y_q = sum_p sum_k c_{q,p,k} b^{(p)}_k(z_p); обучаемые c.

    basis_per_input: один объект-базис (общий для всех входов) или список
    длины n_in; объекты с контрактом n_basis / eval(t, deriv).
    """

    def __init__(self, n_in: int, n_out: int, basis_per_input,
                 init_scale: float = 0.1, seed: int = 0):
        super().__init__()
        if isinstance(basis_per_input, (list, tuple)):
            bases = list(basis_per_input)
        else:
            bases = [basis_per_input] * n_in
        if len(bases) != n_in:
            raise ValueError("len(basis_per_input) != n_in")
        self.n_in, self.n_out = int(n_in), int(n_out)
        self.bases = bases
        for i, bs in enumerate(bases):
            if isinstance(bs, nn.Module):
                self.add_module(f"basis{i}", bs)
        g = torch.Generator().manual_seed(int(seed))
        self.coeffs = nn.ParameterList([
            nn.Parameter(init_scale * torch.randn(n_out, bs.n_basis, generator=g,
                                                  dtype=_DT))
            for bs in bases])

    def forward(self, x: torch.Tensor, deriv: int = 0) -> torch.Tensor:
        """x (B, n_in) -> (B, n_out); deriv -- производная каждого ребра по своему входу."""
        out = None
        for p, bs in enumerate(self.bases):
            term = bs.eval(x[..., p], deriv) @ self.coeffs[p].T
            out = term if out is None else out + term
        return out

    def n_params(self) -> int:
        return sum(int(c.numel()) for c in self.coeffs)


_ACTS = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU}


class MLP(nn.Module):
    """Полносвязная сеть widths = [n_in, w_1, ..., w_D, n_out], float64."""

    def __init__(self, widths: List[int], act: str = "tanh"):
        super().__init__()
        if act not in _ACTS:
            raise ValueError(f"act must be one of {sorted(_ACTS)}")
        layers = []
        for i in range(len(widths) - 1):
            layers.append(nn.Linear(widths[i], widths[i + 1], dtype=_DT))
            if i < len(widths) - 2:
                layers.append(_ACTS[act]())
        self.widths = list(widths)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def n_params(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())


def mlp_param_count(n_in: int, n_out: int, depth: int, width: int) -> int:
    """Число параметров MLP с depth скрытыми слоями ширины width (с bias)."""
    w = [n_in] + [width] * depth + [n_out]
    return sum((w[i] + 1) * w[i + 1] for i in range(len(w) - 1))


def mlp_width_for_budget(n_in: int, n_out: int, depth: int, budget: int,
                         max_width: int = 100000) -> Tuple[int, int]:
    """Ширина с числом параметров, ближайшим к budget (снизу или сверху).

    Возвращает (width, фактическое число параметров).
    """
    if depth < 1:
        raise ValueError("depth >= 1")
    best = None
    for w in range(1, max_width + 1):
        p = mlp_param_count(n_in, n_out, depth, w)
        if best is None or abs(p - budget) < abs(best[1] - budget):
            best = (w, p)
        if p >= budget:
            break
    return best
