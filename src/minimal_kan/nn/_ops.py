"""Helpers of ``minimal_kan.nn``: sparse contraction with coefficients and SiLU derivatives."""
from __future__ import annotations

import torch
from torch import Tensor

__all__ = ["contract", "silu_d"]


def contract(C: Tensor, k: Tensor, vals: Tensor) -> Tensor:
    """sum_i C[e, k[..., e] + i] vals[..., e, i];  C (E, N), k (..., E), vals (..., E, 3).

    Flat gather: memory O(... E); backward is an index_add into E*N (no dense (B, E, N) tensor).
    """
    E, N = C.shape
    offset = torch.arange(E, device=k.device) * N
    flat = (k + offset).unsqueeze(-1) + torch.arange(3, device=k.device)
    return (C.reshape(-1)[flat] * vals).sum(-1)


def silu_d(x: Tensor, d: int = 0) -> Tensor:
    """SiLU x*sigmoid(x) and its first two derivatives."""
    s = torch.sigmoid(x)
    if d == 0:
        return x * s
    if d == 1:
        return s * (1 + x * (1 - s))
    if d == 2:
        return s * (1 - s) * (2 + x * (1 - 2 * s))
    raise ValueError("deriv must be 0, 1 or 2")
