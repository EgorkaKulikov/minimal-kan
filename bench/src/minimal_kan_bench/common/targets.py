"""Target functions used by more than one suite (AR-6): one definition each."""
from __future__ import annotations

from torch import Tensor
import torch

__all__ = ["add_harm"]


def add_harm(x: Tensor, gamma: float = 8.0) -> Tensor:
    """sin(gamma x1) + cos(gamma x2) (in V_{T,gamma} per coordinate); approx_e add2d_harm, layers_e E13 'harm' / 2."""
    return torch.sin(gamma * x[..., 0]) + torch.cos(gamma * x[..., 1])
