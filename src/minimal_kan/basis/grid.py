"""Grid generators x_0 < ... < x_N on [a,b] (docs/algorithms/basis-algorithm.md §1).

All functions return a torch.float64 tensor of length N+1 with exact endpoints x_0=a, x_N=b.
`extend_nodes` constructs external knots by continuing the first and last steps.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

__all__ = ["uniform", "shishkin_right", "shishkin_left", "shishkin_both",
           "geometric", "random_perturbed", "extend_nodes", "affine"]

_DT = torch.float64


def affine(x01: Tensor, a: float, b: float) -> Tensor:
    """Map knots to [a,b], rejecting grids that collapse in float64."""
    if x01.numel() < 2 or not a < b:
        raise ValueError("grid requires at least two knots and a < b")
    x = a + (b - a) * x01
    x[0], x[-1] = a, b
    if not bool(torch.isfinite(x).all() and (x[1:] > x[:-1]).all()):
        raise ValueError("grid cannot be represented as strictly increasing finite knots on [a,b]")
    return x


def uniform(N: int, a: float = 0.0, b: float = 1.0) -> Tensor:
    return affine(torch.arange(N + 1, dtype=_DT) / N, a, b)


def shishkin_right(N: int, eps: float, C: float = 3.0,
                   a: float = 0.0, b: float = 1.0) -> Tensor:
    """Piecewise-uniform grid refined towards the right endpoint.

    sigma = min{1/2, C eps ln N} (on [0,1]); default C=3 (corpus,
    `knowledge/minimal-splines/canonical-results.md`, bvp1/bvp2). N must be even.
    """
    if N % 2:
        raise ValueError("shishkin_right: N must be even")
    # Reflect in physical coordinates, preserving small knots when b is zero.
    return -shishkin_left(N, eps, C, -b, -a).flip(0)


def shishkin_left(N: int, eps: float, C: float = 3.0,
                  a: float = 0.0, b: float = 1.0) -> Tensor:
    if N % 2:
        raise ValueError("shishkin_left: N must be even")
    s = min(0.5, C * eps * math.log(N))
    i = torch.arange(N + 1, dtype=_DT)
    # Build the small left knots directly, not by subtracting right knots from 1.
    h1, h2 = 2.0 * s / N, 2.0 * (1.0 - s) / N
    x = torch.where(i <= N // 2, h1 * i, s + h2 * (i - N // 2))
    return affine(x, a, b)


def shishkin_both(N: int, eps: float, C: float = 3.0,
                  a: float = 0.0, b: float = 1.0) -> Tensor:
    """Two layers: sigma = min{1/4, C eps ln N}; N must be divisible by 4."""
    if N % 4:
        raise ValueError("shishkin_both: N must be a multiple of 4")
    s = min(0.25, C * eps * math.log(N))
    i = torch.arange(N + 1, dtype=_DT)
    q1, q3 = N // 4, 3 * N // 4
    x = torch.where(i <= q1, 4.0 * s / N * i,
                    torch.where(i <= q3, s + 2.0 * (1.0 - 2.0 * s) / N * (i - q1),
                                (1.0 - s) + 4.0 * s / N * (i - q3)))
    return affine(x, a, b)


def geometric(N: int, q: float, side: str = "right",
              a: float = 0.0, b: float = 1.0) -> Tensor:
    """Steps h_i = h_0 q^i (0<q<1), refined towards `side`."""
    if not 0 < q < 1:
        raise ValueError("geometric: 0 < q < 1")
    i = torch.arange(N + 1, dtype=_DT)
    # expm1 avoids cancellation near q=1. For left clustering, compute the
    # reversed geometric sum directly rather than subtracting from 1.
    log_q = math.log(q)
    x = -torch.expm1(i * log_q) / -math.expm1(N * log_q)
    x = q ** (N - i) * x
    if side == "left":
        return affine(x, a, b)
    if side == "right":
        return -affine(x, -b, -a).flip(0)
    raise ValueError("side must be 'left' or 'right'")


def random_perturbed(N: int, seed: int, mu: float = 2.0,
                     a: float = 0.0, b: float = 1.0) -> Tensor:
    """Random grid: normalized steps ~ U[1, mu] (step ratio <= mu)."""
    g = torch.Generator().manual_seed(int(seed))
    h = 1.0 + (mu - 1.0) * torch.rand(N, generator=g, dtype=_DT)
    x = torch.cat([torch.zeros(1, dtype=_DT), torch.cumsum(h, 0)]) / h.sum()
    return affine(x, a, b)


def extend_nodes(x: Tensor, n_ext: int = 2) -> Tensor:
    """Add n_ext external knots on each side by continuing the first and last steps."""
    h0, h1 = x[1] - x[0], x[-1] - x[-2]
    k = torch.arange(n_ext, 0, -1, dtype=x.dtype, device=x.device)
    left = x[0] - k * h0
    right = x[-1] + torch.arange(1, n_ext + 1, dtype=x.dtype, device=x.device) * h1
    return torch.cat([left, x, right])


def check_nodes(x: Tensor, n_min: int = 3) -> None:
    if x.dtype is not _DT:
        raise ValueError("nodes must be float64")
    if x.ndim != 1 or x.numel() < n_min + 1:
        raise ValueError(f"need at least {n_min + 1} nodes")
    if not bool((x[1:] > x[:-1]).all()):
        raise ValueError("nodes must be strictly increasing")
