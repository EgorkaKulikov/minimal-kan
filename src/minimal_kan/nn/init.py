"""Initialisation schemes of KAN layers (formerly ``minimal_kan.core.init_schemes``).

``InitConfig.scheme``:
  'coef'     -- trainable values ~ N(0, sigma^2) (Liu et al., sec. 2.2);
  'function' -- every edge starts from the same basis-independent function g_0 (a random
                trigonometric series in the normalised variable, std sigma per edge); the coefficients
                are its least-squares projection on the basis of the edge ('nodal' edges: v = g_0(tau)).
``InitConfig.layout`` fixes the order of the random draws for 'coef':
  'edge'  -- one (n_out, n_in, width) tensor in (q, p, j) order, then each edge takes its first
             ``width`` entries (the order of ``core.MinimalSplineKANLayer``);
  'group' -- group by group in the order of ``nn.edge_spec.group_edges`` (the order of ``kan2``).
The same seed therefore reproduces either of the former layers exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor

__all__ = ["InitConfig", "INIT_SCHEMES", "INIT_LAYOUTS", "reference_functions", "draw_harmonics",
           "eval_harmonics", "project_to_basis"]

INIT_SCHEMES = ("coef", "function")
INIT_LAYOUTS = ("edge", "group")


@dataclass(frozen=True)
class InitConfig:
    """Initialisation shared by all compared variants (the scale is NOT tuned per family).

    scheme      : 'coef' | 'function' (see the module docstring); default 'function' as in core.
    sigma       : std of the coefficients ('coef') or of g_0 on the edge interval ('function').
    n_harmonics : harmonics of g_0; None -> max(2, min(6, n // 4)) for a grid of n intervals.
    n_fit       : number of points of the projection problem.
    layout      : order of the random draws for 'coef' ('edge' | 'group').
    """
    scheme: str = "function"
    sigma: float = 0.1
    n_harmonics: Optional[int] = None
    n_fit: int = 2001
    layout: str = "edge"

    def __post_init__(self):
        if self.scheme not in INIT_SCHEMES:
            raise ValueError(f"scheme must be one of {INIT_SCHEMES}, got {self.scheme!r}")
        if self.layout not in INIT_LAYOUTS:
            raise ValueError(f"layout must be one of {INIT_LAYOUTS}, got {self.layout!r}")
        if not (self.sigma > 0):
            raise ValueError(f"sigma must be > 0, got {self.sigma}")

    def describe(self) -> str:
        s = f"init={self.scheme} sigma={self.sigma:g}"
        if self.scheme == "function":
            s += f" n_harm={'auto' if self.n_harmonics is None else self.n_harmonics}"
        return s


def _default_n_harmonics(n: int) -> int:
    """At most one harmonic per ~4 grid intervals, within [2, 6] (g_0 must be resolvable)."""
    return int(max(2, min(6, n // 4)))


def draw_harmonics(n_out: int, n_in: int, cfg: InitConfig, n_grid: int, dtype=torch.float64,
                   generator: Optional[torch.Generator] = None) -> Tuple[Tensor, Tensor]:
    """alpha, beta ~ N(0, 1), shape (M, n_out, n_in); alpha is drawn first."""
    M = cfg.n_harmonics if cfg.n_harmonics is not None else _default_n_harmonics(n_grid)
    alpha = torch.empty(M, n_out, n_in, dtype=dtype).normal_(0.0, 1.0, generator=generator)
    beta = torch.empty(M, n_out, n_in, dtype=dtype).normal_(0.0, 1.0, generator=generator)
    return alpha, beta


def eval_harmonics(t: Tensor, alpha: Tensor, beta: Tensor, a: float, b: float) -> Tensor:
    """sum_m alpha_m sin(m s) + beta_m cos(m s), s = 2 pi (t - a)/(b - a); (T,) -> (T, n_out, n_in)."""
    M = alpha.shape[0]
    s = (t - a) / (b - a) * (2.0 * torch.pi)
    m = torch.arange(1, M + 1, dtype=t.dtype).unsqueeze(-1)
    return (torch.einsum("mt,mqp->tqp", torch.sin(m * s), alpha)
            + torch.einsum("mt,mqp->tqp", torch.cos(m * s), beta))


def reference_functions(t: Tensor, n_out: int, n_in: int, a: float, b: float, cfg: InitConfig,
                        n_grid: int, generator: Optional[torch.Generator] = None) -> Tensor:
    """g_0 on all edges, (T, n_out, n_in), each edge scaled to std ``cfg.sigma`` over t.

    Independent of the basis: with one seed every generating space gets the same g_0.
    """
    alpha, beta = draw_harmonics(n_out, n_in, cfg, n_grid, t.dtype, generator)
    g = eval_harmonics(t, alpha, beta, a, b)
    std = g.std(dim=0, keepdim=True).clamp_min(1e-300)
    return g * (cfg.sigma / std)


def project_to_basis(basis, g_vals: Tensor, t_fit: Tensor) -> Tuple[Tensor, float]:
    """Least-squares projection of g_vals (T, E) or (T, n_out, n_in) on a basis.

    ``basis``: an object with ``dense(t)`` or ``basis(t)``, or a callable t -> (T, N).
    Returns (coef, rel): coef (E, N) or (n_out, n_in, N); rel = max residual / max |g|.
    """
    if hasattr(basis, "dense"):
        A = basis.dense(t_fit)
    elif hasattr(basis, "basis"):
        A = basis.basis(t_fit)
    else:
        A = basis(t_fit)
    shape = g_vals.shape[1:]
    Y = g_vals.reshape(g_vals.shape[0], -1)
    C = torch.linalg.lstsq(A, Y, driver="gelsd").solution          # (N, E)
    with torch.no_grad():
        rel = float((A @ C - Y).abs().max() / Y.abs().max().clamp_min(1e-300))
    return C.T.reshape(*shape, A.shape[-1]).contiguous(), rel
