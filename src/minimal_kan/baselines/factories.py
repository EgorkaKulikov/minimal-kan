"""Constructors reproducing every former competitor copy on the single implementation.

Each function has the signature and defaults of the former class it replaces (named in the
docstring); docs/migration/baselines.md lists the correspondence and the differences.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn

from .bspline import BSplineBasis
from .global_bases import ChebyshevBasis, FourierBasis, GaussianRBFBasis, SineBasis
from .layers import EdgeKAN, EdgeKANLayer, ModelInfo

__all__ = ["STRUCTURED_KINDS", "structured_basis", "structured_kan_layer", "structured_kan",
           "equalize_budget", "bspline_kan_layer", "bspline_kan", "rbf_layer", "cheb_layer",
           "cheb_vec_layer", "fourier_layer", "basis_kan_layer", "kan2_chebyshev",
           "kan2_fourier", "kan2_rbf", "kan2_cubic_bspline"]

_DT = torch.float64
STRUCTURED_KINDS = ("fourier", "sine", "chebyshev")


# -- former core.competing_bases ------------------------------------------------------------------
def structured_basis(kind: str, n_basis: int, a: float = -1.0, b: float = 1.0,
                     dtype: torch.dtype = _DT):
    """Former FourierEdgeBasis / SineEdgeBasis / ChebyshevEdgeBasis: s = 2(t-a)/(b-a) - 1 after
    clamping to [a, b]; Fourier columns [1], sin.., cos.. with K = n_basis // 2."""
    kw = dict(input_map="unit", clamp=True, dtype=dtype)
    if kind == "fourier":
        return FourierBasis.from_n_basis(n_basis, a, b, order="sin_cos", **kw)
    if kind == "sine":
        return SineBasis(n_basis, a, b, **kw)
    if kind == "chebyshev":
        return ChebyshevBasis.from_n_basis(n_basis, a, b, **kw)
    raise ValueError(f"kind must be one of {STRUCTURED_KINDS}, got {kind!r}")


def equalize_budget(n: int, kind: str) -> int:
    """Former core.competing_bases.equalize_budget: n + 2 functions per edge (as minimal splines)."""
    if kind not in STRUCTURED_KINDS:
        raise ValueError(f"kind must be one of {STRUCTURED_KINDS}, got {kind!r}")
    return n + 2


def structured_kan_layer(n_in: int, n_out: int, kind: str, n_basis: int, a: float = -1.0,
                         b: float = 1.0, use_base: bool = False, sigma_c: float = 0.1,
                         dtype: torch.dtype = _DT, basis=None) -> EdgeKANLayer:
    """Former core.competing_bases.StructuredKANLayer: coef ~ N(0, (sigma_c/sqrt(n_basis))^2)."""
    bs = basis if basis is not None else structured_basis(kind, n_basis, a, b, dtype)
    return EdgeKANLayer(n_in, n_out, bs, init="normal", init_std=sigma_c / (bs.n_basis ** 0.5),
                        base="silu_clamped" if use_base else None, base_bound="xavier",
                        dtype=dtype)


def structured_kan(widths: Sequence[int], kind: str, n_basis: int, a: float = -1.0,
                   b: float = 1.0, use_base: bool = False, sigma_c: float = 0.1,
                   dtype: torch.dtype = _DT, share_basis: bool = True) -> EdgeKAN:
    """Former core.competing_bases.StructuredKAN."""
    widths = list(widths)
    if len(widths) < 2:
        raise ValueError(f"widths must have >= 2 entries, got {widths}")
    shared = structured_basis(kind, n_basis, a, b, dtype) if share_basis else None
    layers = [structured_kan_layer(widths[i], widths[i + 1], kind, n_basis, a, b, use_base,
                                   sigma_c, dtype, basis=shared) for i in range(len(widths) - 1)]
    cfg = ModelInfo(kind, f"structured {kind}: n_basis={n_basis} [{a:g},{b:g}] (global support)",
                    n_basis=n_basis, a=a, b=b, dtype=dtype)
    return EdgeKAN(layers, cfg, widths)


# -- former bench.baseline_kan ------------------------------------------------------------------
def bspline_kan_layer(n_in: int, n_out: int, grid_size: int = 5, order: int = 3,
                      a: float = -1.0, b: float = 1.0, use_base: bool = True,
                      sigma_c: float = 0.1, dtype: torch.dtype = _DT, basis=None) -> EdgeKANLayer:
    """Former bench.baseline_kan.BSplineKANLayer (Cox-de Boor, clamp to [a, b], coef ~ N(0, sigma_c^2))."""
    bs = basis if basis is not None else BSplineBasis(grid_size, order, a, b, clamp=True,
                                                      dtype=dtype)
    return EdgeKANLayer(n_in, n_out, bs, init="normal", init_std=sigma_c,
                        base="silu_clamped" if use_base else None, base_bound="xavier",
                        dtype=dtype)


def bspline_kan(widths: Sequence[int], grid_size: int = 5, order: int = 3, a: float = -1.0,
                b: float = 1.0, use_base: bool = True, sigma_c: float = 0.1,
                dtype: torch.dtype = _DT, share_basis: bool = True) -> EdgeKAN:
    """Former bench.baseline_kan.BSplineKAN."""
    widths = list(widths)
    if len(widths) < 2:
        raise ValueError(f"widths must have >= 2 entries, got {widths}")
    shared = BSplineBasis(grid_size, order, a, b, clamp=True, dtype=dtype) if share_basis else None
    layers = [bspline_kan_layer(widths[i], widths[i + 1], grid_size, order, a, b, use_base,
                                sigma_c, dtype, basis=shared) for i in range(len(widths) - 1)]
    cfg = ModelInfo(f"Bspline-k{order}",
                    f"external baseline: cubic B-spline G={grid_size} k={order} [{a:g},{b:g}] "
                    f"n_basis={grid_size + order}",
                    grid_size=grid_size, order=order, a=a, b=b, dtype=dtype)
    return EdgeKAN(layers, cfg, widths)


# -- former bench.grant_bench.edges_own and T-ML-12c compute12c ----------------------------------
def rbf_layer(n_in: int, n_out: int, m: int, width_ratio: float = 1.0, centers=(-2.0, 2.0),
              base: bool = True, layernorm: Optional[bool] = None) -> EdgeKANLayer:
    """Former edges_own.RBFLayer (FastKAN type). LayerNorm(n_in) on the RBF input only when
    n_in > 2 by default; base branch silu(x) on the raw input, bound 1/sqrt(n_in)."""
    c0, c1 = centers
    use_ln = (n_in > 2) if layernorm is None else bool(layernorm)
    if use_ln and n_in <= 2:
        raise ValueError("LayerNorm on inputs of dimension <= 2 is not used (T-ML-10-p6)")
    bs = GaussianRBFBasis(m, c0, c1, width_ratio=width_ratio, dtype=_DT)
    norm = nn.LayerNorm(n_in, dtype=_DT) if use_ln else None
    return EdgeKANLayer(n_in, n_out, bs, init="randn", init_std=0.1,
                        base="silu" if base else None, base_bound="inv_sqrt_in",
                        input_norm=norm)


def cheb_layer(n_in: int, n_out: int, deg: int, a: float = 1.0, use_tanh: bool = True,
               init_mult: float = 1.0) -> EdgeKANLayer:
    """Former edges_own.ChebLayer (ChebyKAN): s = tanh(x)/a or x/a, recurrence,
    coef ~ init_mult/(n_in (deg+1)) * N(0, 1)."""
    bs = ChebyshevBasis(deg, input_map="tanh" if use_tanh else "linear", scale=a, dtype=_DT)
    return EdgeKANLayer(n_in, n_out, bs, init="randn", init_std=init_mult / (n_in * (deg + 1)))


def cheb_vec_layer(n_in: int, n_out: int, deg: int, a: float = 1.0, use_tanh: bool = True,
                   dtype: torch.dtype = _DT) -> EdgeKANLayer:
    """Former T-ML-12c compute12c.ChebVecLayer: T_k(s) = cos(k arccos s), s clamped to [-1, 1].

    Init draws N(0, 1) * 1/(n_in (deg+1)); the former code divided instead of multiplying, so the
    coefficients agree to rounding (~1e-16 relative), not bitwise."""
    bs = ChebyshevBasis(deg, input_map="tanh" if use_tanh else "linear", scale=a,
                        method="trig", dtype=dtype)
    return EdgeKANLayer(n_in, n_out, bs, init="randn", init_std=1.0 / (n_in * (deg + 1)),
                        dtype=dtype)


def fourier_layer(n_in: int, n_out: int, G: int, w0: float = 1.0,
                  smooth_init: bool = True) -> EdgeKANLayer:
    """Former edges_own.FourierLayer (FourierKAN, GistNoesis): cos/sin(k w0 x), k = 1..G, bias.

    Init as the former code: a first N(0, 1) draw (discarded) and a second draw divided by
    sqrt(n_in) * k^2 (smooth_init) or sqrt(n_in) * sqrt(G), both from the global RNG."""
    bs = FourierBasis(G, input_map="identity", omega=float(w0), constant=False,
                      order="cos_sin", dtype=_DT)
    lay = EdgeKANLayer(n_in, n_out, bs, init="randn", init_std=1.0, bias=True)
    k = torch.arange(1, G + 1, dtype=_DT)
    norm = k ** 2 if smooth_init else torch.full_like(k, math.sqrt(G))
    with torch.no_grad():
        lay.coef.copy_(torch.randn(n_out, n_in, 2 * G, dtype=_DT)
                       / (math.sqrt(n_in) * torch.cat([norm, norm])))
    return lay


# -- former kan2.competitors / kan2.competitor_nets ----------------------------------------------
def kan2_cubic_bspline(n: int, a: float = 0.0, b: float = 1.0) -> BSplineBasis:
    """Former kan2.competitors.CubicBSplineBasis: n intervals, n + 3 functions, cardinal form."""
    return BSplineBasis(n, 3, a, b, method="cardinal", cast_input=True, dtype=_DT)


def kan2_chebyshev(deg: int, a: float = -1.0, b: float = 1.0) -> ChebyshevBasis:
    """Former kan2.competitors.ChebyshevBasis: s = (2t - a - b)/(b - a), no clamping."""
    return ChebyshevBasis(deg, a, b, input_map="affine", cast_input=True, dtype=_DT)


def kan2_fourier(K: int, a: float = -1.0, b: float = 1.0) -> FourierBasis:
    """Former kan2.competitors.FourierBasis: (1, cos(k pi s), sin(k pi s)), n_basis = 2K + 1."""
    return FourierBasis(K, a, b, input_map="affine", constant=True, order="cos_sin",
                        cast_input=True, dtype=_DT)


def kan2_rbf(m: int, a: float = -1.0, b: float = 1.0, width=None) -> GaussianRBFBasis:
    """Former kan2.competitors.GaussianRBFBasis."""
    return GaussianRBFBasis(m, a, b, width, cast_input=True, dtype=_DT)


def basis_kan_layer(n_in: int, n_out: int, basis_per_input, init_scale: float = 0.1,
                    seed: int = 0) -> EdgeKANLayer:
    """Former kan2.competitor_nets.BasisKANLayer: one basis (shared) or a list of n_in bases;
    coef[:, p, :] = init_scale * randn(n_out, n_basis) from Generator().manual_seed(seed)."""
    return EdgeKANLayer(n_in, n_out, basis_per_input, init="randn_per_input",
                        init_std=init_scale, seed=seed)
