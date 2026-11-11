"""Former structured competing bases of core (Fourier / Sine / Chebyshev, global support) -- thin
wrappers over ``minimal_kan.baselines`` (deprecated; docs/migration/baselines.md).

Same signatures, defaults, random draws and values as before: the input is clamped to [a, b]
(running clamped fraction) and mapped by s = 2(t - a)/(b - a) - 1; Fourier columns [1], sin.., cos..
with K = n_basis // 2 (constant only for odd n_basis); coefficients ~ N(0, (sigma_c/sqrt(n_basis))^2);
base branch silu of the clamped input with the Xavier bound.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch

from minimal_kan.baselines import global_bases as _gb
from minimal_kan.baselines import layers as _L
from minimal_kan.baselines.factories import STRUCTURED_KINDS as BASIS_KINDS
from minimal_kan.baselines.factories import equalize_budget

__all__ = ["FourierEdgeBasis", "SineEdgeBasis", "ChebyshevEdgeBasis",
           "StructuredKANLayer", "StructuredKAN", "equalize_budget",
           "BASIS_KINDS"]

_KW = dict(input_map="unit", clamp=True)


class FourierEdgeBasis(_gb.FourierBasis):
    """{1, sin(k pi s), cos(k pi s)} in s in [-1, 1] (KAF/FKAN type); global support."""

    def __init__(self, n_basis: int, a: float = -1.0, b: float = 1.0,
                 dtype: torch.dtype = torch.float64):
        n = int(n_basis)
        super().__init__(n // 2, a, b, constant=(n % 2 == 1), order="sin_cos", dtype=dtype, **_KW)
        self.n_harm, self.has_const = self.K, self.constant


class SineEdgeBasis(_gb.SineBasis):
    """{sin(k pi (s+1)/2)}, k = 1..n_basis (SineKAN type); global support."""

    def __init__(self, n_basis: int, a: float = -1.0, b: float = 1.0,
                 dtype: torch.dtype = torch.float64):
        super().__init__(n_basis, a, b, dtype=dtype, **_KW)


class ChebyshevEdgeBasis(_gb.ChebyshevBasis):
    """T_0..T_{n_basis-1} of s (Chebyshev-KAN type), three-term recurrence; global support."""

    def __init__(self, n_basis: int, a: float = -1.0, b: float = 1.0,
                 dtype: torch.dtype = torch.float64):
        super().__init__(int(n_basis) - 1, a, b, dtype=dtype, **_KW)


def _make_basis(kind: str, n_basis: int, a: float, b: float, dtype: torch.dtype):
    if kind == "fourier":
        return FourierEdgeBasis(n_basis, a, b, dtype)
    if kind == "sine":
        return SineEdgeBasis(n_basis, a, b, dtype)
    if kind == "chebyshev":
        return ChebyshevEdgeBasis(n_basis, a, b, dtype)
    raise ValueError(f"kind must be one of {BASIS_KINDS}, got {kind!r}")


class StructuredKANLayer(_L.EdgeKANLayer):
    """g_{q,p}(t) = sum_i c_{q,p,i} B_i(t) + w^b_{q,p} silu(clamp(t))."""

    def __init__(self, n_in: int, n_out: int, kind: str, n_basis: int,
                 a: float = -1.0, b: float = 1.0, use_base: bool = False,
                 sigma_c: float = 0.1, dtype: torch.dtype = torch.float64,
                 basis=None):
        bs = basis if basis is not None else _make_basis(kind, n_basis, a, b, dtype)
        super().__init__(n_in, n_out, bs, init="normal", init_std=float(sigma_c) / (bs.n_basis ** 0.5),
                         base="silu_clamped" if use_base else None, base_bound="xavier",
                         dtype=dtype)
        self.kind, self.use_base, self.sigma_c = kind, bool(use_base), float(sigma_c)
        self.a, self.b = float(a), float(b)


class _StructuredCfgShim:
    """BasisConfig-like description for the common training harness."""

    def __init__(self, kind: str, n_basis: int, a: float, b: float, dtype: torch.dtype):
        self.family = kind
        self.n_basis, self.a, self.b, self.dtype = n_basis, a, b, dtype

    def describe(self) -> str:
        return (f"structured {self.family}: n_basis={self.n_basis} "
                f"[{self.a:g},{self.b:g}] (носитель ГЛОБАЛЬНЫЙ)")


class StructuredKAN(_L.EdgeKAN):
    """Multi-layer KAN on a global structured basis (interface of MinimalSplineKAN)."""

    def __init__(self, widths: Sequence[int], kind: str, n_basis: int,
                 a: float = -1.0, b: float = 1.0, use_base: bool = False,
                 sigma_c: float = 0.1, dtype: torch.dtype = torch.float64,
                 share_basis: bool = True):
        widths = list(widths)
        if len(widths) < 2:
            raise ValueError(f"widths must have >= 2 entries, got {widths}")
        shared = _make_basis(kind, n_basis, a, b, dtype) if share_basis else None
        layers = [StructuredKANLayer(widths[i], widths[i + 1], kind, n_basis, a, b,
                                     use_base=use_base, sigma_c=sigma_c, dtype=dtype,
                                     basis=shared)
                  for i in range(len(widths) - 1)]
        super().__init__(layers, _StructuredCfgShim(kind, n_basis, a, b, dtype), widths)
        self.kind, self.share_basis = kind, bool(share_basis)

    def reset_parameters(self, generator: Optional[torch.Generator] = None) -> None:
        for lay in self.layers:
            lay.reset_parameters(generator)

    def extra_repr(self) -> str:
        return (f"widths={self.widths}, kind={self.kind}, "
                f"n_basis={self.cfg.n_basis}, params={self.n_trainable()}")
