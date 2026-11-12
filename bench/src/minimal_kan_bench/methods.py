"""Methods (models) by registry name; every factory is ``factory(widths, **params) -> nn.Module``.

Only the library (``minimal_kan.basis``, ``minimal_kan.nn``, ``minimal_kan.baselines``) is used:
the deprecated ``minimal_kan.core`` / ``minimal_kan.kan2`` / ``minimal_kan.bench`` wrappers are
not.  Shape parameters follow the synthetic protocols:

* ``minimal-kan`` family B | T (gamma) | H (kappa: H_kappa = H(p = q = kappa); or p, q) |
  EP (p, q: span{1, e^{-pt}, e^{-qt}}) | ET (mu, gamma: span{1, e^{-mu t}cos, e^{-mu t}sin});
  ``n`` grid intervals on [a, b]; ``base`` None | "silu".
* rivals: ``chebyshev-kan`` / ``fourier-kan`` / ``sine-kan`` (n_basis), ``bspline-kan``
  (grid_size, order), ``mlp`` (hidden widths or depth + budget), ``efficient-kan``, ``pykan``
  (external, extra ``minimal-kan[bench]``; built in float64 like the data of the bench tasks, whatever
  the process default dtype is).
"""
from __future__ import annotations

import contextlib
from typing import Any, Dict, Iterator, Optional, Sequence

import torch

from .registry import register

__all__ = ["build_method", "generating_for", "REFERENCE_SHAPE"]

REFERENCE_SHAPE: Dict[str, Dict[str, float]] = {
    "T": {"gamma": 3.0}, "H": {"kappa": 3.0}, "EP": {"p": 1.0, "q": 3.0},
    "ET": {"mu": 1.0, "gamma": 1.4}}


def generating_for(family: str, trainable: bool = False, **shape: float):
    """Generating space of a minimal-spline family (reference shape values when omitted)."""
    from minimal_kan import basis as BS
    s = dict(REFERENCE_SHAPE.get(family, {}))
    s.update({k: v for k, v in shape.items() if v is not None})
    if family == "B":
        return BS.Poly()
    if family == "T":
        return BS.LocalTrig(float(s["gamma"]), trainable=trainable)
    if family == "H":
        p = float(s.get("p", s["kappa"]))
        q = float(s.get("q", p))
        return BS.LocalHyp(p, trainable=trainable) if p == q else BS.Hyp(p, q, trainable=trainable)
    if family == "EP":
        return BS.ExpRates(-float(s["q"]), -float(s["p"]), trainable=trainable)
    if family == "ET":
        return BS.DampedTrig(float(s["mu"]), float(s["gamma"]), trainable=trainable)
    raise ValueError(f"minimal-kan family must be B, T, H, EP or ET, got {family!r}")


@register("method", "minimal-kan", aliases=["ms"],
          doc="KAN on minimal splines (minimal_kan.nn.KAN); family B|T|H|EP|ET, n, shape")
def _minimal_kan(widths: Sequence[int], family: str = "B", n: int = 8, a: float = -1.0,
                 b: float = 1.0, base: Optional[str] = None, trainable_shape: bool = False,
                 param: str = "coef", **shape: float) -> torch.nn.Module:
    from minimal_kan import nn as N
    g = generating_for(family, trainable=trainable_shape, **shape)
    return N.KAN(list(widths), N.EdgeSpec(g, n=int(n), a=a, b=b, param=param), base=base)


def _structured(kind: str):
    def factory(widths: Sequence[int], n_basis: int = 10, a: float = -1.0, b: float = 1.0,
                use_base: bool = False, sigma_c: float = 0.1) -> torch.nn.Module:
        from minimal_kan import baselines as B
        return B.structured_kan(list(widths), kind, int(n_basis), a=a, b=b, use_base=use_base,
                                sigma_c=sigma_c)
    return factory


for _kind in ("chebyshev", "fourier", "sine"):
    register("method", f"{_kind}-kan", doc=f"KAN with global {_kind} edge bases "
                                            "(minimal_kan.baselines.structured_kan)")(_structured(_kind))


@register("method", "bspline-kan", aliases=["cubicB"],
          doc="KAN with polynomial B-spline edges (minimal_kan.baselines.bspline_kan)")
def _bspline_kan(widths: Sequence[int], grid_size: int = 8, order: int = 3, a: float = -1.0,
                 b: float = 1.0, use_base: bool = False, sigma_c: float = 0.1) -> torch.nn.Module:
    from minimal_kan import baselines as B
    return B.bspline_kan(list(widths), grid_size=int(grid_size), order=int(order), a=a, b=b,
                         use_base=use_base, sigma_c=sigma_c)


@register("method", "mlp", doc="MLP (minimal_kan.baselines.MLP); hidden=[...] or depth + budget")
def _mlp(widths: Sequence[int], hidden: Optional[Sequence[int]] = None, act: str = "tanh",
         depth: Optional[int] = None, budget: Optional[int] = None) -> torch.nn.Module:
    from minimal_kan import baselines as B
    n_in, n_out = int(widths[0]), int(widths[-1])
    if hidden is None:
        if depth is None or budget is None:
            hidden = list(widths[1:-1]) or [32]
        else:
            w, _ = B.mlp_width_for_budget(n_in, n_out, int(depth), int(budget))
            hidden = [w] * int(depth)
    return B.MLP([n_in, *[int(h) for h in hidden], n_out], act)


@contextlib.contextmanager
def _default_dtype(dtype: torch.dtype) -> Iterator[None]:
    """External KANs take their dtype from the process default; build them in ``dtype``, then restore."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


@register("method", "efficient-kan", doc="efficient-kan KANLinear stack (external, extra bench; float64)")
def _efficient_kan(widths: Sequence[int], grid_size: int = 8, spline_order: int = 3,
                   base: bool = True) -> torch.nn.Module:
    from minimal_kan import baselines as B
    with _default_dtype(torch.float64):
        return B.EffKANNet(list(widths), int(grid_size), spline_order=int(spline_order), base=base)


@register("method", "pykan", doc="pykan KAN (external, extra bench; float64)")
def _pykan(widths: Sequence[int], num: int = 8, k: int = 3, base: bool = True) -> torch.nn.Module:
    from minimal_kan import baselines as B
    with _default_dtype(torch.float64):
        return B.PykanNet(list(widths), int(num), k=int(k), base=base)


def build_method(name: str, widths: Sequence[int], params: Optional[Dict[str, Any]] = None
                 ) -> torch.nn.Module:
    from .registry import get
    return get("method", name)(list(widths), **(params or {}))
