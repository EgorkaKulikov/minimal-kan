"""core and kan2 implement the same quadratic minimal-spline basis: values must agree.

The two implementations differ in interface (core: BasisConfig on a uniform grid, dense
(..., n+2) via ``basis``; kan2: arbitrary nodes, dense via ``eval``), see docs/api.md.
"""
import pytest
import torch

from minimal_kan import kan2
from minimal_kan.core import BasisConfig, MinimalSplineBasis

N, A, B = 8, -1.0, 1.0


@pytest.mark.parametrize("family,gamma_h", [("B", None), ("T", 1e-3), ("T", 0.125),
                                            ("T", 1.0), ("T", 2.0), ("T", 3.0)])
def test_core_and_kan2_bases_agree(family, gamma_h):
    h = (B - A) / N
    kw = {} if gamma_h is None else {"gamma": gamma_h / h}
    cfg = BasisConfig(family, n=N, a=A, b=B, **kw)
    t = torch.linspace(A, B, 401, dtype=torch.float64)
    w_core = MinimalSplineBasis(cfg).basis(t)
    nodes = torch.linspace(A, B, N + 1, dtype=torch.float64)
    gen = kan2.Poly() if family == "B" else kan2.Trig(kw["gamma"])
    w_kan2 = kan2.MinimalSplineBasis(nodes, gen).eval(t)
    assert w_core.shape == w_kan2.shape == (401, N + 2)
    assert float((w_core - w_kan2).abs().max()) <= 1e-12
