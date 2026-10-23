"""Tests of the fused sparse layers of protocol T-ML-12c-p1."""
import os
import sys

import numpy as np
import pytest
import torch


from minimal_kan.core.minimal_spline_basis import BasisConfig  # noqa: E402
from minimal_kan.core.kan_layer import MinimalSplineKANLayer  # noqa: E402
from minimal_kan.bench.grant_bench.ms_fused import MSFusedLayer  # noqa: E402
from minimal_kan.bench.grant_bench.sparse_bspline import SparseBSplineLayer, bspline_sparse  # noqa: E402

DT = torch.float64
FAMS = [("B", {}), ("T", dict(gamma=3.0)), ("H", dict(p=2.0, q=2.0)),
        ("EP", dict(l1=-1.0, l2=-3.0)), ("ET", dict(mu=1.0, gamma=3.0))]


def _x(B, n_in, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (2 * torch.rand(B, n_in, generator=g, dtype=DT) - 1) * 0.999


@pytest.mark.parametrize("fam,kw", FAMS)
@pytest.mark.parametrize("n", [6, 61])
def test_ms_fused_matches_library(fam, kw, n):
    torch.manual_seed(1)
    cfg = BasisConfig(fam, n=n, eval_mode="dense", **kw)
    fused = MSFusedLayer(2, 3, cfg)
    ref = MinimalSplineKANLayer(2, 3, cfg, use_base=False)
    with torch.no_grad():
        ref.coef.copy_(fused.coef)
    x1 = _x(257, 2).requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1, y2 = fused(x1), ref(x2)
    assert torch.max(torch.abs(y1 - y2)).item() <= 1e-13
    w = torch.randn_like(y1)
    (y1 * w).sum().backward()
    (y2 * w).sum().backward()
    assert torch.max(torch.abs(fused.coef.grad - ref.coef.grad)).item() <= 1e-12
    assert torch.max(torch.abs(x1.grad - x2.grad)).item() <= 1e-10 * max(1.0, x2.grad.abs().max().item())


@pytest.mark.parametrize("fam,kw", FAMS[:3])
def test_ms_fused_gradcheck(fam, kw):
    torch.manual_seed(2)
    lay = MSFusedLayer(2, 2, BasisConfig(fam, n=8, **kw))
    x = _x(5, 2, seed=3).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda xx, cc: __import__("minimal_kan.bench.grant_bench.local_fused", fromlist=["x"])
                                    .local_fused(xx, cc, lay._eval), (x, lay.coef), eps=1e-7, atol=1e-6)


@pytest.mark.parametrize("k", [2, 3])
@pytest.mark.parametrize("G", [5, 64, 509])
def test_sparse_bspline_matches_scipy_and_effkan(k, G):
    from scipy.interpolate import BSpline
    a, b = -1.0, 1.0
    h = (b - a) / G
    inner = np.linspace(a, b, G + 1)
    knots = np.concatenate([a - h * np.arange(k, 0, -1), inner, b + h * np.arange(1, k + 1)])
    t = np.concatenate([np.linspace(a, b, 1001), np.random.default_rng(0).uniform(a, b, 999)])
    D = BSpline.design_matrix(t, knots, k).toarray()
    vals, _, idx = bspline_sparse(torch.as_tensor(t, dtype=DT), G, k, a, b)
    S = torch.zeros(t.size, G + k, dtype=DT).scatter(-1, idx, vals).numpy()
    assert np.max(np.abs(S - D)) <= 1e-13
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        from efficient_kan import KANLinear
        lay = KANLinear(1, 1, grid_size=G, spline_order=k, grid_range=[a, b])
        E = lay.b_splines(torch.as_tensor(t[t < b], dtype=DT).view(-1, 1))[:, 0, :].detach().numpy()
    finally:
        torch.set_default_dtype(old)
    assert np.max(np.abs(S[t < b] - E)) <= 1e-12


@pytest.mark.parametrize("k", [2, 3])
def test_sparse_bspline_layer_dense_and_grad(k):
    torch.manual_seed(4)
    G = 37
    lay = SparseBSplineLayer(2, 3, G, k)
    x = _x(300, 2, seed=5).requires_grad_(True)
    y = lay(x)
    v, d, i = bspline_sparse(x.detach(), G, k)
    W = torch.zeros(300, 2, G + k, dtype=DT).scatter(-1, i, v)
    yd = torch.einsum("bpj,qpj->bq", W, lay.coef)
    assert torch.max(torch.abs(y - yd)).item() <= 1e-13
    xs = _x(4, 2, seed=6).requires_grad_(True)
    from minimal_kan.bench.grant_bench.local_fused import local_fused
    assert torch.autograd.gradcheck(lambda xx, cc: local_fused(xx, cc, lay._eval), (xs, lay.coef),
                                    eps=1e-7, atol=1e-6)
