"""NU-07: autograd == derivative() at and beyond the ends; AR-11: vmap(jacrev(...)) through the basis."""
import pytest
import torch
from torch.func import jacrev, vmap

import minimal_kan.nn as N
from minimal_kan.basis import LocalTrig, MinimalSplineBasis, Poly

DT = torch.float64


@pytest.mark.parametrize("family,kw", [("B", {}), ("T", {"gamma": 2.0})])
def test_autograd_equals_derivative_at_ends(family, kw):
    torch.manual_seed(0)
    K = N.KANLinear(1, 1, grid_size=5, family=family, **kw)
    x = torch.tensor([[-3.0], [-1.0], [-0.5], [1.0], [3.0]], dtype=DT, requires_grad=True)
    (g,) = torch.autograd.grad(K(x).sum(), x)
    d = K.layer.derivative(x.detach(), 1, outside="zero")
    assert float((g - d).abs().max()) <= 1e-13, torch.cat([g, d], 1)
    d_b = K.layer.derivative(x.detach(), 1)                              # default: stored convention
    assert float((g[1:4] - d_b[1:4]).abs().max()) <= 1e-13                # ends and inside agree


def test_derivative_at_ends_is_one_sided_from_inside():
    B = MinimalSplineBasis.uniform(5, -1.0, 1.0, LocalTrig(1.5))
    c = torch.linspace(0.2, 1.4, 7, dtype=DT)
    for t0, s in ((-1.0, 1.0), (1.0, -1.0)):
        eps = 1e-7
        fd = float((B.dense(torch.tensor([t0 + s * eps], dtype=DT)) @ c
                    - B.dense(torch.tensor([t0], dtype=DT)) @ c) / (s * eps))
        d = float(B.dense(torch.tensor([t0], dtype=DT), 1) @ c)
        assert abs(fd - d) <= 1e-5


def test_vmap_jacrev_through_layer():
    layer = N.KANLayer(2, 3, N.EdgeSpec(Poly(), n=6), base="silu")
    x = torch.rand(7, 2, dtype=DT, generator=torch.Generator().manual_seed(1)) * 2.4 - 1.2
    J = vmap(jacrev(lambda z: layer(z)))(x)                 # (7, 3, 2)
    ref = torch.stack([torch.autograd.functional.jacobian(layer, xi) for xi in x])
    assert J.shape == (7, 3, 2) and float((J - ref).abs().max()) <= 1e-13


def test_clip_fraction_kept_outside_transforms():
    B = MinimalSplineBasis.uniform(4, -1.0, 1.0, Poly())
    with pytest.warns(RuntimeWarning):
        B.dense(torch.tensor([-2.0, 0.0, 0.5, 2.0], dtype=DT))
    assert B.clip_fraction() == 0.5
    vmap(lambda t: B.dense(t))(torch.tensor([[3.0], [0.0]], dtype=DT))
    assert B.clip_fraction() == 0.5                        # no statistics under vmap
