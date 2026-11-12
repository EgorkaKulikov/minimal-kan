"""AR-9 / NU-08: KANLinear in a float32 pipeline; AR-10: KANLinear.refine delegates to fit.refine."""
import pytest
import torch
import torch.nn as nn

import minimal_kan.nn as N
from minimal_kan.fit import refine as fit_refine

DT = torch.float64


def test_kanlinear_in_float32_sequential():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(4, 3).float(), nn.Tanh(), N.KANLinear(3, 5), nn.Linear(5, 2).float())
    x = torch.rand(16, 4, dtype=torch.float32)
    y = net(x)
    assert y.dtype == torch.float32 and y.shape == (16, 2)
    y.sum().backward()
    assert net[0].weight.grad is not None and net[2].layer.params[0].grad is not None


def test_kanlinear_float_cast_keeps_float64_and_output_follows_input():
    K = N.KANLinear(4, 8).float()
    assert all(p.dtype == DT for p in K.parameters())
    x = torch.rand(3, 4)
    assert K(x).dtype == torch.float32
    assert K(x.double()).dtype == DT


@pytest.mark.parametrize("family,kw", [("B", {}), ("T", {"gamma": 2.0}), ("H", {"p": 1.0, "q": 2.0})])
def test_kanlinear_refine_equals_fit_refine(family, kw):
    torch.manual_seed(1)
    K = N.KANLinear(2, 3, grid_size=4, family=family, **kw)
    old_basis = K.layer.bases[0]
    c_old = K.layer.coefficients().detach().clone()
    x = torch.rand(50, 2, dtype=DT) * 2 - 1
    y = K(x)
    resid = K.refine(8)
    ref = fit_refine(old_basis, c_old, 8)
    assert torch.equal(K.layer.coefficients().detach(), ref)
    assert resid <= 1e-12 and float((K(x) - y).abs().max()) <= 1e-12
