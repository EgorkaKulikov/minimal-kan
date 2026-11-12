"""NU-01: in 'nodal' parametrisation the shape gradient includes d Lambda / d shape."""
import pytest
import torch

import minimal_kan.nn as N
from minimal_kan.basis import LocalHyp, LocalTrig, Poly, Trig

DT = torch.float64
X = torch.linspace(-0.95, 0.95, 37, dtype=DT).unsqueeze(-1)


def _loss(layer):
    return (layer(X) ** 2).sum()


@pytest.mark.parametrize("make,name", [(lambda: LocalTrig(2.0, trainable=True), "gamma"),
                                       (lambda: Trig(2.0, trainable=True), "gamma"),
                                       (lambda: LocalHyp(1.5, trainable=True), "kappa")])
def test_nodal_shape_gradient_is_full_derivative(make, name):
    gen = make()
    layer = N.KANLayer(1, 1, N.EdgeSpec(gen, n=8, param="nodal"))
    prm = getattr(gen, name)
    _loss(layer).backward()
    g_auto = float(prm.grad)
    s0, eps = float(prm.detach()), 1e-6
    vals = []
    for s in (s0 + eps, s0 - eps):
        with torch.no_grad():
            prm.fill_(s)
            vals.append(float(_loss(layer)))      # Lambda is rebuilt for the moved shape
    with torch.no_grad():
        prm.fill_(s0)
    g_fd = (vals[0] - vals[1]) / (2 * eps)
    assert abs(g_auto - g_fd) <= 1e-6 * max(1.0, abs(g_fd)), (g_auto, g_fd)


def test_nodal_fixed_shape_values_unchanged():
    gen = Poly()
    layer = N.KANLayer(1, 2, N.EdgeSpec(gen, n=8, param="nodal"))
    ref = layer.params[0] @ layer.lam_matrix(0, 0).T     # fixed shape: the stored buffer, bitwise
    assert torch.equal(layer.coefficients()[:, 0, :], ref)
    assert layer(X).shape == (37, 2)


def test_nodal_trainable_values_equal_buffer_path():
    gen = LocalTrig(2.0, trainable=True)
    layer = N.KANLayer(1, 1, N.EdgeSpec(gen, n=8, param="nodal"))
    with torch.no_grad():
        y_buf = layer(X)
    y_graph = layer(X)
    assert float((y_graph - y_buf).abs().max()) <= 1e-13
