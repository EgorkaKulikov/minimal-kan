"""minimal_kan.nn: gradients, 'nodal' Lambda rebuild, KANLinear signature and exact refine."""
import inspect

import pytest
import torch

import minimal_kan.nn as N
from minimal_kan.basis import LocalTrig, Poly, Trig

DT = torch.float64


def _x(n_in, n=32, seed=0):
    return torch.rand(n, n_in, dtype=DT, generator=torch.Generator().manual_seed(seed)) * 1.8 - 0.9


def test_gradcheck_inputs_coefficients_and_shape():
    gen = LocalTrig(1.3, trainable=True)
    layer = N.KANLayer(2, 2, N.EdgeSpec(gen, n=5), base="silu")
    x = _x(2, 6).requires_grad_(True)
    params = [layer.params[0], layer.w_base, gen.gamma]
    assert torch.autograd.gradcheck(lambda z, *_: layer(z), (x, *params))


def test_shape_gradient_matches_finite_difference():
    gen = LocalTrig(1.3, trainable=True)
    layer = N.KANLayer(2, 1, N.EdgeSpec(gen, n=6))
    x = _x(2)
    layer(x).sum().backward()
    g_auto = float(gen.gamma.grad)
    eps = 1e-6
    with torch.no_grad():
        vals = []
        for s in (1, -1):
            gen.gamma.add_(s * eps)
            vals.append(float(layer(x).sum()))
            gen.gamma.sub_(s * eps)
    assert abs(g_auto - (vals[0] - vals[1]) / (2 * eps)) <= 1e-6 * max(1.0, abs(g_auto))


def test_nodal_lambda_follows_trainable_shape():
    gen = Trig(2.0, trainable=True)
    layer = N.KANLayer(2, 2, N.EdgeSpec(gen, n=6, param="nodal"))
    opt = torch.optim.SGD(layer.parameters(), lr=0.05)
    x = _x(2)
    for _ in range(5):
        opt.zero_grad()
        layer(x).pow(2).sum().backward()
        opt.step()
    layer(x)                                    # the next forward sees the new shape parameter
    stored = layer.lam_matrix(0, 0).clone()
    layer.rebuild_qi()
    assert abs(float(gen.gamma.detach()) - 2.0) > 1e-4
    assert torch.equal(stored, layer.lam_matrix(0, 0))


def test_function_init_starts_every_family_from_the_same_function():
    t = torch.linspace(-1, 1, 201, dtype=DT)
    outs = []
    for gen in (Poly(), LocalTrig(2.0)):
        layer = N.KANLayer(2, 2, N.EdgeSpec(gen, n=16), init=N.InitConfig("function", 0.1))
        layer.reset_parameters(torch.Generator().manual_seed(1))
        outs.append(layer.edge_functions(t).detach())
    assert float((outs[0] - outs[1]).abs().max()) <= 1e-3      # same g_0 up to the projection error


def test_clamp_is_counted_and_warned():
    layer = N.KANLayer(1, 1, N.EdgeSpec(Poly(), n=4))
    with pytest.warns(RuntimeWarning, match="outside"):
        layer(torch.linspace(-3, 3, 100, dtype=DT).unsqueeze(-1))
    assert 0.6 < layer.clip_fraction() < 0.7


def test_errors():
    with pytest.raises(ValueError):
        N.EdgeSpec(Poly(), param="dense")
    with pytest.raises(ValueError):
        N.KANLayer(2, 1, [N.EdgeSpec(Poly())] * 3)
    with pytest.raises(ValueError):
        N.KANLayer(2, 1, N.EdgeSpec(Poly()), base_init="kaiming")
    with pytest.raises(ValueError):
        N.KANLayer(2, 1, N.EdgeSpec(Poly()))(torch.zeros(4, 3, dtype=DT))
    with pytest.raises(ValueError):
        N.KAN([3], N.EdgeSpec(Poly()))


def test_kanlinear_signature_matches_efficient_kan():
    ek = pytest.importorskip("efficient_kan")
    ours = list(inspect.signature(N.KANLinear.__init__).parameters)
    theirs = list(inspect.signature(ek.KANLinear.__init__).parameters)
    assert ours[:len(theirs)] == theirs
    with pytest.raises(ValueError):
        N.KANLinear(2, 3, spline_order=3)


@pytest.mark.parametrize("family,kw", [("B", {}), ("T", {"gamma": 2.0}), ("H", {"p": 1.5}),
                                       ("H", {"p": 1.0, "q": 2.0})])
def test_kanlinear_refine_is_exact(family, kw):
    K = N.KANLinear(2, 3, grid_size=4, family=family, **kw)
    x = _x(2, 200, 3)
    y = K(x)
    resid = K.refine(8)
    assert resid <= 1e-12 and K.grid_size == 8
    assert float((K(x) - y).abs().max()) <= 1e-12
    reg = K.regularization_loss()
    assert torch.isfinite(reg)
    with pytest.raises(ValueError):
        K.refine(12)
