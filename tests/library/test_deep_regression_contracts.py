"""Numerical and API contracts not tied to stored platform-specific runs."""
import math

import pytest
import torch

from minimal_kan import basis as B, baselines as C, fit as F, nn as N

DT = torch.float64
NODES = [-0.8, -0.57, -0.1, 0.18, 0.7]


def close(a, b, atol=2e-10, rtol=2e-10):
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)


@pytest.mark.reference
@pytest.mark.parametrize("family,par,make", [
    ("B", (), B.Poly), ("T", (2.3,), lambda: B.Trig(2.3)),
    ("T", (1e-6,), lambda: B.LocalTrig(1e-6)),
    ("H", (2., 2.), lambda: B.Hyp(2., 2.)),
    ("H", (1., 3.), lambda: B.Hyp(1., 3.)),
    ("H", (1e-6, 1e-6), lambda: B.LocalHyp(1e-6)),
    ("EP", (1., 3.), lambda: B.ExpPair(1., 3.)),
    ("EP", (2., -1.), lambda: B.ExpRates(-2., 1.)),
    ("TE", (1000.,), lambda: B.TExp(1000.)),
    ("ET", (0.5, 2.5), lambda: B.ExpTrig(.5, 2.5)),
    ("ET", (-0.5, 2.5), lambda: B.DampedTrig(-.5, 2.5)),
])
def test_nonuniform_values_derivatives_and_join(family, par, make):
    basis = B.MinimalSplineBasis(torch.tensor(NODES, dtype=DT), make())
    ks = [k for k in range(basis.n) for _ in (0., .13, .63, 1.)]
    ts = [NODES[k] + s * (NODES[k+1] - NODES[k])
          for k in range(basis.n) for s in (0., .13, .63, 1.)]
    t, k = torch.tensor(ts, dtype=DT, requires_grad=True), torch.tensor(ks)
    for d in (0, 1, 2):
        if d < 2:
            ref = torch.tensor(B.reference.basis_values(family, par, NODES, ks, ts, d), dtype=DT)
        else:
            # The mpmath oracle supports d=0,1 only. Differentiate the already
            # independently checked first derivative within each prescribed cell.
            ref = torch.stack([torch.autograd.grad(v.sum(), t, retain_graph=True)[0]
                               for v in basis.eval_on(t, k, 1).unbind(-1)], -1)
        actual = basis.eval_on(t, k, d)
        close(actual, ref, atol=2e-10 * max(1., float(ref.abs().max())), rtol=2e-10)
        close(actual.sum(-1), torch.full_like(t, float(d == 0)), atol=2e-9)
        if d < 2:
            left = B.to_dense((k[3:-1:4, None] + torch.arange(3)), actual[3:-1:4], basis.n_basis)
            right = B.to_dense((k[4::4, None] + torch.arange(3)), actual[4::4], basis.n_basis)
            close(left, right, atol=2e-9)


@pytest.mark.parametrize("make", [B.Poly, lambda: B.Trig(1.3), lambda: B.LocalTrig(1.3),
    lambda: B.Hyp(1., 2.), lambda: B.LocalHyp(1.3), lambda: B.ExpPair(.7, 2.),
    lambda: B.ExpRates(-1.5, .8), lambda: B.TExp(1.7), lambda: B.ExpTrig(.4, 1.8),
    lambda: B.DampedTrig(-.4, 1.8), lambda: F.ReparamTrig(.7, .4), lambda: F.ReparamHyp(.7, .4)])
def test_chain_columns_reproduce_generating_frame(make):
    gen = make()
    basis = B.MinimalSplineBasis(torch.tensor(NODES, dtype=DT), gen)
    columns, origins = basis.chain_columns()
    k = torch.arange(basis.n)
    t = basis.x[:-1] + .37 * basis.x.diff()
    for d in (0, 1, 2):
        actual = torch.einsum("ki,kij->kj", basis.eval_on(t, k, d), columns)
        close(actual, gen.phi(t - origins, d), atol=1e-9)


@pytest.mark.parametrize("make", [lambda: B.LocalTrig(1.3, trainable=True),
    lambda: B.LocalHyp(1.3, trainable=True), lambda: B.ExpRates(-1.5, .8, trainable=True),
    lambda: B.DampedTrig(-.4, 1.8, trainable=True)])
@pytest.mark.parametrize("deriv", [0, 1])
def test_shape_frame_derivative_matches_autograd(make, deriv):
    gen = make()
    t = torch.tensor([-.72, -.013, 0., .18, .63], dtype=DT)
    for name, p in gen.shape_params().items():
        y = gen.phi(t, deriv)
        jac = torch.stack([torch.autograd.grad(v, p, retain_graph=True)[0]
                           for v in y.reshape(-1)]).reshape_as(y)
        close(gen.dphi_ds(t, deriv, name), jac, atol=1e-9)
        with pytest.raises(ValueError):
            gen.dphi_ds(t, deriv, "unknown")


def _custom(sigma, ds, d2s, shift=False):
    return B.Custom(lambda t: t, torch.ones_like, torch.zeros_like, sigma, ds, d2s,
                    shift_invariant=shift)


@pytest.mark.parametrize("shift", [False, True])
def test_custom_polynomial_matches_native_basis(shift):
    gen = _custom(lambda t: t.square(), lambda t: 2*t, lambda t: 2*torch.ones_like(t), shift)
    x = torch.tensor(NODES, dtype=DT)
    basis = B.MinimalSplineBasis(x, gen)
    native = B.MinimalSplineBasis(x, B.Poly())
    assert basis.wronskian_report["method"] == "numeric"
    assert basis.wronskian_report["status"] == "ok"
    t = torch.linspace(NODES[0], NODES[-1], 49, dtype=DT)
    for d in (0, 1, 2):
        close(basis.dense(t, d), native.dense(t, d))
    assert basis.eval() is basis and not basis.training
    assert basis.is_static
    with pytest.raises(ValueError, match="deriv"):
        basis.dense(t, 3)


@pytest.mark.parametrize("power", [1, 3])
def test_custom_degenerate_wronskian_rejected(power):
    if power == 1:
        gen = _custom(lambda t: t, torch.ones_like, torch.zeros_like)
    else:
        gen = _custom(lambda t: t**3, lambda t: 3*t*t, lambda t: 6*t)
    x = torch.tensor([-1., 0., 1.], dtype=DT)
    assert B.check_wronskian(gen, x, strict=False)["status"] == "error"
    with pytest.raises(ValueError, match="Wronskian check failed"):
        B.MinimalSplineBasis(x, gen)


@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("input_grad,coef_grad", [(True, True), (False, True), (True, False), (False, False)])
def test_sparse_bspline_forward_backward_against_cox_de_boor(degree, input_grad, coef_grad):
    a, b, g = -.7, 1.3, 5
    layer = C.SparseBSplineLayer(3, 2, g, degree, a, b)
    with torch.no_grad():
        layer.coef.copy_(torch.sin(torch.arange(layer.coef.numel(), dtype=DT)).reshape_as(layer.coef))
    layer.coef.requires_grad_(coef_grad)
    x = torch.tensor([[-1., -.51, .88], [.16, 1.5, -.11], [.91, .31, -.63]], dtype=DT,
                     requires_grad=input_grad)
    basis = C.BSplineBasis(g, degree, a, b, clamp=True)
    expected = torch.einsum("bpk,qpk->bq", basis(x), layer.coef)
    actual = layer(x)
    close(actual, expected)
    with torch.no_grad():
        close(layer(x), expected)
    variables = tuple(v for v in (x, layer.coef) if v.requires_grad)
    if variables:
        w = torch.tensor([[.3, -.5], [.2, .7], [-.4, .9]], dtype=DT)
        for got, want in zip(torch.autograd.grad((actual*w).sum(), variables),
                             torch.autograd.grad((expected*w).sum(), variables)):
            close(got, want)


def test_cardinal_cubic_derivatives_and_clamping():
    a, b = -.7, 1.3
    x = torch.tensor([-.61, -.23, .11, .55, 1.11], dtype=DT, requires_grad=True)
    cardinal = C.BSplineBasis(5, 3, a, b, method="cardinal", clamp=True)
    dense = C.BSplineBasis(5, 3, a, b, clamp=True)
    close(cardinal(x), dense(x))
    for i in range(dense.n_basis):
        g, = torch.autograd.grad(dense(x)[:, i].sum(), x, create_graph=True)
        h, = torch.autograd.grad(g.sum(), x)
        close(cardinal.eval(x, 1)[:, i], g)
        close(cardinal.eval(x, 2)[:, i], h)
    cardinal.reset_clip_stats()
    assert cardinal.clip_fraction() == 0
    close(cardinal([-1., 2.]), cardinal([a, b]))
    assert cardinal.clip_fraction() == .5
    assert cardinal.eval() is cardinal and not cardinal.training


def test_global_bases_analytic_values_and_second_derivatives():
    t = torch.tensor([-.31, .13, .55], dtype=DT)
    sine = C.SineBasis(3, -1., 2.)
    close(sine(t), torch.sin(math.pi * (t[:, None]+1)/3 * torch.arange(1, 4, dtype=DT)))
    fourier = C.FourierBasis(3, input_map="linear", scale=2., omega=1.7, order="sin_cos")
    k = torch.arange(1, 4, dtype=DT) * .85
    close(fourier.eval(t, 2), torch.cat([torch.zeros_like(t[:, None]),
        -k*k*torch.sin(t[:, None]*k), -k*k*torch.cos(t[:, None]*k)], -1))
    rbf = C.kan2_rbf(4, -1., 2., width=.37)
    r = (t[:, None] - torch.linspace(-1., 2., 4, dtype=DT))/.37
    close(rbf(t), torch.exp(-r*r))
    close(rbf.eval(t, 2), (4*r*r-2)/.37**2*torch.exp(-r*r))
    close(C.ChebyshevBasis(4, method="trig")(t), C.ChebyshevBasis(4)(t))


@pytest.mark.parametrize("factory", [lambda: C.BSplineBasis(0), lambda: C.BSplineBasis(4, 0),
    lambda: C.BSplineBasis(4, method="unknown"), lambda: C.BSplineBasis(input_map="affine"),
    lambda: C.BSplineBasis(a=1, b=0), lambda: C.ChebyshevBasis(3, method="unknown"),
    lambda: C.GaussianRBFBasis(1), lambda: C.rbf_layer(2, 1, 4, layernorm=True),
    lambda: B.Trig(0), lambda: B.ExpRates(1, 1), lambda: B.DampedTrig(0, 0),
    lambda: N.KANLinear(2, 1, family="T"), lambda: N.KANLinear(2, 1, family="H"),
    lambda: N.KANLinear(2, 1, family="unknown"), lambda: N.KANLinear(2, 1, spline_order=3),
    lambda: N.EdgeSpec(B.Poly(), qi_kind="unknown"), lambda: N.InitConfig(scheme="unknown"),
    lambda: N.InitConfig(layout="unknown"), lambda: N.InitConfig(sigma=0),
    lambda: F.ShapeRange(0, 2), lambda: F.ShapeRange(.1, math.pi),
    lambda: F.BoundedShape(.1, F.ShapeRange(.1, 2)), lambda: F.make_qi("unknown", B.MinimalSplineBasis.uniform(4, -1, 1, B.Poly()))])
def test_invalid_public_configuration(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize("family", ["T", "H"])
def test_bounded_shape_frozen_and_trainable(family):
    for trainable in (False, True):
        rng = F.ShapeRange(.2, 2.)
        gen = F.make_reparam(family, 2., .4, rng, trainable=trainable)
        assert gen.is_trainable() == trainable
        assert float(gen.lam().detach()) == pytest.approx(2.)
        assert gen.bounded.edge_proximity() == pytest.approx(1/3)
        with torch.no_grad():
            for theta in (-10., 0., 10.):
                gen.bounded.theta.fill_(theta)
                assert rng.lo < float(gen.bounded()) < rng.hi
        if trainable:
            gen.lam().backward()
            assert gen.bounded.theta.grad > 0


@pytest.mark.parametrize("param", ["coef", "nodal"])
def test_training_manufactured_additive_quadratic(param):
    # Fixed data and initial parameters; solve a representable regression using public training API.
    model = N.KAN([2, 1], N.EdgeSpec(B.Poly(), n=4, param=param))
    model.reset_parameters(torch.Generator().manual_seed(23))
    t = torch.linspace(-1., 1., 13, dtype=DT)
    x = torch.cartesian_prod(t, t)
    target = (.3 + .7*x[:, :1]**2 - .4*x[:, 1:])
    opt = torch.optim.LBFGS(model.parameters(), max_iter=100, tolerance_grad=1e-12,
                            tolerance_change=1e-15, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        loss = (model(x)-target).square().mean()
        loss.backward()
        return loss
    initial = float(closure().detach())
    opt.step(closure)
    probe = torch.tensor([[-.37, .27], [.39, -.53], [.81, .19]], dtype=DT)
    expected = .3 + .7*probe[:, :1]**2 - .4*probe[:, 1:]
    assert initial > 1e-3
    close(model(probe), expected, atol=2e-5, rtol=0)
