"""Public model, factory, initialization and validation contracts."""
import pytest
import torch

from minimal_kan import basis as B, baselines as C, fit as F, nn as N
from minimal_kan.nn.init import project_to_basis, reference_functions

DT = torch.float64


def close(a, b):
    torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("kind", ["fourier", "sine", "chebyshev", "bspline"])
@pytest.mark.parametrize("share", [False, True])
def test_baseline_model_contract(kind, share):
    if kind == "bspline":
        model = C.bspline_kan([2, 3, 1], grid_size=3, order=2, share_basis=share)
    else:
        assert C.equalize_budget(3, kind) == 5
        model = C.structured_kan([2, 3, 1], kind, 5, use_base=True, share_basis=share)
    model.reset_parameters(torch.Generator().manual_seed(24))
    assert model.depth == 2
    assert model.n_spline_coefficients() == 45
    assert model.n_trainable() == 54
    assert model.cfg.family in (kind, "Bspline-k2")
    assert model.cfg.describe()
    assert repr(model)
    t = torch.tensor([-.71, .12, .65], dtype=DT)
    x = t[:, None].expand(-1, 2)
    close(model.layer_edge_functions(0, t).sum(-1), model.layers[0](x))
    close(model(x), model.layers[1](model.layers[0](x)))
    model.reset_clip_stats()
    keys = {"shared"} if share else {"layer0", "layer1"}
    assert model.clip_fractions() == dict.fromkeys(keys, 0.)
    model(torch.tensor([[1.4, 0.]], dtype=DT))
    assert any(v > 0 for v in model.clip_fractions().values())
    model.reset_clip_stats()
    assert model.clip_fractions() == dict.fromkeys(keys, 0.)


def test_per_input_baseline_contraction_and_seed():
    def make():
        return C.basis_kan_layer(2, 3, [C.kan2_chebyshev(4), C.kan2_rbf(5, width=.3)], seed=21)
    state = torch.random.get_rng_state().clone()
    a, b = make(), make()
    assert torch.equal(state, torch.random.get_rng_state())
    close(a.coef, b.coef)
    t = torch.tensor([-.8, -.3, .5], dtype=DT)
    x = torch.stack([t, t.flip(0)], -1)
    for d in (0, 1, 2):
        expected = sum(a.bases[p].eval(x[:, p], d) @ a.coef[:, p].T for p in range(2))
        close(a(x, d), expected)
    close(a.edge_functions(t).sum(-1), a(t[:, None].expand(-1, 2)))
    assert a.n_params() == 30
    close(C.cheb_vec_layer(2, 3, 4).features(x), C.cheb_layer(2, 3, 4).features(x))
    close(C.kan2_cubic_bspline(5)(t.clamp(0, 1)), C.BSplineBasis(5, 3, 0, 1)(t.clamp(0, 1)))
    close(C.kan2_fourier(2)(t), C.FourierBasis(2)(t))


@pytest.mark.parametrize("kind", ["pykan", "efficient"])
@pytest.mark.parametrize("base", [False, True])
def test_optional_external_wrapper_training_contract(kind, base):
    if kind == "pykan":
        pytest.importorskip("kan")
        cls = C.PykanNet
    else:
        pytest.importorskip("efficient_kan")
        cls = C.EffKANNet
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(DT)
        model = cls([2, 3, 1], 4, base=base)
        x = torch.tensor([[-.3, .6], [.5, -.1]], dtype=DT)
        y = model(x)
        assert y.shape == (2, 1) and torch.isfinite(y).all()
        y.square().sum().backward()
        for layer in model.layers:
            weight = layer.scale_base if kind == "pykan" else layer.base_weight
            assert weight.requires_grad == base
            if not base:
                assert torch.count_nonzero(weight) == 0
            spline = layer.coef if kind == "pykan" else layer.spline_weight
            assert spline.grad is not None and torch.isfinite(spline.grad).all()
    finally:
        torch.set_default_dtype(old)


def test_nodal_function_initialization_contract():
    cfg = N.InitConfig(scheme="function", n_fit=101, n_harmonics=2, sigma=.2)
    specs = [N.EdgeSpec(B.Poly(), n=6, param="nodal", qi_kind="interp"),
             N.EdgeSpec(B.LocalTrig(1.3), n=6, param="nodal", qi_kind="theta")]
    layer = N.KANLayer(2, 2, specs, init=cfg, base="silu", base_init="normal")
    layer.reset_parameters(torch.Generator().manual_seed(31))
    assert cfg.describe() == "init=function sigma=0.2 n_harm=2"
    t = torch.linspace(-1., 1., cfg.n_fit, dtype=DT)
    target = reference_functions(t, 2, 2, -1., 1., cfg, 6, torch.Generator().manual_seed(31))
    close(target.std(dim=0), torch.full((2, 2), .2, dtype=DT))
    assert layer.n_trainable() > layer.n_spline_coefficients()
    assert repr(layer)
    for (q, p), (group, row) in layer.edge_slots():
        assert layer.edge_spec(q, p) is specs[p]
        assert layer.edge_basis(q, p) is layer.group_basis(group)
        tau = layer.nodal_points(q, p)
        close(tau, layer.group_tau(group))
        # reference_functions normalizes on the passed points; its unscaled
        # harmonics agree with the initialization at tau up to one scale factor.
        expected = reference_functions(tau, 2, 2, -1., 1., cfg, 6,
                                       torch.Generator().manual_seed(31))[:, q, p]
        actual = layer.nodal_values()[q, p, :tau.numel()]
        close(actual / actual.std(), expected / expected.std())
        close(layer.coef[q, p], layer.lam_matrix(q, p) @ actual)
    with pytest.raises(ValueError, match="outside"):
        layer.derivative(torch.zeros(2, dtype=DT), outside="unknown")


@pytest.mark.parametrize("kind", ["theta", "interp", "nodes", "schoenberg"])
def test_qi_differentiable_matrix_contract(kind):
    gen = B.LocalTrig(1.2, trainable=True)
    basis = B.MinimalSplineBasis.uniform(6, -1, 1, gen)
    qi = F.make_qi(kind, basis)
    actual = qi.differentiable_matrix()
    close(actual, qi.matrix())
    if kind == "schoenberg":
        assert not actual.requires_grad
    else:
        w = torch.sin(torch.arange(actual.numel(), dtype=DT)).reshape_as(actual)
        grad, = torch.autograd.grad((w*actual).sum(), gen.gamma)
        h = 1e-4
        other = [F.make_qi(kind, B.MinimalSplineBasis.uniform(6, -1, 1, B.LocalTrig(1.2+s*h))).matrix()
                 for s in (-1, 1)]
        torch.testing.assert_close(grad, ((other[1]-other[0])*w).sum()/(2*h), atol=2e-7, rtol=1e-5)


def test_projection_protocols_and_refinement_validation():
    t = torch.linspace(-1., 1., 41, dtype=DT)
    basis = C.ChebyshevBasis(2)
    class BasisMethod:
        def basis(self, z):
            return basis(z)
    expected = torch.tensor([[.5, -.3, .7], [-.2, .9, .1]], dtype=DT)
    for protocol in (basis, BasisMethod()):
        actual, residual = project_to_basis(protocol, basis(t) @ expected.T, t)
        close(actual, expected)
        assert residual < 1e-12
    b = B.MinimalSplineBasis.uniform(4, -1, 1, B.Poly())
    with pytest.raises(ValueError, match="columns"):
        F.refine(b, torch.zeros(3, dtype=DT), 8)
    assert F.Reflected(b, -1, 1).n_basis == b.n_basis
    coef, _ = F.fit_edge(b, t, t*t)
    assert F.deriv_error(b, coef, t, 2*t)[0] < 1e-10
    assert N.KANLinear(2, 1, grid_size=4).refine(4) == 0.


@pytest.mark.parametrize("factory,error", [
    (lambda: C.structured_basis("unknown", 4), ValueError),
    (lambda: C.equalize_budget(4, "unknown"), ValueError),
    (lambda: C.structured_kan([2], "sine", 4), ValueError),
    (lambda: C.bspline_kan([2]), ValueError),
    (lambda: C.EdgeKANLayer(2, 1, C.ChebyshevBasis(2), init="unknown"), ValueError),
    (lambda: C.EdgeKANLayer(2, 1, C.ChebyshevBasis(2), base="unknown"), ValueError),
    (lambda: C.EdgeKANLayer(2, 1, C.ChebyshevBasis(2), base_bound="unknown"), ValueError),
    (lambda: C.EdgeKANLayer(2, 1, [C.ChebyshevBasis(2)]), ValueError),
    (lambda: C.EdgeKANLayer(2, 1, [C.ChebyshevBasis(2), C.ChebyshevBasis(3)]), ValueError),
    (lambda: C.SineBasis(3).eval([0.], 1), ValueError),
    (lambda: C.ChebyshevBasis(2).eval([0.], 3), ValueError),
    (lambda: C.BSplineBasis().eval([0.], 1), ValueError),
    (lambda: C.bspline_sparse(torch.zeros(1), 4, 1), ValueError),
    (lambda: N.KANLayer(2, 2, [[N.EdgeSpec(B.Poly())]]), ValueError),
    (lambda: N.KANLayer(1, 1, [[object()]]), TypeError),
    (lambda: N.KANLayer(1, 1, N.EdgeSpec(B.Poly()), base="unknown"), ValueError),
    (lambda: N.KAN([2, 3, 1], [N.EdgeSpec(B.Poly())]), ValueError),
])
def test_invalid_layer_and_factory_options(factory, error):
    with pytest.raises(error):
        factory()


def test_parameterized_custom_base_accepts_float64_input():
    base = torch.nn.Linear(2, 2, dtype=torch.float32)
    layer = N.KANLayer(2, 2, N.EdgeSpec(B.Poly(), n=4), base=base)
    x = torch.tensor([[0.2, 0.5]], dtype=DT, requires_grad=True)
    assert layer.base_fun is base
    assert base.weight.dtype == DT
    y = layer(x)
    spline = torch.stack([sum(layer.edge_function(q, p, x[:, p], include_base=False) for p in range(2))
                          for q in range(2)], dim=-1)
    close(y, spline + base(x) @ layer.w_base.T)
    y.sum().backward()
    assert base.weight.grad is not None
    assert x.grad is not None


def test_unclamped_inplace_base_does_not_mutate_input():
    inplace = N.KANLayer(2, 2, N.EdgeSpec(B.Poly(), n=4), base=torch.nn.SiLU(inplace=True), base_clamp=False)
    ref = N.KANLayer(2, 2, N.EdgeSpec(B.Poly(), n=4), base="silu", base_clamp=False)
    ref.load_state_dict(inplace.state_dict())
    x = torch.tensor([[0.2, 0.5]], dtype=DT, requires_grad=True)
    original = x.detach().clone()
    y = inplace(x)
    expected = ref(x)
    assert torch.equal(x.detach(), original)
    close(y, expected)
    close(torch.autograd.grad(y.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0])
