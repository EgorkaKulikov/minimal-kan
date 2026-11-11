"""minimal_kan.nn reproduces the former core and kan2 layers/models (same seed -> same output)."""
import pytest
import torch

import minimal_kan.nn as N
import _legacy  # noqa: F401  (sys.path to the frozen former implementations)
from minimal_kan import kan2
from mk_legacy import kan2_layers as K2L
from mk_legacy import kan2_edge_spec as K2E
from minimal_kan.basis import LocalHyp, LocalTrig, Poly
from minimal_kan.core import BasisConfig, MinimalSplineKAN, MinimalSplineKANLayer
from minimal_kan.core.init_schemes import InitConfig as CoreInit

DT = torch.float64
TOL = 1e-12
pytestmark = [pytest.mark.filterwarnings("ignore::RuntimeWarning"),   # inputs partly outside [a, b]
              pytest.mark.filterwarnings("ignore:Converting a tensor with requires_grad")]


def _g(seed):
    return torch.Generator().manual_seed(seed)


def _x(n_in, seed=0):
    return torch.rand(64, n_in, dtype=DT, generator=_g(seed)) * 2.4 - 1.2


CORE_CASES = [("B", {}, Poly), ("T", {"gamma": 2.0}, lambda: LocalTrig(2.0)),
              ("H", {"p": 1.5, "q": 1.5}, lambda: LocalHyp(1.5))]


def _core_variant(**kw):
    init = kw.pop("init")
    return dict(base="silu" if kw.get("use_base") else None, base_clamp=True,
                base_init="xavier", init=N.InitConfig(scheme=init.scheme, sigma=init.sigma))


@pytest.mark.parametrize("family,kw,gen", CORE_CASES)
@pytest.mark.parametrize("use_base", [False, True])
@pytest.mark.parametrize("scheme", ["coef", "function"])
def test_core_layer(family, kw, gen, use_base, scheme):
    init = CoreInit(scheme=scheme, sigma=0.1)
    old = MinimalSplineKANLayer(3, 2, BasisConfig(family, n=7, **kw), use_base=use_base, init=init)
    new = N.KANLayer(3, 2, N.EdgeSpec(gen(), n=7), **_core_variant(use_base=use_base, init=init))
    old.reset_parameters(_g(3))
    new.reset_parameters(_g(3))
    x = _x(3)
    assert float((old(x) - new(x)).abs().max()) <= TOL
    assert old.n_trainable() == new.n_trainable()
    assert float((old.coef - new.coefficients()).abs().max()) <= TOL


def test_core_layer_heterogeneous_edges():
    cfgs = [BasisConfig("B", n=7), BasisConfig("T", n=7, gamma=2.0), BasisConfig("B", n=7)]
    gB, gT = Poly(), LocalTrig(2.0)
    specs = [N.EdgeSpec(gB, n=7), N.EdgeSpec(gT, n=7), N.EdgeSpec(gB, n=7)]
    for scheme in ("coef", "function"):
        init = CoreInit(scheme=scheme, sigma=0.1)
        old = MinimalSplineKANLayer(3, 2, cfgs, init=init)
        new = N.KANLayer(3, 2, specs, init=N.InitConfig(scheme=scheme, sigma=0.1))
        old.reset_parameters(_g(4))
        new.reset_parameters(_g(4))
        x = _x(3, 1)
        assert float((old(x) - new(x)).abs().max()) <= TOL
        assert old.n_trainable() == new.n_trainable()


@pytest.mark.parametrize("use_base", [False, True])
def test_core_model(use_base):
    cfg = BasisConfig("T", n=6, gamma=1.5)
    old = MinimalSplineKAN([2, 3, 1], cfg, use_base=use_base, init=CoreInit("coef", 0.1))
    new = N.KAN([2, 3, 1], N.EdgeSpec(LocalTrig(1.5), n=6), base="silu" if use_base else None,
                init=N.InitConfig("coef", 0.1), share_basis=True)
    old.reset_parameters(_g(7))
    new.reset_parameters(_g(7))
    x = _x(2, 2)
    assert float((old(x) - new(x)).abs().max()) <= TOL
    assert old.n_trainable() == new.n_trainable()
    assert old.n_spline_coefficients() == new.n_spline_coefficients()
    assert set(old.clip_fractions()) == set(new.clip_fractions()) == {"shared"}


def _kan2_variant(residual):
    return dict(base="silu" if residual else None, base_clamp=False, base_init="normal",
                init=N.InitConfig("coef", 0.1, layout="group"))


@pytest.mark.parametrize("gen", [kan2.Poly(), kan2.Trig(2.0), kan2.Hyp(1.0, 2.0)],
                         ids=lambda g: g.family)
@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("param", ["coef", "nodal"])
def test_kan2_layer(gen, residual, param):
    old = K2L.KANLayer2(3, 2, K2E.EdgeSpec(gen, n=7, param=param), residual=residual)
    new = N.KANLayer(3, 2, N.EdgeSpec(gen, n=7, param=param), **_kan2_variant(residual))
    old.reset_parameters(_g(5))
    new.reset_parameters(_g(5))
    x = _x(3, 3)
    for d in (0, 1, 2):
        assert float((old._eval(x, d) - new.derivative(x, d)).abs().max()) <= TOL
    assert old.n_trainable() == new.n_trainable()
    assert float((old.coefficients() - new.coefficients()).abs().max()) <= TOL


def test_kan2_layer_edge_matrix_and_init_from_function():
    gT, gB = kan2.Trig(1.5), kan2.Poly()
    M_old = [[K2E.EdgeSpec(gT, n=6), K2E.EdgeSpec(gB, n=5, param="nodal")],
             [K2E.EdgeSpec(gB, n=5, param="nodal"), K2E.EdgeSpec(gT, n=6)]]
    M_new = [[N.EdgeSpec(gT, n=6), N.EdgeSpec(gB, n=5, param="nodal")],
             [N.EdgeSpec(gB, n=5, param="nodal"), N.EdgeSpec(gT, n=6)]]
    old = K2L.KANLayer2(2, 2, M_old, residual=True)
    new = N.KANLayer(2, 2, M_new, **_kan2_variant(True))
    old.reset_parameters(_g(6))
    new.reset_parameters(_g(6))
    x = _x(2, 4)
    assert float((old(x) - new(x)).abs().max()) <= TOL
    old.init_from_function(torch.sin)
    new.init_from_function(torch.sin)
    assert float((old(x) - new(x)).abs().max()) <= TOL
    t = torch.linspace(-1, 1, 33, dtype=DT)
    assert float((old.edge_function(1, 0, t, 1) - new.edge_function(1, 0, t, 1)).abs().max()) <= TOL


def test_kan2_model():
    gen = kan2.Trig(2.0)
    old = K2L.KAN2([2, 4, 1], K2E.EdgeSpec(gen, n=6), residual=[True, False])
    new = N.KAN([2, 4, 1], N.EdgeSpec(gen, n=6), base=["silu", None], base_clamp=False,
                base_init="normal", init=N.InitConfig("coef", 0.1, layout="group"))
    old.reset_parameters(_g(8))
    new.reset_parameters(_g(8))
    x = _x(2, 5)
    assert float((old(x) - new(x)).abs().max()) <= TOL
    assert old.n_trainable() == new.n_trainable()
