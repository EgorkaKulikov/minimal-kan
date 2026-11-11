"""minimal_kan.nn reproduces the former core and kan2 layers/models (same seed -> same output).

The former side is a golden fixture (tests/library/data/golden/nn.*), produced by the former
core.MinimalSplineKANLayer / MinimalSplineKAN and kan2 KANLayer2 / KAN2 with exactly these inputs and seeds.
"""
import pytest
import torch

import minimal_kan.nn as N
from minimal_kan.basis import Hyp, LocalHyp, LocalTrig, Poly, Trig
from mk_golden import load

DT = torch.float64
TOL = 1e-12
A, V = load("nn")
pytestmark = [pytest.mark.filterwarnings("ignore::RuntimeWarning"),   # inputs partly outside [a, b]
              pytest.mark.filterwarnings("ignore:Converting a tensor with requires_grad")]


def _g(seed):
    return torch.Generator().manual_seed(seed)


def _x(n_in, seed=0):
    return torch.rand(64, n_in, dtype=DT, generator=_g(seed)) * 2.4 - 1.2


def _close(new, key):
    assert float((A[key] - new.detach()).abs().max()) <= TOL, key


CORE_CASES = [("B", Poly), ("T", lambda: LocalTrig(2.0)), ("H", lambda: LocalHyp(1.5))]


def _core_variant(use_base, scheme):
    return dict(base="silu" if use_base else None, base_clamp=True, base_init="xavier",
                init=N.InitConfig(scheme=scheme, sigma=0.1))


@pytest.mark.parametrize("family,gen", CORE_CASES)
@pytest.mark.parametrize("use_base", [False, True])
@pytest.mark.parametrize("scheme", ["coef", "function"])
def test_core_layer(family, gen, use_base, scheme):
    new = N.KANLayer(3, 2, N.EdgeSpec(gen(), n=7), **_core_variant(use_base, scheme))
    new.reset_parameters(_g(3))
    k = f"core_layer/{family}/{use_base}/{scheme}"
    _close(new(_x(3)), k + "/out")
    assert new.n_trainable() == V[k + "/n_trainable"]
    _close(new.coefficients(), k + "/coef")


def test_core_layer_heterogeneous_edges():
    gB, gT = Poly(), LocalTrig(2.0)
    specs = [N.EdgeSpec(gB, n=7), N.EdgeSpec(gT, n=7), N.EdgeSpec(gB, n=7)]
    for scheme in ("coef", "function"):
        new = N.KANLayer(3, 2, specs, init=N.InitConfig(scheme=scheme, sigma=0.1))
        new.reset_parameters(_g(4))
        _close(new(_x(3, 1)), f"core_hetero/{scheme}/out")
        assert new.n_trainable() == V[f"core_hetero/{scheme}/n_trainable"]


@pytest.mark.parametrize("use_base", [False, True])
def test_core_model(use_base):
    new = N.KAN([2, 3, 1], N.EdgeSpec(LocalTrig(1.5), n=6), base="silu" if use_base else None,
                init=N.InitConfig("coef", 0.1), share_basis=True)
    new.reset_parameters(_g(7))
    k = f"core_model/{use_base}"
    _close(new(_x(2, 2)), k + "/out")
    assert new.n_trainable() == V[k + "/n_trainable"]
    assert new.n_spline_coefficients() == V[k + "/n_spline_coefficients"]
    assert sorted(new.clip_fractions()) == V[k + "/clip_keys"] == ["shared"]


def _kan2_variant(residual):
    return dict(base="silu" if residual else None, base_clamp=False, base_init="normal",
                init=N.InitConfig("coef", 0.1, layout="group"))


KAN2_GENS = {"Poly": Poly(), "Trig": Trig(2.0), "Hyp": Hyp(1.0, 2.0)}


@pytest.mark.parametrize("gname", list(KAN2_GENS))
@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("param", ["coef", "nodal"])
def test_kan2_layer(gname, residual, param):
    new = N.KANLayer(3, 2, N.EdgeSpec(KAN2_GENS[gname], n=7, param=param), **_kan2_variant(residual))
    new.reset_parameters(_g(5))
    x = _x(3, 3)
    k = f"kan2_layer/{gname}/{residual}/{param}"
    for d in (0, 1, 2):
        _close(new.derivative(x, d), f"{k}/eval{d}")
    assert new.n_trainable() == V[k + "/n_trainable"]
    _close(new.coefficients(), k + "/coefficients")


def test_kan2_layer_edge_matrix_and_init_from_function():
    gT, gB = Trig(1.5), Poly()
    M_new = [[N.EdgeSpec(gT, n=6), N.EdgeSpec(gB, n=5, param="nodal")],
             [N.EdgeSpec(gB, n=5, param="nodal"), N.EdgeSpec(gT, n=6)]]
    new = N.KANLayer(2, 2, M_new, **_kan2_variant(True))
    new.reset_parameters(_g(6))
    x = _x(2, 4)
    _close(new(x), "kan2_matrix/out")
    new.init_from_function(torch.sin)
    _close(new(x), "kan2_matrix/out_after_init")
    t = torch.linspace(-1, 1, 33, dtype=DT)
    _close(new.edge_function(1, 0, t, 1), "kan2_matrix/edge_1_0_d1")


def test_kan2_model():
    new = N.KAN([2, 4, 1], N.EdgeSpec(Trig(2.0), n=6), base=["silu", None], base_clamp=False,
                base_init="normal", init=N.InitConfig("coef", 0.1, layout="group"))
    new.reset_parameters(_g(8))
    _close(new(_x(2, 5)), "kan2_model/out")
    assert new.n_trainable() == V["kan2_model/n_trainable"]
