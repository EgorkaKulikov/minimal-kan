"""kan2.competitors / kan2.competitor_nets (now wrappers over minimal_kan.baselines) reproduce
the frozen former code bitwise or to <=1e-12."""
import pytest
import torch

import _legacy  # noqa: F401  (sys.path to the frozen former implementations)
from minimal_kan.kan2 import competitor_nets as KN
from minimal_kan.kan2 import competitors as K
from mk_legacy import kan2_competitor_nets as OLD_KN
from mk_legacy import kan2_competitors as OLD_K

DT = torch.float64


def _t(lo, hi, n=101):
    return torch.linspace(lo - 0.3, hi + 0.3, n, dtype=DT)


@pytest.mark.parametrize("make", [
    lambda M: M.CubicBSplineBasis(7, 0.0, 1.0), lambda M: M.ChebyshevBasis(6, -0.5, 2.0),
    lambda M: M.FourierBasis(3, 0.0, 3.0), lambda M: M.GaussianRBFBasis(6, -1.0, 2.0),
    lambda M: M.GaussianRBFBasis(6, -1.0, 2.0, 0.4)], ids=["cb3", "cheb", "fourier", "rbf", "rbfw"])
@pytest.mark.parametrize("d", [0, 1, 2])
def test_bases(make, d):
    old, new = make(OLD_K), make(K)
    t = _t(old.a, old.b)
    assert new.n_basis == old.n_basis
    ref = old.eval(t, d)
    assert torch.allclose(new.eval(t, d), ref, rtol=0, atol=1e-12 * max(1.0, float(ref.abs().max())))
    assert torch.allclose(new(t), old(t), rtol=0, atol=1e-12 * max(1.0, float(old(t).abs().max())))


def test_cubic_keeps_n_and_h():
    b = K.CubicBSplineBasis(9, 0.0, 2.0)
    assert b.n == 9 and abs(b.h - 2.0 / 9) < 1e-15


@pytest.mark.parametrize("per_input", [False, True])
def test_basis_kan_layer(per_input):
    if per_input:
        bo = [OLD_K.ChebyshevBasis(4, -1.0, 1.0), OLD_K.ChebyshevBasis(4, 0.0, 2.0)]
        bn = [K.ChebyshevBasis(4, -1.0, 1.0), K.ChebyshevBasis(4, 0.0, 2.0)]
    else:
        bo, bn = OLD_K.FourierBasis(2, -1.0, 1.0), K.FourierBasis(2, -1.0, 1.0)
    old = OLD_KN.BasisKANLayer(2, 3, bo, init_scale=0.2, seed=4)
    new = KN.BasisKANLayer(2, 3, bn, init_scale=0.2, seed=4)
    for p in range(2):
        assert torch.equal(old.coeffs[p], new.coeffs[p])
    x = torch.rand(20, 2, dtype=DT) * 1.8 - 0.4
    for d in (0, 1):
        assert torch.allclose(old(x, d), new(x, d), rtol=0, atol=1e-12)
    assert old.n_params() == new.n_params()


def test_mlp_and_budget():
    torch.manual_seed(0)
    old = OLD_KN.MLP([2, 7, 7, 1])
    torch.manual_seed(0)
    new = KN.MLP([2, 7, 7, 1])
    x = torch.rand(9, 2, dtype=DT)
    assert torch.equal(old(x), new(x))
    assert old.n_params() == new.n_params()
    for budget in (10, 100, 777):
        assert KN.mlp_width_for_budget(2, 1, 2, budget) == OLD_KN.mlp_width_for_budget(2, 1, 2, budget)
