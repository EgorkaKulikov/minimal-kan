"""New layers reproduce the former layer copies: same parameters (count and values on a fixed
seed), same outputs (≤1e-12), same gradients."""
import sys
from pathlib import Path

import pytest
import torch

import minimal_kan.baselines as NB
import _legacy  # noqa: F401  (sys.path to the frozen former implementations)
from mk_legacy import bench_baseline_kan as OLD_BK
from mk_legacy import gb_edges_own as OLD_EO
from mk_legacy import gb_sparse_bspline as OLD_SB
from mk_legacy import core_competing_bases as OLD_CB
from mk_legacy import kan2_competitor_nets as OLD_KN
from mk_legacy import kan2_competitors as OLD_K2

sys.path.insert(0, str(Path(__file__).parent))
from _old import compute12c

DT = torch.float64
TOL = 1e-12


def _x(n_in, lo=-1.5, hi=1.5, n=41, seed=1):
    g = torch.Generator().manual_seed(seed)
    return lo + (hi - lo) * torch.rand(n, n_in, generator=g, dtype=DT)


def _params(m):
    return {k: v.detach().clone() for k, v in m.named_parameters()}


def _same_params(new, old, rename=None, tol=0.0):
    pn, po = _params(new), _params(old)
    rename = rename or {}
    assert sum(v.numel() for v in pn.values()) == sum(v.numel() for v in po.values())
    for k, v in po.items():
        kn = rename.get(k, k)
        assert kn in pn, (k, sorted(pn))
        assert pn[kn].shape == v.shape
        assert torch.allclose(pn[kn], v, rtol=0.0, atol=tol), k


def _same_out_and_grad(new, old, x, tol=TOL):
    xn, xo = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    yn, yo = new(xn), old(xo)
    assert torch.allclose(yn, yo, rtol=0.0, atol=tol * max(1.0, float(yo.detach().abs().max())))
    yn.pow(2).sum().backward()
    yo.pow(2).sum().backward()
    assert torch.allclose(xn.grad, xo.grad, rtol=0.0, atol=1e-10 * max(1.0, float(xo.grad.abs().max())))
    gn = {k: p.grad for k, p in new.named_parameters()}
    go = {k: p.grad for k, p in old.named_parameters()}
    for (ko, g), (kn, h) in zip(sorted(go.items()), sorted(gn.items())):
        assert torch.allclose(h, g, rtol=0.0, atol=1e-10 * max(1.0, float(g.abs().max()))), (ko, kn)


@pytest.mark.parametrize("kind", ["fourier", "sine", "chebyshev"])
@pytest.mark.parametrize("use_base", [False, True])
def test_structured_kan(kind, use_base):
    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    old = OLD_CB.StructuredKAN([2, 3, 1], kind, 6, -1.0, 2.0, use_base=use_base)
    new = NB.structured_kan([2, 3, 1], kind, 6, -1.0, 2.0, use_base=use_base)
    old.reset_parameters(g1)
    new.reset_parameters(g2)
    _same_params(new, old)
    _same_out_and_grad(new, old, _x(2, -1.3, 2.3))
    assert new.n_trainable() == old.n_trainable()
    assert new.n_spline_coefficients() == old.n_spline_coefficients()
    assert new.clip_fractions().keys() == old.clip_fractions().keys()
    t = torch.linspace(-1.0, 2.0, 9, dtype=DT)
    assert torch.allclose(new.layer_edge_functions(0, t), old.layer_edge_functions(0, t),
                          rtol=0.0, atol=1e-12)


def test_structured_kan_unshared():
    old = OLD_CB.StructuredKAN([2, 2, 1], "chebyshev", 5, share_basis=False)
    new = NB.structured_kan([2, 2, 1], "chebyshev", 5, share_basis=False)
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    old.reset_parameters(g1)
    new.reset_parameters(g2)
    _same_out_and_grad(new, old, _x(2))
    assert new.clip_fractions().keys() == old.clip_fractions().keys()


@pytest.mark.parametrize("use_base", [True, False])
@pytest.mark.parametrize("G,k", [(5, 3), (4, 2)])
def test_bspline_kan(use_base, G, k):
    old = OLD_BK.BSplineKAN([2, 3, 1], G, k, -1.0, 1.0, use_base=use_base)
    new = NB.bspline_kan([2, 3, 1], G, k, -1.0, 1.0, use_base=use_base)
    g1, g2 = torch.Generator().manual_seed(11), torch.Generator().manual_seed(11)
    old.reset_parameters(g1)
    new.reset_parameters(g2)
    _same_params(new, old)
    _same_out_and_grad(new, old, _x(2))
    assert new.n_trainable() == old.n_trainable()
    assert new.clip_fractions() == pytest.approx(old.clip_fractions(), abs=1e-15)
    assert new.cfg.describe() == old.cfg.describe()


@pytest.mark.parametrize("n_in,layernorm", [(2, None), (3, None), (3, False)])
@pytest.mark.parametrize("base", [True, False])
def test_rbf_layer(n_in, layernorm, base):
    torch.manual_seed(5)
    old = OLD_EO.RBFLayer(n_in, 4, 6, 0.8, (-2.0, 2.0), base, layernorm)
    torch.manual_seed(5)
    new = NB.rbf_layer(n_in, 4, 6, 0.8, (-2.0, 2.0), base, layernorm)
    _same_params(new, old, rename={"layernorm.weight": "input_norm.weight",
                                   "layernorm.bias": "input_norm.bias"})
    _same_out_and_grad(new, old, _x(n_in, -2.5, 2.5))
    with pytest.raises(ValueError):
        NB.rbf_layer(2, 1, 4, layernorm=True)


@pytest.mark.parametrize("use_tanh", [True, False])
@pytest.mark.parametrize("deg", [1, 5])
def test_cheb_layer(use_tanh, deg):
    torch.manual_seed(9)
    old = OLD_EO.ChebLayer(3, 2, deg, 1.5, use_tanh, 0.7)
    torch.manual_seed(9)
    new = NB.cheb_layer(3, 2, deg, 1.5, use_tanh, 0.7)
    _same_params(new, old)
    _same_out_and_grad(new, old, _x(3, -1.2, 1.2))


@pytest.mark.parametrize("smooth", [True, False])
def test_fourier_layer(smooth):
    torch.manual_seed(13)
    old = OLD_EO.FourierLayer(3, 2, 4, 1.7, smooth)
    torch.manual_seed(13)
    new = NB.fourier_layer(3, 2, 4, 1.7, smooth)
    _same_params(new, old)
    _same_out_and_grad(new, old, _x(3))


def test_cheb_vec_layer():
    C = compute12c()
    torch.manual_seed(17)
    old = C.ChebVecLayer(3, 1, 6)
    torch.manual_seed(17)
    new = NB.cheb_vec_layer(3, 1, 6)
    _same_params(new, old, tol=1e-15)       # former init divided, new multiplies by the reciprocal
    _same_out_and_grad(new, old, _x(3, -0.9, 0.9))


@pytest.mark.parametrize("k", [2, 3])
def test_sparse_bspline_layer(k):
    torch.manual_seed(19)
    old = OLD_SB.SparseBSplineLayer(3, 2, 6, k)
    torch.manual_seed(19)
    new = NB.SparseBSplineLayer(3, 2, 6, k)
    _same_params(new, old)
    _same_out_and_grad(new, old, _x(3, -1.2, 1.2))
    with torch.no_grad():
        assert torch.allclose(new(_x(3)), old(_x(3)), rtol=0.0, atol=1e-12)


def test_basis_kan_layer_shared_and_per_input():
    for basis_old, basis_new in [
        (OLD_K2.ChebyshevBasis(4), NB.kan2_chebyshev(4)),
        ([OLD_K2.FourierBasis(2, -1.0, 1.0), OLD_K2.FourierBasis(2, 0.0, 2.0)],
         [NB.kan2_fourier(2, -1.0, 1.0), NB.kan2_fourier(2, 0.0, 2.0)]),
    ]:
        n_in = 2
        old = OLD_KN.BasisKANLayer(n_in, 3, basis_old, init_scale=0.2, seed=4)
        new = NB.basis_kan_layer(n_in, 3, basis_new, init_scale=0.2, seed=4)
        for p in range(n_in):
            assert torch.equal(new.coef[:, p, :], old.coeffs[p])
        assert new.n_params() == old.n_params()
        x = _x(n_in, -1.0, 1.0)
        for d in (0, 1, 2):
            assert torch.allclose(new(x, d), old(x, d), rtol=0.0, atol=1e-12)


def test_deriv_rejected_with_base_or_bias():
    lay = NB.fourier_layer(2, 1, 3)
    with pytest.raises(ValueError):
        lay(_x(2), 1)
