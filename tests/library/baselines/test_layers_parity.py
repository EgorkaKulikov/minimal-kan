"""New layers reproduce the former layer copies: same parameters (count and values on a fixed
seed), same outputs (<=1e-12), same gradients.

The former side is a golden fixture (tests/library/data/golden/baselines_layers.*): parameters, output,
input gradient and parameter gradients of the loss sum(y^2), produced by the former core.competing_bases,
bench.baseline_kan, grant_bench edges_own / sparse_bspline, kan2 competitor nets and
paper-ml/T-ML-12c/compute12c with exactly these inputs and seeds.
"""
import pytest
import torch

import minimal_kan.baselines as NB
from mk_golden import load

DT = torch.float64
TOL = 1e-12
A, V = load("baselines_layers")


def _x(n_in, lo=-1.5, hi=1.5, n=41, seed=1):
    g = torch.Generator().manual_seed(seed)
    return lo + (hi - lo) * torch.rand(n, n_in, generator=g, dtype=DT)


def _same_params(new, k, rename=None, tol=0.0):
    """Parameters of ``new`` equal the stored former parameters (names mapped by ``rename``)."""
    pn = {n: p.detach() for n, p in new.named_parameters()}
    rename = rename or {}
    names = V[k + "/param_names"]
    assert sum(v.numel() for v in pn.values()) == sum(A[f"{k}/param/{n}"].numel() for n in names)
    for n in names:
        v = A[f"{k}/param/{n}"]
        kn = rename.get(n, n)
        assert kn in pn, (n, sorted(pn))
        assert pn[kn].shape == v.shape
        assert torch.allclose(pn[kn], v, rtol=0.0, atol=tol), n


def _same_out_and_grad(new, k, x, tol=TOL):
    xn = x.clone().requires_grad_(True)
    yn = new(xn)
    yo = A[k + "/out"]
    assert torch.allclose(yn, yo, rtol=0.0, atol=tol * max(1.0, float(yo.abs().max())))
    yn.pow(2).sum().backward()
    xg = A[k + "/xgrad"]
    assert torch.allclose(xn.grad, xg, rtol=0.0, atol=1e-10 * max(1.0, float(xg.abs().max())))
    gn = {n: p.grad for n, p in new.named_parameters()}
    go = {n: A[f"{k}/grad/{n}"] for n in V[k + "/param_names"]}
    assert len(gn) == len(go)
    for (ko, g), (kn, h) in zip(sorted(go.items()), sorted(gn.items())):
        assert torch.allclose(h, g, rtol=0.0, atol=1e-10 * max(1.0, float(g.abs().max()))), (ko, kn)


@pytest.mark.parametrize("kind", ["fourier", "sine", "chebyshev"])
@pytest.mark.parametrize("use_base", [False, True])
def test_structured_kan(kind, use_base):
    new = NB.structured_kan([2, 3, 1], kind, 6, -1.0, 2.0, use_base=use_base)
    new.reset_parameters(torch.Generator().manual_seed(7))
    k = f"structured_kan/{kind}/{use_base}"
    _same_params(new, k)
    _same_out_and_grad(new, k, _x(2, -1.3, 2.3))
    assert new.n_trainable() == V[k + "/n_trainable"]
    assert new.n_spline_coefficients() == V[k + "/n_spline_coefficients"]
    assert sorted(new.clip_fractions()) == V[k + "/clip_keys"]
    t = torch.linspace(-1.0, 2.0, 9, dtype=DT)
    assert torch.allclose(new.layer_edge_functions(0, t), A[k + "/edge0"], rtol=0.0, atol=1e-12)


def test_structured_kan_unshared():
    new = NB.structured_kan([2, 2, 1], "chebyshev", 5, share_basis=False)
    new.reset_parameters(torch.Generator().manual_seed(3))
    _same_out_and_grad(new, "structured_unshared", _x(2))
    assert sorted(new.clip_fractions()) == V["structured_unshared/clip_keys"]


@pytest.mark.parametrize("use_base", [True, False])
@pytest.mark.parametrize("G,k", [(5, 3), (4, 2)])
def test_bspline_kan(use_base, G, k):
    new = NB.bspline_kan([2, 3, 1], G, k, -1.0, 1.0, use_base=use_base)
    new.reset_parameters(torch.Generator().manual_seed(11))
    key = f"bspline_kan/{use_base}/{G}/{k}"
    _same_params(new, key)
    _same_out_and_grad(new, key, _x(2))
    assert new.n_trainable() == V[key + "/n_trainable"]
    assert {str(a): b for a, b in new.clip_fractions().items()} == pytest.approx(V[key + "/clip_fractions"],
                                                                                abs=1e-15)
    assert new.cfg.describe() == V[key + "/describe"]


@pytest.mark.parametrize("n_in,layernorm", [(2, None), (3, None), (3, False)])
@pytest.mark.parametrize("base", [True, False])
def test_rbf_layer(n_in, layernorm, base):
    torch.manual_seed(5)
    new = NB.rbf_layer(n_in, 4, 6, 0.8, (-2.0, 2.0), base, layernorm)
    k = f"rbf/{n_in}/{layernorm}/{base}"
    _same_params(new, k, rename={"layernorm.weight": "input_norm.weight", "layernorm.bias": "input_norm.bias"})
    _same_out_and_grad(new, k, _x(n_in, -2.5, 2.5))
    with pytest.raises(ValueError):
        NB.rbf_layer(2, 1, 4, layernorm=True)


@pytest.mark.parametrize("use_tanh", [True, False])
@pytest.mark.parametrize("deg", [1, 5])
def test_cheb_layer(use_tanh, deg):
    torch.manual_seed(9)
    new = NB.cheb_layer(3, 2, deg, 1.5, use_tanh, 0.7)
    _same_params(new, f"cheb/{use_tanh}/{deg}")
    _same_out_and_grad(new, f"cheb/{use_tanh}/{deg}", _x(3, -1.2, 1.2))


@pytest.mark.parametrize("smooth", [True, False])
def test_fourier_layer(smooth):
    torch.manual_seed(13)
    new = NB.fourier_layer(3, 2, 4, 1.7, smooth)
    _same_params(new, f"fourier/{smooth}")
    _same_out_and_grad(new, f"fourier/{smooth}", _x(3))


def test_cheb_vec_layer():
    torch.manual_seed(17)
    new = NB.cheb_vec_layer(3, 1, 6)
    _same_params(new, "cheb_vec", tol=1e-15)       # former init divided, new multiplies by the reciprocal
    _same_out_and_grad(new, "cheb_vec", _x(3, -0.9, 0.9))


@pytest.mark.parametrize("k", [2, 3])
def test_sparse_bspline_layer(k):
    torch.manual_seed(19)
    new = NB.SparseBSplineLayer(3, 2, 6, k)
    _same_params(new, f"sparse_bspline/{k}")
    _same_out_and_grad(new, f"sparse_bspline/{k}", _x(3, -1.2, 1.2))
    with torch.no_grad():
        assert torch.allclose(new(_x(3)), A[f"sparse_bspline/{k}/out_nograd"], rtol=0.0, atol=1e-12)


def test_basis_kan_layer_shared_and_per_input():
    for name, basis_new in [("cheb", NB.kan2_chebyshev(4)),
                            ("fourier2", [NB.kan2_fourier(2, -1.0, 1.0), NB.kan2_fourier(2, 0.0, 2.0)])]:
        n_in = 2
        new = NB.basis_kan_layer(n_in, 3, basis_new, init_scale=0.2, seed=4)
        for p in range(n_in):
            assert torch.equal(new.coef[:, p, :].detach(), A[f"basis_kan/{name}/coeffs{p}"])
        assert new.n_params() == V[f"basis_kan/{name}/n_params"]
        x = _x(n_in, -1.0, 1.0)
        for d in (0, 1, 2):
            assert torch.allclose(new(x, d), A[f"basis_kan/{name}/out{d}"], rtol=0.0, atol=1e-12)


def test_deriv_rejected_with_base_or_bias():
    lay = NB.fourier_layer(2, 1, 3)
    with pytest.raises(ValueError):
        lay(_x(2), 1)
