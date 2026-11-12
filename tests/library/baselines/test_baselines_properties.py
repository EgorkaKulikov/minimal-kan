"""Platform-independent properties of the competing bases and layers (run in CI).

The bit-exact comparison with the former implementations lives in the golden-fixture tests
(``test_bases_parity``, ``test_layers_parity``, ``test_mlp_and_external``); they are marked
``reference_platform`` and run on the platform that produced the fixtures only. These tests check what must
hold on every platform: identities of the bases, shapes, parameter counts, finite gradients and
determinism of the initialisation for one seed in one process.
"""
import pytest
import torch

import minimal_kan.baselines as NB

DT = torch.float64


def _t(n=101, a=-1.0, b=1.0):
    return torch.linspace(a, b, n, dtype=DT)


@pytest.mark.parametrize("G,k", [(5, 3), (4, 2), (7, 1)])
def test_bspline_partition_of_unity_and_nonnegativity(G, k):
    v = NB.BSplineBasis(G, k, -1.0, 1.0)(_t())
    assert v.shape == (101, G + k)
    assert float((v.sum(-1) - 1).abs().max()) < 1e-13
    assert float(v.min()) >= -1e-15


def test_chebyshev_is_cos_k_theta():
    th = torch.linspace(0.05, 3.1, 23, dtype=DT)
    v = NB.ChebyshevBasis(8, -1.0, 1.0)(torch.cos(th))
    assert float((v - torch.cos(torch.arange(9, dtype=DT) * th[:, None])).abs().max()) < 1e-12


def test_fourier_and_rbf_shapes_and_ranges():
    f = NB.FourierBasis(3, -1.0, 1.0)
    vf = f(_t())
    assert vf.shape == (101, f.n_basis) and float(vf.abs().max()) <= 1.0 + 1e-14
    r = NB.GaussianRBFBasis(6, -1.0, 1.0)
    vr = r(_t())
    assert vr.shape == (101, 6) and float(vr.min()) > 0 and float(vr.max()) <= 1.0 + 1e-14


LAYERS = {
    "structured_cheb": lambda: NB.structured_kan([2, 3, 1], "chebyshev", 6, -1.0, 2.0, use_base=True),
    "structured_fourier": lambda: NB.structured_kan([2, 3, 1], "fourier", 6, -1.0, 2.0, use_base=False),
    "bspline_kan": lambda: NB.bspline_kan([2, 3, 1], 5, 3, -1.0, 1.0, use_base=True),
    "rbf": lambda: NB.rbf_layer(2, 4, 6, 0.8, (-2.0, 2.0), True, False),
    "cheb": lambda: NB.cheb_layer(2, 4, 5, 1.5, True, 0.7),
    "fourier": lambda: NB.fourier_layer(2, 4, 4, 1.7, True),
}


def _seeded(make):
    torch.manual_seed(7)
    m = make()
    m.reset_parameters(torch.Generator().manual_seed(7))
    return m


@pytest.mark.parametrize("name", sorted(LAYERS))
def test_layer_shape_grad_and_seed_determinism(name):
    x = torch.rand(9, 2, dtype=DT, generator=torch.Generator().manual_seed(1)) * 2 - 1
    a, b = _seeded(LAYERS[name]), _seeded(LAYERS[name])
    xa = x.clone().requires_grad_(True)
    ya = a(xa)
    assert ya.shape[0] == 9 and torch.isfinite(ya).all()
    ya.pow(2).sum().backward()
    assert torch.isfinite(xa.grad).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in a.parameters())
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters()) > 0
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert torch.equal(a(x), b(x))


def test_mlp_param_count_and_output():
    m = NB.MLP([3, 8, 8, 1], "tanh")
    assert m.n_params() == NB.mlp_param_count(3, 1, 2, 8) == (3 * 8 + 8) + (8 * 8 + 8) + (8 + 1)
    y = m(torch.zeros(5, 3, dtype=DT))
    assert y.shape == (5, 1) and torch.isfinite(y).all()
