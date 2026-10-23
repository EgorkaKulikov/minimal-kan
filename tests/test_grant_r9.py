"""Tests of protocol T-ML-12 r9: lattice check of targets (B1) and equivalence of the mode-L bases
with the forward of the libraries / of the mode-A layers (m6)."""
import numpy as np
import pytest
import torch

from minimal_kan.bench.grant_bench import edges12 as E
from minimal_kan.bench.grant_bench import lattice12 as L
from minimal_kan.bench.grant_bench import targets12 as T

torch.set_default_dtype(torch.float64)


def test_r9_targets_off_lattice():
    rows = T.check_lattice()
    assert len(rows) == len(T.r9_names())
    assert all(d >= L.MIN_REL_DIST for _, d, _, _ in rows)


def test_r9_class_sizes():
    assert len(T.r9_names("mixed")) == 12
    assert len(T.r9_names("harmonic")) == 3 and len(T.r9_names("exponential")) == 3
    assert len(T.r9_names("polynomial")) == 3 and len(T.r9_names("additive")) == 3


def test_r9_targets_normalised():
    for n in T.r9_names():
        t = T.get(n)
        X = np.random.default_rng(0).uniform(-1, 1, (4000, t.dim))
        assert np.max(np.abs(t(X))) <= 1.0 + 1e-6  # sup taken on a 40001-point grid


def test_lattice_detects_on_lattice_target():
    with pytest.raises(ValueError):
        L.first_passing([(10.0,)], lambda v: [("harm", v[0])])


def _span_residual(F: np.ndarray, G: np.ndarray) -> float:
    """max relative residual of the columns of G projected on span(F)."""
    c, *_ = np.linalg.lstsq(F, G, rcond=None)
    return float(np.max(np.abs(F @ c - G)) / max(1.0, np.max(np.abs(G))))


@pytest.mark.parametrize("G", [3, 7, 12])
def test_bspl3_equals_efficient_kan(G):
    """Mode-L cubic B-spline columns = efficient-kan KANLinear.b_splines, column by column."""
    from efficient_kan import KANLinear
    lay = KANLinear(1, 1, grid_size=G, spline_order=3, grid_range=[-1, 1])
    t = np.linspace(-1, 1 - 1e-12, 777)
    lib = lay.b_splines(torch.as_tensor(t)[:, None])[:, 0, :].detach().numpy()
    own = E.features(E.spec("bspl", G + 3, k=3), t)
    assert np.max(np.abs(lib - own)) < 1e-12


@pytest.mark.parametrize("num", [4, 9])
def test_bspl3_equals_pykan(num):
    """Mode-L cubic B-spline columns span the pykan KANLayer spline columns (same knots)."""
    from kan.spline import B_batch, extend_grid
    grid = torch.linspace(-1, 1, num + 1)[None, :]
    grid = extend_grid(grid, k_extend=3)
    t = np.linspace(-1, 1 - 1e-12, 555)
    lib = B_batch(torch.as_tensor(t)[:, None], grid, k=3)[:, 0, :].detach().numpy()
    own = E.features(E.spec("bspl", num + 3, k=3), t)
    assert np.max(np.abs(lib - own)) < 1e-12


@pytest.mark.parametrize("deg", [4, 11])
def test_cheb_equals_mode_a_layer(deg):
    from minimal_kan.bench.grant_bench.edges_own import ChebLayer
    lay = ChebLayer(1, 1, deg, a=1.0, use_tanh=False)
    t = np.linspace(-1, 1, 401)
    lib = lay.feats(torch.as_tensor(t)[:, None])[:, 0, :].detach().numpy()
    own = E.features(E.spec("cheb", deg + 1), t)
    assert np.max(np.abs(lib - own)) < 1e-12


@pytest.mark.parametrize("J,w0", [(3, 1.0), (8, 2.5)])
def test_fourier_span_equals_mode_a_layer(J, w0):
    """Mode-L Fourier columns (with constant) span the Fourier-KAN layer columns (+ bias) to 1e-12.

    Mode L uses cos/sin(j w0 (t + 1)); mode A cos/sin(j w0 t): the same span (phase shift)."""
    from minimal_kan.bench.grant_bench.edges_own import FourierLayer
    lay = FourierLayer(1, 1, J, w0=w0)
    t = np.linspace(-1, 1, 501)
    lib = lay.feats(torch.as_tensor(t)[:, None])[:, 0, :].detach().numpy()
    lib = np.hstack([np.ones((t.size, 1)), lib])
    own = E.features(E.spec("fourier", 2 * J + 1, period=2 * np.pi / w0), t)
    assert _span_residual(own, lib) < 1e-12 and _span_residual(lib, own) < 1e-12


@pytest.mark.parametrize("m,wr", [(6, 1.0), (10, 0.5)])
def test_rbf_equals_mode_a_layer(m, wr):
    from minimal_kan.bench.grant_bench.edges_own import RBFLayer
    lay = RBFLayer(1, 1, m, width_ratio=wr, centers=(-1.0, 1.0), base=False)
    t = np.linspace(-1, 1, 401)
    lib = lay.feats(torch.as_tensor(t)[:, None])[:, 0, :].detach().numpy()
    own = E.features(E.spec("rbf", m, width_ratio=wr), t)
    assert np.max(np.abs(lib - own)) < 1e-12
