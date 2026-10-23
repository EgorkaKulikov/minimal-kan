"""Tests of the T-ML-12 infrastructure: edges12, targets12, additive12, sweep12."""
import numpy as np
import pytest

from minimal_kan.bench.grant_bench import additive12 as A
from minimal_kan.bench.grant_bench import edges12 as E
from minimal_kan.bench.grant_bench import sweep12 as S
from minimal_kan.bench.grant_bench import targets12 as T

MS_CASES = [
    ({"family": "B"}, lambda x: 0.3 + x - 0.7 * x**2),
    ({"family": "T", "gamma": 3.0}, lambda x: 0.3 + np.sin(3 * x) - 0.7 * np.cos(3 * x)),
    ({"family": "H", "p": 1.5}, lambda x: 0.3 + np.sinh(1.5 * x) - 0.7 * np.cosh(1.5 * x)),
    ({"family": "EP", "l1": -2.0, "l2": 1.0}, lambda x: 0.3 + np.exp(-2 * x) - 0.7 * np.exp(x)),
    ({"family": "ET", "mu": 0.5, "gamma": 2.5},
     lambda x: 0.3 + np.exp(-0.5 * x) * np.cos(2.5 * x) - 0.7 * np.exp(-0.5 * x) * np.sin(2.5 * x)),
]


@pytest.mark.parametrize("shape,f", MS_CASES)
def test_ms_reproduces_generating_space(shape, f):
    """An element of V_phi is reproduced by LSQ in the minimal-spline edge to ~1e-14."""
    s = E.spec("ms", 12, **shape)
    t = np.linspace(-1, 1, 801)
    F = E.features(s, t)
    c, *_ = np.linalg.lstsq(F, f(t), rcond=None)
    tt = np.linspace(-1, 1, 1999)
    assert np.max(np.abs(E.features(s, tt) @ c - f(tt))) < 1e-12


@pytest.mark.parametrize("shape,f", MS_CASES)
def test_additive_model_reproduces_sum(shape, f):
    """1-D additive model (intercept + centred edge) reproduces an element of V_phi."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (600, 1))
    fit = A.fit([E.spec("ms", 10, **shape)], X, f(X[:, 0]))
    Xt = rng.uniform(-1, 1, (500, 1))
    assert A.errors(fit, Xt, f(Xt[:, 0]))["max"] < 1e-12


@pytest.mark.parametrize("kind,K", [("bspl", 9), ("fourier", 9), ("cheb", 9), ("rbf", 9),
                                    ("ms", 9)])
def test_shapes_and_partition(kind, K):
    sh = {"family": "B"} if kind == "ms" else {}
    s = E.spec(kind, K, **sh)
    t = np.linspace(-1, 1, 101)
    F = E.features(s, t)
    assert F.shape == (101, K) and np.all(np.isfinite(F))
    if kind in ("bspl", "ms"):
        assert np.max(np.abs(F.sum(axis=1) - 1)) < 1e-12


def test_targets_normalised():
    for n in T.names():
        t = T.get(n)
        g = np.linspace(-1, 1, 401)
        X = g[:, None] if t.dim == 1 else np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
        m = np.max(np.abs(t(X)))
        assert 0.99 < m <= 1.0 + 1e-12, n


def test_oracle_space_reproduces_additive_target():
    """add2d_harm_exp: oracle spaces per coordinate give rounding-level error."""
    t = T.get("add2d_harm_exp")
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (3000, 2))
    specs = [E.spec("ms", 10, family="T", gamma=6.0), E.spec("ms", 10, family="EP", l1=-1.0, l2=1.5)]
    fit = A.fit(specs, X, t(X))
    Xt = rng.uniform(-1, 1, (2000, 2))
    assert A.errors(fit, Xt, t(Xt))["max"] < 1e-11


def test_p_eps_monotone_and_deterministic():
    m = {"ms_B": S.default_methods()["ms_B"], "cheb": S.default_methods()["cheb"]}
    Ps = [8, 12, 20, 30]
    r1 = S.p_sweep("harm_w6", Ps, m, seed=3, n_train=600, n_val=300, n_test=800)
    r2 = S.p_sweep("harm_w6", Ps, m, seed=3, n_train=600, n_val=300, n_test=800)
    for a, b in zip(r1, r2):
        assert a.get("test_rmse") == b.get("test_rmse") and a.get("specs") == b.get("specs")
    for meth in m:
        seq = [S.p_eps(r1, meth, eps) for eps in (1e-1, 1e-2, 1e-3, 1e-4)]
        reached = [p for p in seq if p is not None]
        assert reached == sorted(reached), (meth, seq)
        # once a tolerance is not reached, no smaller tolerance is reached either
        if None in seq:
            assert all(p is None for p in seq[seq.index(None):]), (meth, seq)


def test_selection_finds_matching_space():
    """For harm_w6, two-stage selection among T-gammas picks gamma = 6 and reaches rounding."""
    m = {"ms": {"kind": "ms", "cands": [{"family": "T", "gamma": float(g)} for g in (4, 5, 6, 7)]
                + [{"family": "B"}]}}
    rows = S.p_sweep("harm_w6", [12], m, seed=0, n_train=500, n_val=300, n_test=500)
    r = rows[0]
    assert "gamma=6" in r["specs"][0] and r["test_max"] < 1e-11 and r["n_solves"] == 5
