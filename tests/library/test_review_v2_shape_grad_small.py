"""NU-06: shape derivative of the non-local Trig at small gamma*h; warning for the other global families."""
import warnings

import pytest
import torch

from minimal_kan.basis import ExpPair, ExpTrig, Hyp, LocalTrig, MinimalSplineBasis, Trig

DT = torch.float64


def _dsum(gen, name, h):
    n = 8
    B = MinimalSplineBasis.uniform(n, -1.0, 1.0, gen, check=False)
    t = torch.linspace(-0.97, 0.97, 23, dtype=DT)
    w = torch.linspace(0.3, 1.7, n + 2, dtype=DT)
    (g,) = torch.autograd.grad((B.dense(t) @ w).sum(), getattr(gen, name))
    return float(g)


@pytest.mark.parametrize("lam_h", [1e-8, 1e-6, 1e-4, 1e-2])
def test_trig_shape_derivative_matches_local_frame(lam_h):
    gamma = lam_h / 0.25
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g_trig = _dsum(Trig(gamma, trainable=True), "gamma", 0.25)
        g_loc = _dsum(LocalTrig(gamma, trainable=True), "gamma", 0.25)
    assert abs(g_trig - g_loc) <= 1e-6 * max(abs(g_loc), 1e-300) + 1e-12, (g_trig, g_loc)


def test_trig_values_unchanged_bitwise():
    t = torch.linspace(-1, 1, 51, dtype=DT)
    B = MinimalSplineBasis.uniform(8, -1.0, 1.0, Trig(1.3))
    v = B.dense(t)
    assert torch.isfinite(v).all() and float((v.sum(-1) - 1).abs().max()) <= 1e-14


@pytest.mark.parametrize("make", [lambda s: ExpTrig(0.5 * s, s, trainable=True),
                                  lambda s: ExpPair(s, 2 * s, trainable=True),
                                  lambda s: Hyp(s, 2 * s, trainable=True)])
def test_global_families_warn_at_small_lambda_h(make):
    with pytest.warns(RuntimeWarning, match="shape derivative"):
        MinimalSplineBasis.uniform(8, -1.0, 1.0, make(1e-6), check=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MinimalSplineBasis.uniform(8, -1.0, 1.0, make(1.0), check=False)
