"""Values of the competing bases and the MLP budget helpers on hand examples (run in CI; review v2 TS-4, TS-5).

The golden-fixture tests of this directory are ``reference_platform``; these check, on every platform,
analytic values and derivatives (against closed forms and central finite differences), the RBF width rule,
``mlp_width_for_budget`` and the rejection of an unknown activation.
"""
import math

import pytest
import torch

import minimal_kan.baselines as NB

DT = torch.float64


def _fd(basis, t, deriv, h=1e-5):
    lo = basis(t - h, deriv=deriv - 1)
    hi = basis(t + h, deriv=deriv - 1)
    return (hi - lo) / (2 * h)


def test_chebyshev_values_and_derivatives_closed_form():
    s = torch.tensor([-0.7, -0.2, 0.3, 0.9], dtype=DT)
    b = NB.ChebyshevBasis(3, -1.0, 1.0)
    T = torch.stack([torch.ones_like(s), s, 2 * s**2 - 1, 4 * s**3 - 3 * s], -1)
    D1 = torch.stack([0 * s, torch.ones_like(s), 4 * s, 12 * s**2 - 3], -1)
    D2 = torch.stack([0 * s, 0 * s, 4 + 0 * s, 24 * s], -1)
    assert torch.allclose(b(s), T, atol=1e-14)
    assert torch.allclose(b(s, deriv=1), D1, atol=1e-13)
    assert torch.allclose(b(s, deriv=2), D2, atol=1e-13)


@pytest.mark.parametrize("a,bb", [(-1.0, 1.0), (0.0, 3.0)])
def test_chebyshev_derivatives_match_finite_differences(a, bb):
    b = NB.ChebyshevBasis(6, a, bb)
    t = torch.linspace(a + 0.05 * (bb - a), bb - 0.05 * (bb - a), 17, dtype=DT)
    for d in (1, 2):
        assert torch.allclose(b(t, deriv=d), _fd(b, t, d), rtol=1e-6, atol=1e-5), d


def test_rbf_width_is_centre_step_and_values():
    b = NB.GaussianRBFBasis(5, -1.0, 1.0)            # centres -1, -0.5, 0, 0.5, 1; width 0.5
    assert b.width == pytest.approx(0.5)
    v = b(torch.tensor([0.0], dtype=DT))[0]
    expect = torch.tensor([math.exp(-4.0), math.exp(-1.0), 1.0, math.exp(-1.0), math.exp(-4.0)], dtype=DT)
    assert torch.allclose(v, expect, atol=1e-15)
    assert NB.GaussianRBFBasis(5, -1.0, 1.0, width_ratio=2.0).width == pytest.approx(1.0)


def test_rbf_derivative_sign_and_value():
    b = NB.GaussianRBFBasis(5, -1.0, 1.0)
    d1 = b(torch.tensor([0.0], dtype=DT), deriv=1)[0]
    # d/dt exp(-((t-c)/w)^2) at t = 0, c = 0.5, w = 0.5: -2 (t - c) / w^2 * e^{-1} = +4 e^{-1}
    assert d1[3] == pytest.approx(4 * math.exp(-1.0)) and d1[1] == pytest.approx(-4 * math.exp(-1.0))
    assert d1[2] == pytest.approx(0.0)
    t = torch.linspace(-0.9, 0.9, 13, dtype=DT)
    for d in (1, 2):
        assert torch.allclose(b(t, deriv=d), _fd(b, t, d), rtol=1e-6, atol=1e-5), d


def test_mlp_width_for_budget_hand_values():
    # depth 2, n_in 2, n_out 1: count(w) = w^2 + 5 w + 1
    assert [NB.mlp_param_count(2, 1, 2, w) for w in (1, 7, 8)] == [7, 85, 105]
    assert NB.mlp_width_for_budget(2, 1, 2, 97) == (8, 105)        # |105-97| < |85-97|
    assert NB.mlp_width_for_budget(2, 1, 2, 10) == (1, 7)
    assert NB.mlp_width_for_budget(2, 1, 2, 4000) == (61, 4027)
    assert NB.mlp_width_for_budget(2, 1, 2, 4000, max_width=20)[0] == 20
    with pytest.raises(ValueError):
        NB.mlp_width_for_budget(2, 1, 0, 100)


def test_mlp_rejects_unknown_activation():
    with pytest.raises(ValueError):
        NB.MLP([2, 1], "nope")
